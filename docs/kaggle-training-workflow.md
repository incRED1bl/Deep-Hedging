# Обучение одной MLP на Kaggle

Тим отправляет один private GPU job из терминала. Для подготовки нужны Git, Python 3.12 и uv 0.13.9. Локально скрипт собирает исходники из Git и проверяет закреплённый датасет с помощью NumPy. PyTorch, GPU, аккаунт W&B и открытый notebook для этого не требуются.

## Заполнить конфигурацию

Из корня репозитория создайте отдельный рабочий каталог для этого запуска.

```bash
job=artifacts/kaggle/candidate-01
mkdir -p "$job"
cp kaggle/templates/training-job.json.example "$job/training-job.json"
config="$job/training-job.json"
git rev-parse HEAD
```

| Поля конфига | Что указать |
| --- | --- |
| `source_commit` | Полный SHA из последней команды. В этом коммите уже должны находиться trainer, preflight и упаковщик. В снимок попадают только закоммиченные исходники. |
| `kernel.owner`, `slug`, `title` | Собственный Kaggle username Тима, slug kernel и заголовок. Slug соответствует заголовку в нижнем регистре с дефисами. |
| `dataset` | Скопируйте из внешнего pin Льва `dataset` (owner/slug), `release_id`, `dataset_version`, `generator_commit` и `manifest_sha256`. Для `local_path` укажите распакованный каталог этой версии, для `mount` — путь к корню её файлов под `/kaggle/input/`. |
| `kernel.accelerator`, `docker_image`, `runtime` | Пример содержит GPU, образ Kaggle по digest и ожидаемые версии Python, PyTorch, CUDA и NumPy. При смене образа обновите pins вместе. |
| `training` | Один кандидат. В примере ширина 32, LR 0.001, 100 эпох, seed 40000, batch 256, λ = 50 и пять комиссий. Поля hidden_layers, activation, loss, cost_aggregation и checkpoint_interval_epochs фиксируют два слоя с tanh, среднее пяти энтропических рисков и сохранение каждые пять эпох. Ширину и LR выбирают из сетки протокола. |
| `paths`, `wait_seconds`, `kernel.run_timeout_seconds` | Пути stage, receipt, скачанных результатов и производных freeze-файлов отсчитываются от конфига. Оба тайм-аута заданы в секундах. |
| `tracking` | По умолчанию выключен. Для offline-логирования установите `true` и используйте образ с W&B SDK. Синхронизация с W&B выполняется отдельно. |

Лев публикует калиброванный train/validation release #21, передаёт внешний pin и даёт Тиму доступ **Can view**. Для локального каталога скачайте именно опубликованную версию. В инструкции по данным приведена команда `kaggle datasets download "$dataset/$version"`. Секреты храните в отдельной локальной авторизации Kaggle. [Передача и проверка данных](data-and-kaggle.md)

В облаке шаблон запрашивает публичный GPU-образ Kaggle с digest `sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf` и требует точного совпадения Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3 и CUDA 13.0. Версии Python, PyTorch и CUDA наблюдались в синтетическом запуске v1. NumPy 2.1.3 закреплён в `backend-container/containers/requirements3_gpu.txt` базового слоя этого digest. При запуске trainer проверяет доступность CUDA и все четыре версии перед загрузкой релиза и созданием optimizer. [Манифест образа](https://gcr.io/v2/kaggle-gpu-images/python/manifests/sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf), [слой со списком зависимостей](https://gcr.io/v2/kaggle-gpu-images/python/blobs/sha256:a5f14c23871af1f03b42e22fd7aed07e4175a1e6b6fb786b8d628caf683002f8)

Локальная версия из `.python-version` и CI остаётся на Python 3.12. Зависимости проекта допускают Python 3.12–3.13, NumPy начиная с 2.1.3 и PyTorch начиная с 2.11.0. Точные версии из шаблона применяются к облачному GPU job.

## Подготовить и проверить локально

```bash
uv run --locked --group release python scripts/kaggle_job.py --config "$config"
uv run --locked --group release python scripts/kaggle_job.py --config "$config" validate
```

Первая команда выполняет `prepare`. В stage сохраняются `train.py` со снимком Git и идентификатором запуска, `kernel-metadata.json` и `stage.json`. Повторная проверка сопоставляет файлы с конфигурацией и коммитом. Ручное редактирование сгенерированных файлов приводит к ошибке. Для другого кандидата используйте отдельный каталог.

Обе команды работают локально. Preflight сверяет manifest и его payload с внешним pin, проверяет размеры, типы, ценовую сетку и поля replay. Для полного релиза в этом workflow требуются 20 дней, все 10 000 train seeds 20000–29999 и все 50 validation seeds 30000–30049. Признаки используют только доступные на текущем закрытии значения, нормализация рассчитывается по train. [Контракт replay и P&L](dl-replay.md), [протокол §7](protocol.md)

## Отправить вручную

После проверки локальной версии и авторизации в собственном аккаунте **Тим выполняет одну команду**. Для первичной авторизации на своём компьютере используйте `uv run --locked --group kaggle kaggle auth login`.

```bash
uv run --locked --group release --group kaggle python scripts/kaggle_job.py --config "$config" submit
```

Скрипт перепроверяет stage и данные, сверяет опубликованный manifest по точной версии через read-only API и выполняет одну отправку. В metadata передаётся `owner/slug/version`. В установленном CLI 2.2.5 парсер принимает такую форму и передаёт её в запрос сохранения kernel. Сервисное поведение всё равно проверяется внутри job через независимый SHA256 смонтированного manifest. Kernel с выключенным интернетом проверяет входы, версии библиотек и CUDA до создания optimizer. При несовпадении версии, хеша или отсутствии GPU работа завершается с ошибкой. [Код Kaggle CLI 2.2.5](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/src/kaggle/api/kaggle_api_extended.py)

Успешная отправка сохраняет в receipt **фактический** номер версии kernel. При сообщении `submission unconfirmed` сохраните stage и проверьте историю версий kernel в Kaggle. Возьмите номер созданной версии и восстановите receipt. Команда сверит скрипт конкретной версии и проверит параметры, которые возвращает Kaggle, включая приватность, отключённый интернет, ускоритель и источники данных.

```bash
uv run --locked --group release --group kaggle python scripts/kaggle_job.py --config "$config" recover --version "$version"
```

Повторный `submit` после тайм-аута может создать второй job. Для восстановления используется `recover`.

If `submit` reports `could not start Kaggle CLI`, fix the local Python environment and run the same `submit` command again.
The workflow releases the pending marker when the CLI fails to start. A timeout, nonzero exit, or unrecognized response keeps the marker in place.

Kaggle может вернуть источник данных как `owner/slug`. Тогда `recover` отдельно скачивает manifest закреплённой версии и проверяет его SHA256. Проверка смонтированных данных выполняется внутри job. Receipt хранит запрошенный digest. Kaggle CLI 2.2.5 передаёт серверу и `docker_image`, и `docker_image_pinning_type`. Режим `original` сохраняет окружение создания notebook. Для нового kernel совпадение с произвольным историческим digest требует отдельной проверки. [Реализация CLI](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/src/kaggle/api/kaggle_api_extended.py#L7274-L7284), [описание закрепления окружения Kaggle](https://www.kaggle.com/general/114059)

## Статус, логи и скачивание

```bash
uv run --locked --group release --group kaggle python scripts/kaggle_job.py --config "$config" status
uv run --locked --group release --group kaggle python scripts/kaggle_job.py --config "$config" logs
uv run --locked --group release --group kaggle python scripts/kaggle_job.py --config "$config" download
uv run --locked --group release python scripts/kaggle_job.py --config "$config" verify
```

Все удалённые чтения используют `owner/kernel/version` из receipt. Храните оригинальный receipt вместе с конфигом. Чтобы отдельно сохранить консольный лог Kaggle, перенаправьте вывод команды `logs` в `"$job/kernel.log"`. `download` дожидается результата и проверяет архив в промежуточном каталоге. При прерывании скачивания повторите `download` с тем же receipt. Для уже скачанного каталога используйте `verify`. [Команды kernels](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/docs/kernels.md)

Для research и runtime probe команды `recover` и `download` требуют совпадения digest с metadata точной версии. Пустое значение, тег без SHA256 или другой digest останавливают проверку. При скачивании клиент сверяет удалённый скрипт, записывает серверное значение в `server-image.json` рядом с копией receipt и связывает его с версией kernel и SHA256 `provenance.json`. Повторная локальная проверка использует этот файл и версии, измеренные внутри job. Ранее скачанный исследовательский каталог без серверного свидетельства можно получить заново по исходному receipt в новый каталог.

В `result` находятся manifest с размерами и SHA256 (`provenance.json`), копия receipt, `training-summary.json`, построчный журнал метрик обучения и валидации `epochs.jsonl` и при включённом tracking offline-запись W&B. Каждые пять эпох сохраняются `epoch-NNN/checkpoint.json` (веса, bias и train-нормализация в формате v2 для Python/Rust), `run.json` (параметры, seeds, dataset, commit, runtime) и `validation-pnl.json` (P&L по каждому validation seed и уровню комиссии).

## Проверить окружение до получения датасета

Для отдельного private/offline GPU probe используйте `finmath.kaggle_kernel.stage` с полным Git SHA, собственными `kernel` и `title`, `runtime` и `docker_image` из шаблона, `accelerator="NvidiaTeslaT4"` и `run_timeout_seconds=600`. Оставьте `pin`, `mount` и `training` пустыми. Передайте stage и путь нового receipt в `push`, затем проверяйте `status(receipt)`. Когда точная версия завершится, вызовите `pull(receipt, output)`. Для проверки на диске используйте `finmath.training_artifacts.verify_runtime_probe(output, receipt)`.

Probe вызывает тот же runtime preflight, что и trainer. Его результат — `run.json` с `purpose="runtime_probe"`, именем GPU и четырьмя измеренными версиями. Для проверки весов используется отдельный синтетический fixture.

## Проверить исполнение на GPU с синтетическими данными

Вызовите `finmath.kaggle_kernel.stage` с адресом отдельного kernel, полным SHA, `accelerator="NvidiaTeslaT4"` и `run_timeout_seconds=900`. Fixture использует встроенные данные и по умолчанию запускается на CPU. Для GPU можно добавить digest образа в `docker_image`. Отправьте подготовленный каталог через `push`, сохраните receipt и передайте его в `status`, `logs` и `pull`. При неоднозначном ответе отправки `recover` проверяет исходник и доступные метаданные конкретной версии. В результате `run.json` указывает `purpose="synthetic_fixture"` и фактическое устройство.

## Подготовить входы freeze после отбора #16

Для #16 используют validation P&L всех предусмотренных кандидатов и результаты классических стратегий. Получите проверенный отчёт выбора и его SHA256. Используйте конфиг именно того запуска, которому принадлежит выбранный checkpoint.

```bash
uv run --locked --group release python scripts/kaggle_job.py --config "$config" prepare-freeze \
  --selection "$selection" --selection-sha256 "$selection_sha256"
```

Команда сопоставляет решение селектора с сохранённой эпохой и хешем модели, записывает производные файлы в `paths.freeze` и переносит подтверждённый номер kernel в копию run metadata. Исходные скачанные байты сохраняются. Одна обученная сеть даёт кандидатов только для одной пары ширины и learning rate. Для исследовательского freeze также нужны проверка в интерактивном рынке, графики и независимая приёмка #16. Когда полный комплект собран, существующий validator проверяет manifest по внешнему SHA256 и воспроизводит действия на пяти комиссиях.

```bash
uv run --locked --group release python -m finmath.freeze_fixture "$freeze_bundle" "$freeze_manifest_sha256" --release "$local_release"
```

Final-test хранится отдельно у команды до принятия freeze. [Правило выбора](validation-selection.md), [формат freeze](freeze-fixture.md)
