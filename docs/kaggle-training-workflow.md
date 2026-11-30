# Запуск deep hedging на Kaggle

<!-- AI assistance: OpenAI Codex, 2026-11-28 (описание workflow и сверка CLI). -->

Сначала воспроизведите CPU smoke с синтетическими траекториями. Для обучения
на исследовательских данных Тиму нужен замороженный train/validation-релиз
[#21](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/issues/21)
и полученный от Льва `artifact-pin.json`. Распределение доступа и проверка
релиза описаны в [инструкции по данным](data-and-kaggle.md).

Используем схему из DL_HW. Локально готовим код и метаданные, отправляем
private kernel через Kaggle API, следим за запуском и забираем результаты.
В этой реализации код передаётся одним файлом из заданного commit. Kaggle
работает с отключённым интернетом, а учётные данные хранятся локально.
[Подготовка и отправка в DL_HW](https://github.com/incRED1bl/DL_HW/blob/33a4966e646aad67fc3dc934a0f18a7424d83f11/kaggle/kaggle_push.py),
[запуск в DL_HW](https://github.com/incRED1bl/DL_HW/blob/33a4966e646aad67fc3dc934a0f18a7424d83f11/kaggle/run_pipeline.py).

## Локальный smoke

Выполните из корня репозитория с uv 0.13.9. Понадобится commit, в котором
уже есть workflow.
Задайте `KAGGLE_OWNER` своим Kaggle username. Подготовка и CPU smoke работают
локально без авторизации Kaggle. Для повторного запуска выберите новый каталог
`work`.

```bash
commit=$(git rev-parse HEAD)
work=artifacts/kaggle/fixture
mkdir -p "$work"
uv run --locked --group training python -m finmath.kaggle_kernel stage \
  "$work/stage" --commit "$commit" --kernel "$KAGGLE_OWNER/finmath-fixture" \
  --title "Finmath fixture"
uv run --locked --group training python "$work/stage/train.py" \
  --output "$work/local"
unzip -l "$work/local/finmath-result.zip"
```

`stage/train.py` содержит снимок выбранных файлов из Git и настройки
конкретного запуска. `stage/kernel-metadata.json` задаёт private kernel и
его входы, а `stage/stage.json` фиксирует параметры и хеши подготовки.
Рабочие правки, локальные датасеты и файлы окружения в снимок не входят.
У fixture нет Kaggle inputs. Локальный архив содержит `checkpoint.json`,
`run.json` и `provenance.json`. Что проверяет smoke и как читать его метрики,
описано в [документации MLP fixture](dl-mlp-fixture.md).

## Отправка fixture и получение точной версии

Авторизуйтесь на своём компьютере через `uv run --locked --group kaggle kaggle auth login`.
Отправка запускает kernel и записывает локальный `submission.json`
с фактической версией Kaggle.

```bash
uv run --locked --group kaggle python -m finmath.kaggle_kernel push \
  "$work/stage" "$work/submission.json"
```

Команды ниже используют `jq`, чтобы взять kernel и номер версии из
`submission.json`. В CLI 2.2.5 суффикс версии применяется к status, logs
и output. Версию CLI задаёт `uv.lock`.
[Изменения CLI 2.2.5](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/CHANGELOG.md).

```bash
kernel=$(jq -er '.kernel' "$work/submission.json")
version=$(jq -er '.kernel_version' "$work/submission.json")
uv run --locked --group kaggle kaggle kernels status "$kernel/$version"
uv run --locked --group kaggle kaggle kernels logs "$kernel/$version"
uv run --locked --group kaggle python -m finmath.kaggle_kernel pull \
  "$work/submission.json" "$work/result"
```

`pull` ждёт завершения указанной версии, скачивает архив результата,
проверяет provenance и хеши файлов, затем распаковывает в новый каталог
`result`. При ошибке kernel сначала смотрите logs той же версии. При
тайм-ауте скачивания повторите `pull` с тем же receipt. Если `push`
прервался после отправки и receipt отсутствует, найдите конкретную версию
на странице kernel, задайте её номер в `version` и восстановите receipt командой ниже. `recover`
сверяет файл этой версии с подготовленным снимком.

```bash
uv run --locked --group kaggle python -m finmath.kaggle_kernel recover \
  "$work/stage" "$work/submission.json" --version "$version"
```

[Скачивание результатов в DL_HW](https://github.com/incRED1bl/DL_HW/blob/33a4966e646aad67fc3dc934a0f18a7424d83f11/kaggle/kaggle_pull_output.py),
[официальные команды kernels](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/docs/kernels.md).

## Запуск на train/validation-релизе #21

После успешного fixture Лев публикует private релиз и даёт Тиму доступ.
Тим скачивает и проверяет релиз по внешнему pin, затем задаёт
`FINMATH_LOCAL_PIN` путём к этому файлу и `FINMATH_MOUNT` точным путём
смонтированного датасета под `/kaggle/input/`. Kernel проверяет манифест
и payload до обучения. Для запуска нужен совместимый образ Kaggle
с GPU, NumPy и PyTorch. Для offline W&B образу также нужен W&B SDK.
Локальный lock описывает локальное окружение. Фактические версии запуска
сохраняются в артефактах. По умолчанию используется ширина 32, шаг обучения
0.001 и 100 эпох. Параметры можно задать через `--width`,
`--learning-rate` и `--epochs`, например `--epochs 5` для пробного запуска.

```bash
work=artifacts/kaggle/release-run
mkdir -p "$work"
uv run --locked --group kaggle python -m finmath.kaggle_kernel stage \
  "$work/stage" --commit "$commit" --kernel "$KAGGLE_OWNER/finmath-train" \
  --title "Finmath train" --pin "$FINMATH_LOCAL_PIN" --mount "$FINMATH_MOUNT"
```

Дальше используйте те же команды отправки, проверки статуса и скачивания
с новым `work`. В Kaggle архив `finmath-result.zip` лежит в `/kaggle/working`.
После скачивания `result` содержит `provenance.json` и
`submission.json` для сверки кода, входного релиза и версии kernel.
У fixture сохранены `checkpoint.json` и `run.json`. У обучения
сохранены общий `training-summary.json` и каталоги эпох с
`checkpoint.json` (веса и параметры inference), `run.json`
и `validation-pnl.json`. Сохраняйте `provenance.json` и `submission.json` вместе с весами.
При выборе checkpoint используйте только validation. Финальный пакет
остаётся у Льва и Феди до фиксации модели.

## Передача выбранного checkpoint в freeze

После выбора модели по validation задайте `epoch` номером выбранной эпохи,
например `5` для каталога `epoch-005`. В исходном `run.json`
значение `kaggle.kernel_version` равно `null`. Команда ниже проверяет
хеши выбранной эпохи и сверяет происхождение с `submission.json`.
Затем она подставляет фактическую версию kernel в новый файл для
[исследовательского комплекта #52](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/pull/52).
Исходные файлы остаются в `result`, их хеши закреплены в `provenance.json`.

```bash
uv run --locked --group kaggle python -m finmath.kaggle_kernel derive-run \
  "$work/result" "$work/freeze-inputs/run.json" --epoch "$epoch"
```

В manifest комплекта укажите SHA256 производного `run.json` и
`kernel_version` из `submission.json`. Скопируйте выбранный `checkpoint.json`
из той же эпохи без изменений. Комплект freeze также требует отчёт
выбора модели и свидетельство интерактивной валидации.

## W&B offline

Для обучения на релизе добавьте `--tracking` к команде `stage`.
Метрики обучения и validation сохраняются в offline run вместе с
результатами Kaggle. За основу взято логирование из [W&B writer DL_HW](https://github.com/incRED1bl/DL_HW/blob/33a4966e646aad67fc3dc934a0f18a7424d83f11/src/logger/wandb.py).

Синхронизация необязательна. Если команда согласовала private проект,
проверьте скачанный offline run, войдите в W&B локально и передайте путь
к конкретному файлу `wandb/offline-run-*/run-*.wandb`. Относительный путь
сохранён в поле `wandb_run` файла `training-summary.json`. Задайте
`WANDB_RUN_FILE` полным путём к этому файлу, а `WANDB_TEAM` именем
согласованной команды. Команда sync отправляет запись
во внешний сервис.

```bash
uv run --locked --group tracking wandb login
uv run --locked --group tracking wandb sync \
  --entity "$WANDB_TEAM" --project finmath-abm "$WANDB_RUN_FILE"
```

[Документация W&B CLI](https://github.com/wandb/wandb/blob/v0.31.2/wandb/cli/cli.py).

После синхронизации кандидатов используйте [инструкцию по Workspace W&B](wandb-workspace.md)
для локального предпросмотра панелей и сохранения отдельного view.
