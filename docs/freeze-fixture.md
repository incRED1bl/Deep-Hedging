# Проверка комплекта перед фиксацией DL

Задача [#17](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/issues/17) начинается с проверки формата на
синтетическом комплекте. После приёмки #16 команда отдельно фиксирует
обученную модель для оценки, результаты validation и версии источников.

## Синтетический комплект v1

Команда запускается после подключения загрузчика checkpoint из #12.

```bash
WORKSPACE=$(mktemp -d)
MANIFEST_SHA256=$(uv run --no-sync python examples/build_freeze_fixture.py "$WORKSPACE/bundle")
uv run --no-sync python -m finmath.freeze_fixture "$WORKSPACE/bundle" "$MANIFEST_SHA256" --fixture
```

`MANIFEST_SHA256` хранится отдельно от проверяемого каталога и передаётся
проверяющему вместе с идентификатором коммита. Если получатель высчитает
новый хеш из полученного файла, проверка не выявит замену всего комплекта.

`manifest.json` описывает ровно четыре соседних файла. В `files` ключом
служит имя файла, значением — SHA256 его байтов.

| Поле manifest | Синтетический профиль |
| --- | --- |
| `schema_version`, `purpose` | `1`, `synthetic_fixture` |
| `source_commit` | Полный Git SHA исходников экспортёра |
| `final_test_included`, `kaggle` | `false`, `null` |
| `fees_bps` | `[0, 5, 10, 20, 40]` |
| `normalization_sha256` | SHA256 объекта `normalization` из checkpoint, сериализованного Python как JSON UTF-8 с `sort_keys=True`, `separators=(",", ":")` и `allow_nan=False` |

| Файл | Содержимое |
| --- | --- |
| `checkpoint.json` | Экспорт #12 v2 с весами и нормализацией. Хеш байтов фиксирует веса и их представление. |
| `run.json` | Metadata #12 с `purpose=synthetic_fixture`, `seed`, `runtime`, `config` и `checkpoint_sha256`. Сверяются ширина, learning rate, число эпох и комиссии. |
| `selection.json` | Отчёт выбора #16 v1 с `split=fixture`, `status=selected`, критерием `mean-of-five-per-cost-entropic-risks` и шириной band по каждому уровню комиссии. У выбранной модели указывают `checkpoint_sha256` того checkpoint, на котором рассчитан риск. |
| `actions.json` | JSON с `schema_version=1`, `split=fixture` и `records`. Каждая запись содержит целое `fee_bps`, шесть чисел `features` и контрольный `target_fraction` от 0 до 1. |

Входы идут в порядке `ln(S/K)`, `remaining_days/252`, историческая
годовая волатильность, фактическая позиция в акциях / размер экспозиции,
знак экспозиции и односторонняя комиссия `fee_bps/10000`. Для short call
модель возвращает долю длинной позиции от размера контракта в диапазоне
`[0, 1]`. После умножения на размер контракта заявки и fills определяет
рыночный контур. Один checkpoint обрабатывает все пять комиссий.

Проверка подаёт исходные признаки в пакетный загрузчик #12, повторяет
inference после повторной загрузки тех же байтов и сравнивает доли с
контрольными значениями с абсолютным допуском `1e-10`. Нормализация
выполняется при inference по параметрам из checkpoint. Этот путь выполняет
только прямой проход без обучения, dropout и исследовательского шума.

Тесты генерируют небольшой checkpoint с известным результатом и сверяют
выход с независимо записанной формулой. Дополнительно проверяется отказ
при подмене весов, нормализации или сведений о выборе модели, неполной
сетке комиссий и несовпадении действий.

## Исследовательский комплект v1

После #16 команда передаёт внешне закреплённый хеш manifest, каталог
комплекта и доступ к проверенному локальному train/validation release #21.
Доступ к final-test для этой команды не нужен.

```bash
uv run --locked --group release python -m finmath.freeze_fixture /path/to/bundle "$MANIFEST_SHA256" \
  --release /path/to/train-validation-release
```

Для использования из Python служит `load_frozen(directory, manifest_sha256,
release)`. Функция возвращает объект inference #12 после всех проверок.
В исследовательском manifest `purpose=research_freeze`. Базовые поля
остаются теми же. В `source_commit` указывается commit рыночного кода, на
котором проверяли экспорт, и который должен использоваться при оценке.
Добавляются поля и файлы:

| Поле или файл | Что фиксируется |
| --- | --- |
| `manifest.kaggle` | `kernel` = `owner/slug`, `kernel_version` = положительный номер выполненной версии |
| `manifest.calibration_sha256` | SHA256 файла `calibration.json` из release #21 |
| `dataset-pin.json` | Внешний pin #21 с `dataset`, `dataset_version`, `release_id`, `manifest_sha256`, `generator_commit` |
| `run.json` | `purpose=train_validation`, commit обучающего кода в `source_commit`, та же запись `kaggle`, `dataset_manifest_sha256`, точные `train_seeds` и `validation_seeds` в порядке release, фактические `runtime.python`, `runtime.pytorch`, `runtime.cuda` (null для CPU без CUDA) и `runtime.device`. `checkpoint_epoch` указывает эпоху сохранённого checkpoint, `config.epochs` задаёт верхнюю границу запуска. Seeds записываются каноническими десятичными строками. |
| `selection.json` | Отчёт #16 с `split=validation`, точными `validation_seeds` в порядке #16, выбранным checkpoint, band widths и полным аудитом сетки по §7.2 |
| `interactive-validation.json` | `schema_version=1`, `split=validation`, `status=passed`, `source_commit` рыночного кода, `checkpoint_sha256`, список `scenario_ids`, список имён `figures` и описание `limitations` переноса replay в рынок |
| `actions.json` | Контрольные действия на validation. `split=validation`, у каждой записи есть `scenario_id` из проверенных рыночных сценариев. |
| Графики | Файлы SVG/PNG с позициями и сделками. Имена из `figures` и SHA256 включаются в `manifest.files`. |
| `market-plan.json`, `market-config.json`, `market-source.json` | План 1 000 ячеек, закреплённый базовый конфиг и исходные записи исследовательского runner. Их SHA256 фиксируются в manifest. [Контракт передачи и сверки](market-handoff.md#входы-интерактивной-проверки) описывает дополнительные поля отчёта и действий. |

The research loader applies training preflight to the pinned release. It requires all
10,000 training seeds (20000–29999) and all 50 validation seeds (30000–30049).
The run must list both splits in release order and record the 100-epoch grid job.
The selected checkpoint may come from any five-epoch interval in that job.

The loader checks the submitted width, learning rate, five commissions, risk aversion
of 50 and batch size of 256 episodes per commission against the protocol.
It also checks the recorded training-only normalization, shuffle seed, Adam settings
and next-close fill model. Replay terms and instrument units must match the pinned release.

Команда проверяет состав и SHA256 комплекта, калибровку и согласованность
seed-списков с обучением и отбором. Release по pin #21 должен иметь
режим `exogenous_pretrain` и содержать `train-paths.npz` и
`validation-paths.npz`. Загрузчик заново определяет победителей по
пригодным строкам отчёта: для каждого пригодного кандидата перед выбором
победителя пересчитывается среднее по `risk_by_fee_bps` (все пять комиссий для
MLP и соответствующая комиссия для band) и сверяется с полем `risk`. В пределах
абсолютного допуска `1e-8` от минимального риска он выбирает MLP по меньшей
ширине, затем меньшему learning rate и более ранней эпохе. Для band при каждой
комиссии выбирается меньшая ширина.
Интерактивная проверка публикует `status=passed` после сверки действий
рыночного адаптера, fills и ограничений стратегии. Загрузчик сверяет
checkpoint и commit с этим свидетельством, а контрольные действия
повторяет независимо от отчёта. Исследовательский профиль теперь требует
полный рыночный план и исходный экспорт #15. Короткий отчёт с одним
`status=passed` больше не проходит проверку. Сверка истории публикации Kaggle и
само предметное review остаются у команды, получающей внешний pin.

Тренировочный fixture и исследовательский комплект используют разные
назначения manifest и признаки происхождения. Режим `--release`
проверен локально на фиктивных metadata и синтетических весах.
Исследовательское freeze выполняется после приёмки #16 и проверки
фактических версий release и kernel. После freeze оценка использует
фиксированные веса без обновления по результатам final-test.

Документ и программа проверки подготовлены с помощью ChatGPT и сверены
с draft протокола и заявленными контрактами #12/#16/#21.
