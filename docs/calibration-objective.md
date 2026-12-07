# Критерий калибровки опорного рынка

Черновик для #11. Эталон — закрытия S&P 500 из #4. Подбор выполняется на
2017–2022 годах с одной BS-политикой при базовой комиссии. Опорная конфигурация
используется всеми четырьмя hedge policies. Финансовые допущения и лимиты
сверяются по #5, #8 и #10 перед подбором.

## Целевые статистики

Для каждой конфигурации и каждого общего seed берём одинаковое число дневных
лог-доходностей после burn-in. В расчёт входят реальные нулевые доходности
рынка в дни без сделок. Вычисляем статистики по формулам загрузчика #4 и
усредняем их по seeds с равными весами. Функция потерь — среднее трёх блоков:

- Квадрат относительной ошибки годовой волатильности.
- Среднее квадратов ошибок `p05` и `p95`, делённых на дневную волатильность
  S&P 500 перед возведением в квадрат.
- Среднее квадратов ошибок ACF модуля доходности на лагах 1, 5 и 20.

Сводка хранит как loss, так и расхождения по каждому моменту. Равенство по
loss разрешается по идентификатору кандидата. Кандидат с неполным журналом
или неопределённой ACF (например, при постоянной цене) виден в списке failures.
Доходности отложенного периода не участвуют в отборе. После выбора скрипт
проверяет ту же конфигурацию по данным 2023–2025 на других seeds.

## Прогон после интеграции

Сетка использует девять комбинаций двух независимых множителей `0.5`, `1`, `2`
от [опорных амплитуд](../configs/calibration/bs-reference.json). Один множитель
масштабирует `public_fundamental`, второй одновременно масштабирует три частных
сигнала, сохраняя их относительные амплитуды. Симметричный шаг по логарифму
позволяет проверить вдвое большую или меньшую интенсивность вокруг базового
рынка. Остальные параметры фиксированы. Сетка согласуется до первого fit.

Version 1 scenarios accept a `shock_scales` object for these four amplitudes.
The opening journal records their effective values for each candidate.
[Field names, units and defaults](architecture/market-dynamics.md#decisions-at-the-opening-step)

| Группа параметров | Основание |
| --- | --- |
| Исторические волатильность, хвостовые квантили и ACF | Эталон #4, расчёт из дневных закрытий |
| Гетерогенные агенты и проверка кластеризации | Литература #3, качественная мотивация |
| Масштабы публичной и частной компонент сигналов | Кандидаты для подбора по калибровочному периоду |
| Число агентов, ставки, базовая комиссия и срок call | Сценарные условия #1, сверка единиц #2/#5/#8/#10 |
| Tick, lot, ограничения и модель наблюдаемой sigma | Сценарные условия, единая конфигурация для политик |

The protocol assigns seeds `10000–10049` to fit and `10050–10099` to holdout.
Each command accepts a nonempty subset of its range. Holdout also checks the
fit seeds in the saved selection. Both commands default to the bundled copy
of `research/protocol-v1.json`. Use `--protocol PATH` to select a study protocol explicitly.

В каждом fit-run после burn-in берём 1 509 торговых доходностей, в holdout-run — 752.
Эти длины соответствуют объёму FRED-периодов.

The reference market uses the protocol's 20-day rolling sample standard deviation
as the policy input. Record the estimator, lookback, annualization and warm-up
in the calibration manifest. The calibration loss uses realized returns over the
entire evaluation period. [Market volatility convention](architecture/market-dynamics.md#completed-day)

## Запуск fit и holdout

После командной приёмки #1 соберите экспортёр из чистого checkout с этой сеткой.
Подготовьте `metadata.json` из закреплённого локального снимка #4 по
[инструкции](sp500-calibration-data.md). Используйте отдельные новые каталоги
для fit и holdout. Сохраните один и тот же бинарник, файл протокола и metadata
до завершения обоих запусков.

```bash
cargo build --release --locked -p market-sim --example export_replay_paths
exporter=target/release/examples/export_replay_paths
protocol=research/protocol-v1.json
reference=data/processed/fred-sp500/metadata.json
uv run --locked python scripts/run_market_calibration.py fit \
  --exporter "$exporter" --protocol "$protocol" --reference "$reference" \
  --output data/calibration/fit
uv run --locked python scripts/run_market_calibration.py holdout \
  --exporter "$exporter" --protocol "$protocol" --reference "$reference" \
  --fit data/calibration/fit --output data/calibration/holdout
```

Fit сохраняет девять конфигов, сводки по seeds, ранжирование, ошибки кандидатов
и точные байты конфигурации победителя. Holdout использует только этого победителя.
Перед запуском он сверяет его SHA256 и provenance fit. Результат включает
`selection` и `holdout` в `calibration.json`, диагностику ACF обычных и абсолютных
доходностей, единицы и происхождение параметров. `simulation-config.json`
сохраняется побайтно. Эти два файла передаются в #21 после проверки Федей.

## Интерфейс оценки

Сводка FRED — `metadata.json` из #4. `grid-results.json` содержит список
`seeds` и объект `candidates`, где каждому идентификатору кандидата
соответствует объект `seed → сводка доходностей в формате #4`. Seed в списках
и ключах задаётся канонической десятичной строкой `u64`. В каждую сводку
генератор пишет `config_sha256` файла базовой конфигурации фактически
запущенного кандидата. Перед созданием сводки генератор сверяет стартовую
запись журнала с переданной конфигурацией. Seed и длина окна передаются
при запуске отдельно от базовых параметров. `holdout-results.json` содержит
`candidate`, `seeds` и `simulations` (`seed → сводка доходностей`).
Сохраните выбранный файл параметров вместе с результатом `rank`. Скрипт
проверяет одинаковый хеш по всем seeds и совпадение с выбором на holdout.

```bash
uv run python -m finmath.calibration.objective rank \
  data/processed/fred-sp500/metadata.json grid-results.json > selection.json
uv run python -m finmath.calibration.objective holdout \
  data/processed/fred-sp500/metadata.json holdout-results.json selection.json > holdout.json
```

Реальное качество будет проверено после интеграции независимой BS-политики и
портфелей. Итоговый manifest сохранит commit, параметры с единицами и
происхождением, SHA256 FRED и конфигурации, seeds, результаты обоих периодов
и расхождения. Для стилизованного факта сравниваются знак и величина
ACF `abs(r)` по нескольким лагам. Положительная короткая ACF служит
диагностикой кластеризации.

## Replay configuration identity

The canonical input is the exact UTF-8 byte stream of the selected base scenario file.
Compute each summary's `config_sha256` with SHA256 on that file before applying run-specific overrides.
Keep the original file, including its formatting and final newline, for holdout and replay.

Fit and holdout runs override only `seed` and `observed_days` for their split.
The replay exporter loads the same file, sets `observed_days` to `call.maturity_days`, and sets `seed` from the ordered split list.
These overrides operate on the effective run configuration. The archived base still includes its original values for both fields.
Changes to any base bytes, including `burn_in_days`, require new matching calibration evidence.

Embed the complete scorer reports in `calibration.json` alongside the existing parameter and source metadata.
Use `selection` for the object in `selection.json` and `holdout` for the object in `holdout.json`.
Both replay generation and packaging check the selected candidate, its top-ranked score, the holdout candidate, and their configuration and reference hashes.
