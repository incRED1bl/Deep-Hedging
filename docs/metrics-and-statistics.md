# Метрики запуска и статистический анализ (issue #13)

Документ фиксирует схему строки метрик одного запуска и статистический пайплайн
для проверки трёх гипотез исследовательского протокола (#1, `docs/protocol.md`).
Реализация: `src/finmath/metrics/` и `src/finmath/statistics/` (только стандартная
библиотека Python 3.12, без дополнительных runtime-зависимостей).

## 1. Схема строки одного запуска (`RunMetricsRow`)

Один запуск идентифицируется ключом `(policy, cost_bps, seed)`, совместимым
с реестром экспериментов #15 (`policy ∈ {"bs", "leland", "band", "dl"}`,
`cost_bps ∈ {0, 5, 10, 20, 40}`, `seed` — точное целое `uint64`, в JSON
сериализуется десятичной строкой `str(seed)`).

### Исключение burn-in

- Опорный шаг `step = burn_in_days` (в протоколе `B = 500`) задаёт только
  начальную цену `P_B` и начальный капитал хеджеров `equity_B`.
- Все observed-метрики считаются строго по `M = observed_days` шагам
  `step = B + 1, ..., B + M` (`501..2500`).
- Дни без сделок (`bilateral_executed_shares == 0`) сохраняют цену `P_t = P_{t-1}`,
  дают `r_t = 0` и **остаются** в ряду доходностей и оборота.

### Основные и диагностические поля

| Поле | Определение и единицы |
| --- | --- |
| `annualized_realized_volatility` (`V`) | `sqrt(D) * sample_sd(log(P_t / P_{t-1}), ddof=1)` по `M` доходностям (`t = B+1..B+M`), доля в годовом выражении |
| `executed_shares_per_day` (`U`) | `sum(Q_t) / M`, акции/день; каждая bilateral сделка считается **один раз** |
| `hedger_executed_shares_per_day` (`U_hedge`) | Среднее за день `sum_h \|actual fills_h\|` по хеджерам (не складывается с `U`) |
| `dollar_volume_per_day` | Средний дневной стоимостной оборот (переданный или `Q_t * P_t`) |
| `total_commission_paid` | Суммарные комиссии хеджеров за observed-окно (burn-in исключён) |
| `net_pnl_observed`, `net_pnl_per_hedger` | `equity_{B+M} - equity_B` по когорте хеджеров и среднее на хеджера (комиссии уже внутри cash/equity, повторно не вычитаются) |
| `lifetime_net_pnl` | `equity_{B+M} - equity_0` when step-zero equity is available, otherwise `null` |
| `max_drawdown` | `max_t (1 - P_t / max_{u <= t} P_u)` на `[B, B + M]` |
| `no_trade_day_share` | Доля observed-дней с `Q_t == 0` |
| `unfilled_hedge_demand_share` | `sum(abs(submitted) - abs(filled)) / sum(abs(submitted))` или `null`, если после лимитов объём поданных заявок равен нулю |
| `limit_hit_count` | Число попаданий в лимиты за observed-окно |
| `negative_equity_days`, `min_hedger_equity` | Диагностика отрицательного equity (убытки сохраняются, seed не исключается) |
| `mean_open_calls_shares` | Средний объём открытых коротких call за observed-окно |
| `zero_booked_fee_share` | Доля fills с нулевой booked fee среди fills при `cost_bps > 0`, иначе `null` |

### Контрактные hedging errors и неполные контракты

- Полным для observed-окна считается контракт с `settled=True`,
  `issue_step >= burn_in_days` и `expiry_step <= burn_in_days + observed_days`.
- Неполные контракты (выпущенные до `B`, погашенные после `B + M` или
  непогашенные) **исключаются** из контрактных ошибок; их количество сохраняется
  в `incomplete_contracts_excluded`, а число полных — в `complete_contracts_count` (`K`).
- Нормировка и знак: `z_k = net_pnl_k / (size_shares_k * issue_spot_k)`,
  `epsilon_k = -z_k` (положительная ошибка означает shortfall).
- Внутри запуска (одинаковый вес каждого полного контракта):
  - `hedging_error_mean = mean(epsilon_k)`
  - `hedging_error_rmse = sqrt(mean(epsilon_k^2))`
  - `hedging_error_tail_loss` — среднее `ceil(0.05 * K)` наибольших `epsilon_k`
- При `K == 0` все три поля равны `null` (`NA`), **не нулю**.

## 2. Статистический анализ (`finmath.statistics`)

1. **Единица анализа — market seed.** Матрица проверяется на уникальность ключей
   и полноту всех парных ячеек; молчаливая complete-case фильтрация запрещена.
2. **Три подтверждающие гипотезы (`alpha = 0.05`, односторонние `less`):**
   - `H1`: парный t-test по `D_V(s, c0) = V(s, dl, c0) - V(s, bs, c0)`, `df = N - 1`.
   - `H2`: парный t-test по `D_U(s, c0) = U(s, dl, c0) - U(s, bs, c0)`, `df = N - 1`.
   - `H3`: внутрисеменной OLS slope `b_s` разности `D_V(s, c_j)` по
     `x_j = c_j / c0 = [0, 0.5, 1, 2, 4]`, затем одновыборочный t-test по `b_s`
     (`df = N - 1`, без наивных pooled OLS SE).
3. **Поправка Holm (`holm_adjust`):** по трём гипотезам `H1/H2/H3`; сохраняются
   `p_raw`, `p_adjusted`, `statistic`, `df`, `n_seeds`, естественный размер эффекта,
   относительное изменение (`null` при нулевом среднем BS) и `d_z = mean / sd`.
4. **Вырожденные случаи (`sd == 0`):**
   - `mean == 0`: `statistic = 0`, `p_raw = 1`, `t_ci = None` (`degenerate=True`).
   - `mean != 0`: искусственное `p = 0` **не присваивается**; `statistic = None`,
     `estimable = False`, `p_raw = 1` (консервативно для Holm), `rejected = False`,
     `t_ci = None`.
   - Точечный percentile bootstrap при нулевой дисперсии помечается `degenerate=True`
     без заявления о 95% покрытии.
5. **Доверительные интервалы с явным типом покрытия:**
   - Маргинальный двухсторонний 95% t-интервал (`coverage_type="marginal"`).
   - Семейный Bonferroni t-интервал уровня `1 - alpha / 3` (`coverage_type="familywise-bonferroni"`).
   - Маргинальный 95% **whole-market-seed-block percentile bootstrap**
     (`resamples = 20_000`, `seed = 71001`): в каждом повторе пересэмплируются
     индексы целых seed-блоков (не дни и не агенты), одновременно для всех
     гипотез, уровней комиссий и компараторов (`bs`, `leland`, `band`).
6. **Диагностика распределений (`distribution_diagnostics`):**
   квантили, `IQR`, выборочные `skewness` и `excess_kurtosis`, крайние seeds,
   выбросы по `1.5 * IQR`, leave-one-seed-out оценки и флаг смены знака,
   нормальные QQ-точки (Blom) и гистограмма, плюс флаг расхождения `t_ci` и
   `bootstrap_ci` по покрытию нуля.


## Исправления review и контракт входов (28.11.2026)

- Метрики имеют `schema_version=2`: `equity_observed_days` считает observed-дни
  с известным минимумом индивидуальных equity. `negative_equity_days` и
  `min_hedger_equity` возвращают `null`, пока покрытие меньше `observed_days`.
  Суммарный equity не заменяет индивидуальные минимумы: −10 и +20 маскируют
  отрицательный счёт. Старые summaries v1 нужно пересчитать из журнала.
- `analyze_protocol_matrix(rows, seed_manifest=path)` defaults to final mode.
  It reads the 50 expected uint64 seeds from the authenticated manifest and requires
  exactly four policies × five commissions × 50 seeds, including every complete seed block.
- Для малых синтетических/validation примеров явно указывать `mode="fixture"`;
  в результате сохраняется `analysis_mode`. Дубликаты и неполные блоки присутствующих
  политик всё равно отклоняются. Этот режим не подтверждает полноту final-test.
- Дисперсия считается по отклонениям от опорного значения; ковариация OLS —
  по `d_j-d_0`. Постоянные ненулевые разности дают `estimable=False, p_raw=1`;
  плоские кривые с любыми уровнями дают ровно нулевые наклоны.


## Исправления review: сопоставимость и отсутствующие RMSE (30.11.2026)

В `mode="final"` каждая строка дополнительно проверяется по фиксированному
протоколу: `burn_in_days=500`, `observed_days=2000`, `days_per_year=252`,
`hedger_count=40`. Проверка действует для `RunMetricsRow` и JSON mappings
до извлечения рядов H1–H3. Даже одинаковые между политиками, но отличающиеся
от протокола параметры отклоняются. В `mode="fixture"` разрешены короткие
примеры и иные календари; этот режим не заменяет final analysis.

Описательные сравнения сохраняются для каждого компаратора, комиссии и
метрики, включая RMSE при `K=0`. В каждой `DescriptiveContrastRow`:

- `n_seeds` — полное число исходных seed-блоков;
- `n_complete_pairs` — число seeds, где оба значения метрики известны;
- `n_missing_pairs` — число seeds, где отсутствует хотя бы одно значение
  (seed с двумя отсутствующими значениями считается один раз).

Если `n_missing_pairs > 0`, `estimate`, `relative_change` и `bootstrap_ci`
равны `None` (`null` в JSON, `NA` в таблице). Bootstrap для такого сравнения
не рассчитывается: оставшиеся пары не превращаются в скрытую complete-case
выборку. Исходный набор seeds, H1–H3 и сравнения без пропусков сохраняются.
Таким образом, финальная таблица по-прежнему содержит все 15 RMSE-сравнений
(3 компаратора × 5 комиссий), а полная описательная таблица — 75 строк.
Потребители результата должны учитывать nullable `estimate` и `bootstrap_ci`;
формат входных run metrics v2 не изменён.

## Диагностика неблагоприятных исходов

В [§6.7 протокола](protocol.md) предусмотрены описательные сравнения условий,
при которых снижение волатильности может сопровождаться потерями или остановкой
торговли. Раздел `Failure Diagnostics` в Markdown соответствует полю
`failure_contrasts` в JSON. В полной матрице это ещё 120 строк
(8 показателей × 3 сравнения × 5 ставок). Исходные 75 строк
`descriptive_contrasts` и семейство H1–H3 сохраняются отдельно.

| Показатель | Значение в одном запуске |
| --- | --- |
| `max_drawdown` | Максимальная просадка цены, в долях |
| `no_trade_day_share` | Доля дней без сделок |
| `unfilled_hedge_demand_share` | Доля неисполненного объёма заявок хеджеров после применения лимитов |
| `limit_hit_count` | Число срабатываний лимитов |
| `negative_equity_days` | Число дней, когда хотя бы у одного хеджера капитал отрицателен |
| `min_hedger_equity` | Минимальный капитал среди хеджеров и дней, в денежных единицах |
| `mean_open_calls_shares` | Средний за день объём открытых коротких call, в акциях |
| `hedging_error_tail_loss` | Средняя нормированная потеря по худшим 5% полных контрактов запуска. Число контрактов округляется вверх |

Для каждой ставки (0, 5, 10, 20, 40 б.п.) из значения DL вычитаем значение
BS, Leland или band для того же seed. Усредняем разности с одинаковыми весами.
Например, разность долей `+0.01` означает рост на 1 процентный пункт.
Для минимального капитала положительная разность означает более высокий минимум.
В каждом из 20 000 повторов bootstrap используются те же блоки seed, что и для
H1–H3. Интервалы маргинальные, уровень 95%. Новых проверок гипотез нет.

При пропуске хотя бы одной пары сохраняются счётчики пар, а оценка, относительное
изменение и интервал получают `null` в JSON и `NA` в Markdown. Нулевое среднее
компаратора делает неопределённым только относительное изменение. При одинаковых
разностях на всех 50 сценариях показываем точку с пометкой `degenerate` без заявления
о 95% покрытии. Неполная из-за технического сбоя матрица блокирует итоговый анализ.

После разрешения final-test и завершения всех 1 000 ячеек можно получить оба
отчёта за один запуск. Укажите новые имена файлов в локальном каталоге.

```sh
uv run --locked python -m finmath.statistics.cli \
  --mode final --input "$FINAL_WORK/matrix/metrics.json" --seed-manifest "$FINAL_SEEDS" \
  --output-json "$FINAL_WORK/analysis.json" --output-markdown "$FINAL_WORK/analysis.md"
```

## Run row validation

Direct construction and JSON loading enforce the same v2 rules. Matrix analysis also
revalidates existing row objects before indexing them by policy, cost and uint64 seed.
Drawdown, the no-trade day share, the unfilled hedge demand share and the zero-booked-fee
share are in `[0, 1]`. Equity coverage cannot exceed the observed window. With full coverage, the sign of the minimum equity must agree with
the number of negative-equity days. A positive completed-contract count requires all
three error metrics, with the fixture exception described below. Tail loss must be at
least the mean error, and RMSE must be at least the absolute mean error. For a single
completed contract, tail loss equals the mean and RMSE equals the absolute mean.
The consistency checks allow relative rounding only; zero RMSE requires zero mean
and tail loss.

A zero-cost row cannot report paid commissions or a zero-booked-fee share. Research
rows with no trades have zero volume, commission, volatility and drawdown. Hedger
volume cannot exceed both sides of the market fills. Per-hedger P&L must match the
observed P&L divided by a positive hedger count representable as a finite float.

## Daily observations for run summaries

`summarize_run` uses total hedger equity at the burn-in boundary and the last observed
step for observed P&L. Lifetime P&L also requires a step-zero equity observation.
When that observation is unavailable, lifetime P&L is `null`.

Each observed day must report hedger executed, requested and unfilled shares, hedger
commission, limit hits and open call shares. At positive cost it must also report both
fee fill counts. Supply an explicit zero for a measured zero, including on quiet days.
Missing required observations raise an error with the field name and step. Intermediate
total equity and burn-in order diagnostics are optional.

## Rust journal v1 fixture rows

The experiment registry writes a version 2 metrics row with `fixture_only: true` for each
real Rust fixture run. Market volume counts both-party fills once. Hedger volume and
`total_commission_paid` count each participating hedger. The legacy `total_fees_observed`
field includes fees from both sides of every trade. Terminal P&L comes from posted
valuations. Open call shares are measured after the day's settlements and issues.

The journal records contract lifetimes, so complete and excluded counts are available.
All three contract error measures and daily individual equity diagnostics remain null.
`equity_observed_days` is zero. When a journal includes
[`hedge_orders`](architecture/strategy-integration.md#run-and-inspect-a-scenario),
the adapter reconciles each signed order and position with the auction postings. The
unfilled share divides the observed unfilled volume by the observed volume submitted
after limits. The limit count uses the observed window. Both fields remain null for
journals without order diagnostics. Fixture analysis accepts these rows. Final analysis
rejects them.

## Run the final analysis

After the #17 freeze allows opening the private manifest, run the following command
from the repository root. Supply a JSON array containing the 1,000 metrics rows.

```sh
uv run --locked python -m finmath.statistics \
  --rows /path/to/metrics.json \
  --seed-manifest /path/to/final-test-seeds.json > analysis.json
```

The API call is `analyze_protocol_matrix(rows, seed_manifest=Path(...))`.
Both entry points read the ratified `research/protocol-v1.json` bundled with the
package. The [#17 freeze](https://github.com/incRED1bl/Deep-Hedging/issues/17#issuecomment-7673045218)
pins the model for #18. Use the reviewed release commit in main. The runner
and analysis verify the protocol approval, digest and release flag before
opening the private manifest. Both statistics entry points pin the same bytes.

Transfer the original file unchanged, including whitespace. Its
`seeds_uint64_decimal` array holds 50 unique unsigned decimal strings. The
loaders also accept a bare array or an object with a `seeds` array for existing
fixtures. Objects containing both fields are rejected. The result records
`protocol_sha256` and `seed_manifest_sha256`. It uses the registered alpha,
CI level, bootstrap resample count and bootstrap seed.
For exploratory settings, call `analyze_protocol_matrix(..., mode="fixture", ...)`.

## Statistics CLI for tabular input and reports

`finmath.statistics.cli` reads run-level metrics from SQLite (`.sqlite` or `.db`,
table `runs`), JSON Lines (`.jsonl` or `.ndjson`), or JSON.

```sh
uv run --locked python -m finmath.statistics.cli \
  --input runs.sqlite \
  --mode fixture \
  --output-json report.json \
  --output-markdown report.md
```

For `--mode final`, pass `--seed-manifest <path>` (also accepted as
`--expected-seeds <path>`). This CLI uses the same registered protocol and
manifest checks described above. Final reports and the JSON summary include
`protocol_sha256` and `seed_manifest_sha256`. Final mode uses the protocol's
bootstrap settings. Fixture mode permits overrides.

The CLI refuses to overwrite output files. If neither output option is supplied,
it prints the Markdown report to stdout.

## Таблицы и графики для отчёта

Из одного `analysis.json` можно [получить и побайтно проверить таблицы и SVG](analysis-exhibits.md)
для H1–H3, чувствительности к комиссии и сопоставления оборота с риском хеджеров.
На демонстрационных данных укажите `--mode fixture`.
