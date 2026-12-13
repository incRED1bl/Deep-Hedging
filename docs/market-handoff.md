# Передача выбранной модели в интерактивный рынок

`prepare` повторяет replay-отбор по проверенному реестру и классическому replay, сверяет переданный отчёт целиком и передаёт исходный receipt и результаты выбранного запуска в `prepare-freeze` из #61. Он записывает выбранный checkpoint и **план** 50 validation seeds × 4 политики × 5 комиссий. Ни одна из 1 000 ячеек этой командой не запускается.

```bash
uv run --locked --group release python -m finmath.market_handoff prepare \
  --registry "$REGISTRY" \
  --classical "$CLASSICAL" --classical-sha256 "$CLASSICAL_SHA256" \
  --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA256" \
  --release "$RELEASE" \
  --market-config "$MARKET_CONFIG" --market-config-sha256 "$MARKET_CONFIG_SHA256" \
  --market-commit "$MARKET_COMMIT" \
  --output "$HANDOFF"
```

Контрольные суммы selection, classical replay и рыночного конфига передаются из проверенного источника. `MARKET_COMMIT` — независимо выбранный полный Git SHA кода исследования. Его фиксируют отдельно от коммита, использованного при обучении. Финансовые параметры конфига сверяются с `simulation-config.json` в закреплённом #21 release. Популяция, длительность, календарь и срок call соответствуют протоколу. Индивидуальные seed и комиссия берутся из ячейки.

В `candidate/` лежат точные байты выбранного checkpoint, selection, принятый P&L, подтверждённый receipt и provenance из #61. `handoff.json` фиксирует хеши подготовленной модели, базового рыночного конфига и `market-plan.json`. Вывод команды содержит `handoff_sha256` и `market_plan_sha256`. Передавайте их получателям независимо от соответствующих файлов.

### Ячейка плана

Ключ состоит из `seed` как точной десятичной строки, `policy` из `bs/leland/band/dl` и целой `cost_bps` из `0/5/10/20/40`. Идентификатор имеет вид `validation-30000-band-10bps`. Зарегистрированных validation seeds ровно 50, от 30000 до 30049.

`requested` содержит CLI-метод (`dl` передаётся как `neural`), долю односторонней комиссии `one_way_commission=cost_bps/10000`, `band_half_width` для band и `checkpoint_sha256` для DL. Полуширина выражена в долях экспозиции call. Два последних поля равны `null` в ячейках, где они неприменимы. Все DL-ячейки используют один и тот же checkpoint.

`effective_config_sha256` соответствует исходному базовому конфигу с заменой `seed` на целое значение ячейки и `one_way_commission` на её ставку. Сериализация — `json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n"`, UTF-8. Остальные параметры берутся из зафиксированного конфига.

Узкие точки входа примера Rust принимают значения явно.

```bash
run_scenario "$EFFECTIVE_CONFIG" band "$JOURNAL" --band-width 0.025 --hedge-orders
run_scenario "$EFFECTIVE_CONFIG" neural "$JOURNAL" --checkpoint "$HANDOFF/candidate/checkpoint.json" --hedge-orders
```

Укажите полуширину из конкретной ячейки. В opening journal проверяются `metadata.policy.half_width` и точный `metadata.policy.checkpoint_json`. `--checkpoint` принимает переносимый checkpoint v2. Для старого режима fixture остаётся явный позиционный путь к синтетической модели.

### Export a completed validation cell

Run the exact `run_scenario` arguments emitted by `scripts/prepare_market_cell.py`.
The generated command enables `--hedge-orders`. Use the completed journal as the input to the exporter.

```bash
uv run --locked --group release python -m finmath.market_cell_export \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA256" \
  --scenario-id "$SCENARIO_ID" --cell-dir "$CELL_DIR" --output "$CELL_EVIDENCE"
```

The exporter writes one source row in `source.json`, one completed report row in `run.json`,
and the corresponding `records` array in `actions.json`. These feed the matrix artifacts below.
Each action pairs the original six inputs and sigmoid output with the absolute target sent to the
executor at close t, and the order, limits and booked fills from auction t+1.
The exporter checks the cell against the handoff contract and replays its sampled checkpoint actions.

### Run the validation matrix

Build `run_scenario` in release mode from the plan's `market_source_commit`. Use the
versioned train/validation release and its independent pin to check the plan inputs.
Obtain the build record and its SHA256 from the producer who verified the checkout
and compiled it. The JSON record has `source_commit`, `executable_sha256` and
`build`. Use the full Git SHA, the SHA256 of `run_scenario` and the JSON object
from `run_scenario --build-info`, respectively. The runner checks them before it
executes validation cells.

```bash
uv run --locked --group release python scripts/run_market_validation.py \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA256" \
  --release "$RELEASE" --dataset-pin "$DATASET_PIN" \
  --executable "$RUN_SCENARIO" --build-pin "$BUILD_PIN" \
  --build-pin-sha256 "$BUILD_PIN_SHA256" --work "$VALIDATION_WORK" --workers 4
```

Repeat the command with the same work directory to resume. The runner checks the
plan, executable, and completed cell receipts, including their journal hashes,
before skipping completed cells. `--limit N` runs the first N cells for a pilot and
leaves the same work directory ready for the full run. Each failed cell records its
reason in `attempts.jsonl` and can be retried in a fresh staging directory. A
completed cell with economic losses remains in the matrix. If the matrix already
exists, resume also checks every published source row, run metric and action
against the completed cells.

After all 1,000 cells complete, `matrix/source/` contains the pinned source index
and its cell directory. `matrix/` also contains the run metrics, original sampled
actions and provenance. The journals remain in `cells/` for the producer's audit.

The matrix runner retains the example figure window below. To retain other windows,
pass `--figure-window HEDGER_ID FIRST_STEP LAST_STEP` to the single-cell exporter.
Use the same hedger and inclusive close bounds as `figure_windows` in the report.
For example, `--figure-window 160 500 520` retains decisions from close 500 through close 519.
Close 500 is the opening balance for the observed window. A later starting close also needs the
preceding decision to account for its auction. The export keeps every decision needed by the
windows, including closes with no fills, alongside the fill-outcome samples.

Each seller holds one short call at a time. At expiry the booked payoff settles that call.
The successor's premium equals its mark at issuance. The change in the seller's marked ledger
P&L between the issue and expiry closes therefore includes the contract cash flows and marks
carried stock at both boundaries. This supplies every eligible contract row on the validation
protocol's zero-funding baseline. Daily marked equity also supplies the individual equity diagnostics.

### Сборка отчёта после полного прогона

Проверяющему нужен рабочий каталог завершённого `scripts/run_market_validation.py`
с `identity.json`, `matrix/` и `cells/`, включая исходные журналы. Получите
`HANDOFF_SHA256` от автора передачи модели, а `MARKET_SOURCE_SHA256` из записи
о завершении runner по независимому каналу. Второй хеш относится к индексу
`matrix/source/market-source.json`. Для `EVIDENCE_DIR` укажите новый каталог
за пределами входных директорий.

```bash
uv run --locked --group release python -m finmath.market_handoff report \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA256" \
  --release "$RELEASE" --work "$VALIDATION_WORK" \
  --market-source-sha256 "$MARKET_SOURCE_SHA256" --output "$EVIDENCE_DIR"
```

Команда сверяет план, опубликованную матрицу и квитанции всех 1 000 ячеек.
Хеш исполняемого файла закреплён в индексе. Сведения о компиляторе и профиле
сборки команда сверяет по локальным записям runner. Она повторно читает
журналы для проверки SHA256. Проверка
воспроизводит действия checkpoint на выборке всех 250 DL-ячеек и сверяет
позиции и сделки на графике из журнала с наблюдениями в закреплённом экспорте.
После успешной проверки команда публикует три файла одной операцией.

- `interactive-validation.json` содержит все результаты, включая убыточные.
- `actions.json` содержит исходные контрольные действия на validation.
- `positions-and-trades.svg` показывает хеджера 160 в `validation-30000-dl-0bps`
  за закрытия 500–520.

Сохраните `evidence_sha256` из JSON-вывода и передайте его отдельно от каталога
отчёта как `EVIDENCE_SHA256`. Для последующего `finalize` используйте
`MARKET_SOURCE_FILE="$VALIDATION_WORK/matrix/source/market-source.json"` с тем же
независимым `MARKET_SOURCE_SHA256` и соседним каталогом `market-source-cells/`.
Статус `passed` подтверждает техническую сверку. Команда сохраняет исходный
выбор модели, не создаёт freeze и не использует финальные test seeds.
Визуальную проверку и решение команды о заморозке зафиксируйте отдельно.

### Входы интерактивной проверки

Лев и Даня передают исходный экспорт исследовательского runner #15 и значение его SHA256 из их проверенного канала. Отдельно проверяющий интерактивную validation передаёт файл отчёта, действия, графики и значение SHA256 отчёта. Отчёт и исходный экспорт привязаны к одному плану и исполняемому файлу, а хеши опубликованы независимо от файлов. Эти pins обнаруживают замену полученных байтов. Подлинность запуска и опубликованных commitments подтверждают владельцы runner. Проверка читает экспортированные записи и commitments полных журналов. Полные журналы ячеек остаются у владельцев runner.

#### Исходный экспорт `market-source.json`

For the chunked journal, indexed source v2 and measured resource usage, see [Market journal and source storage](market-evidence-storage.md).

Профиль версии `schema_version=1` имеет поля `purpose=interactive_market_runner_source`, `split=validation`, `fixture_only=false`, `final_test_included=false`, `source_commit`, `executable_sha256`, `plan_sha256` и `runs`. Экспорт содержит ровно 1 000 строк с уникальными идентификаторами.

| Поле строки | Источник и единицы |
| --- | --- |
| `scenario_id` | Идентификатор ячейки плана. |
| `effective_config_json` | Точный текст применённого конфига, в котором SHA256 совпадает с ячейкой. |
| `opening` | Исходный объект записи шага 0. Сверяются `step`, `close_ticks`, `metadata.seed`, комиссия, instrument/cash/lot, календарь, длительность, агенты, лимиты, call, `metadata.policy.method` и фактически использованные ширина или текст checkpoint. Модель сравнивается по SHA256 исходного текста. |
| `journal_sha256` | SHA256 канонического JSON-объекта `{"files": [...]}` с записью `{"path", "size_bytes", "sha256"}` для каждого файла полного исходного журнала. Пути относительны корню журнала и отсортированы лексикографически. JSON использует тот же UTF-8 формат с завершающим переводом строки, что и эффективный конфиг. |
| `observations` | Исходные записи решений и соответствующих stock fill postings. Формат ниже. |
| `contract_outcomes` | Исходные строки подучёта всех полностью завершённых контрактов observed-окна. Формат ниже. |
| `ledger_totals` | Фактические суммы за 2 000 observed переходов. Два значения equity относятся к закрытиям 500 и 2500. |

Каждый `ledger_totals` содержит целые `hedger_requested_lots` и `hedger_unfilled_lots` по всем хеджерам. Requested здесь означает поданную после применения лимитов сторону заявки. Сумма фактических лотов равна их разности. `hedger_commission_cash_units`, `hedger_equity_burn_in_cash_units` и `hedger_equity_terminal_cash_units` выражены в целых cash units квотируемой валюты. Сохраняются `positive_cost_fills` и `zero_booked_fee_fills` по bilateral stock fill, где комиссия каждой стороны считается из фактического booked notional. В ячейке с нулевой ставкой счётчики этих fills равны нулю. `full_fill_orders`, `partial_fill_orders`, `unfilled_orders` считают непустые поданные заявки по степени исполнения. Представьте по одному исходному наблюдению для каждого обнаруженного случая. Если заявок нет, представьте исходное наблюдение без заявки. `complete_contracts_count` — положительное число фактически погашенных циклов с выпуском не раньше close 500 и погашением не позже close 2500. Оно должно совпадать с числом строк контрактного учёта и метриками ячейки. Проверка сверяет комиссию и разность equity с точными целыми суммами по `cash_decimal_places`. Допустимы ближайшее значение binary64 либо абсолютная погрешность меньше половины cash unit. Разность equity вычисляется в целых cash units. Для P&L на хеджера и абсолютной погрешности денежная единица дополнительно делится на число хеджеров.

Запись `observations` ключуется `(observation_step, hedger_id)` внутри ячейки. Наблюдается close t, а соответствующие fills относятся к аукциону t+1. `opening_lots`, `requested_lots` до лимитов, `submitted_lots` после лимитов и `closing_lots` — целые с направлением. Положительные изменения означают покупку, отрицательные продажу. Отдельно записываются булево `limit_hit`, целое `stock_cash_delta_units` по исполненным stock fills и список фактических `fills` этого хеджера. В fill используются `type=fill`, `buyer`, `seller`, положительные `lots`, `price_ticks`, `fee_account`, `notional` и `fee_per_side` в форме `{currency, units}`. Сверяются округление, знаки, частичное/полное исполнение, комиссионные проводки и изменение позиции. Список fills остаётся пустым, когда исполнений не было.

Проверка считает запрошенные после лимитов, исполненные и неисполненные лоты по абсолютным величинам на стороне каждого хеджера. Эти объёмы, число наблюдений каждого исхода и сумма комиссий выборки не могут превышать соответствующие итоги ячейки. Если в одной сделке участвовали два хеджера, её объём и комиссия относятся к обеим сторонам, а для счётчиков bilateral fills сделка учитывается один раз. Для двух наблюдаемых контрагентов сверяется кратность совпадающих проводок в аукционе по сторонам, цене и лотам. Повторные фактические проводки с одинаковыми параметрами сохраняются.

В `contract_outcomes` передайте по одной строке из контрактного учёта runner #15 с уникальным внутри ячейки `id`, целыми `issued_at`, `expires_at`, `size_shares`, `issue_close_ticks`, `net_pnl_cash_units` и признаком `settled=true`. Включаются только выпущенные не раньше close 500 и фактически погашенные к close 2500 включительно контракты. Цена акции при выпуске берётся из исходного close в ticks. Чистый P&L короткого контракта берётся из закрытого контрактного подучёта и выражен в целых cash units инструмента. Проверка пересчитывает `epsilon = -net_pnl_cash_units / (size_shares * issue_close_ticks * tick_value_per_share)`, затем сверяет mean, RMSE и среднее худших 5% по общей [методике #13](metrics-and-statistics.md). Допуск сверки — восемь шагов binary64 на масштабе RMSE или абсолютного значения метрики, в зависимости от того, что больше. Неполные контракты не нужны в этом экспорте.

Для DL берите наблюдения с активным short call. Сохраняйте `observation` с `close_ticks`, `strike_ticks`, целым `expires_at` и `annualized_volatility` в долях, исходные `features` в порядке модели, `target_fraction` и переданный executor абсолютный `target_shares`. Поддерживается несколько записей одной ячейки. Отчёт сверяет признаки с данными close t и действительной начальной позицией, затем воспроизводит действие checkpoint и целое число запрошенных лотов. Для остальных политик достаточно записей решений, лимитов, fills и позиций.

#### Отчёт и пакет действий

Каталог отчёта содержит `interactive-validation.json`, `actions.json` и все заявленные SVG/PNG. `interactive-validation.json` использует [профиль #17](freeze-fixture.md) и дополнительно объявляет `purpose=interactive_market_validation`, `fixture_only=false`, `final_test_included=false`, `plan_sha256`, те же `provenance` и `executable_sha256`, `source_sha256` исходного экспорта и `artifact_sha256` для действий и всех графиков.

- В `runs` ровно 1 000 завершённых строк с `scenario_id`, `status=completed`, `effective_config_sha256`, `journal_sha256`, `source_record_sha256`, `applied` в форме `requested` и `metrics` по существующей [схеме RunMetricsRow v2](metrics-and-statistics.md). Хеш `source_record_sha256` вычисляется той же канонической сериализацией, что и хеш конфига, над исходной строкой `market-source.json`.
- Сделки из выборки задают нижнюю границу для `executed_shares_per_day` и `dollar_volume_per_day`. Каждая двусторонняя сделка учитывается один раз. Одна сделка на 0,01 акции стоимостью 1 USD за окно в 2 000 дней даёт минимум 0,000005 акции и 0,0005 USD в день. При таком наблюдении `no_trade_day_share` не может превышать 1 999/2 000. Для обоих средних объёмов допускается округление вниз на восемь соседних значений binary64 при переводе дневных объёмов в акции и валюту, суммировании и делении на длину окна. Долю дней без торгов сверяют по целому числу дней с исполнениями. Дополнительные сделки вне выборки могут увеличить оборот и число торговых дней.
- `scenario_ids` в отчёте — 250 идентификаторов DL-ячеек. В каждой записи `actions.json` добавляются `observation_step` и `hedger_id` к `scenario_id`, `fee_bps`, `features` и `target_fraction` из #17. Покрываются все заявленные DL-наблюдения без дублей.
- Each `figure_windows` entry names a planned `scenario_id`, a `hedger_id`, inclusive `first_step` and `last_step`, and the `measurements` to plot. Separate figures may cover `positions` and `trades`. The complete set must cover both.
- `limitations` раскрывает ограничения переноса. Критерий отбора checkpoint не пересчитывается по интерактивным результатам. Проверка P&L, исполнения и лимитов не предъявляет порога к эффекту на волатильность или победе над BS.

### Приёмка и freeze

To reproduce the report figure independently, use the original journal and the exact scenario ID as the label. This command plots agent 160 over closes 500–520 in the zero-fee DL cell.

```bash
JOURNAL="$VALIDATION_WORK/cells/validation-30000-dl-0bps/journal"
CHECK_DIR=$(mktemp -d)
uv run --locked --group release python -m finmath.hedge_diagnostics "$JOURNAL" \
  --handoff --agent 160 --start 500 --end 520 --label validation-30000-dl-0bps \
  --measurements positions trades --output "$CHECK_DIR/positions-and-trades.svg"
cmp "$CHECK_DIR/positions-and-trades.svg" "$EVIDENCE_DIR/positions-and-trades.svg"
```

Include a checked observation for every pictured auction, including auctions without fills. Auction `t+1` uses fills and closing holdings from observation `t`. Consecutive holdings must reconcile. At the burn-in boundary, close 500 supplies the opening position and the first observed auction is 501. The example requires observations 500–519. A window of closes 510–520 requires observations 509–519.

Freeze regenerates the declared panels from these observations and compares the image bytes. For PNG use a `.png` filename with the same command. The locked rasterizer and bundled font determine the PNG output. Record the team's visual review and interpretation separately in the review of the handoff.

```bash
uv run --locked --group release python -m finmath.market_handoff finalize \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA256" \
  --release "$RELEASE" \
  --evidence "$EVIDENCE_DIR" --evidence-sha256 "$EVIDENCE_SHA256" \
  --market-source "$MARKET_SOURCE_FILE" --market-source-sha256 "$MARKET_SOURCE_SHA256" \
  --output "$FREEZE"
```

Отсутствующие входы команда перечисляет по именам. Для проверки наличия можно опустить контрольные суммы ещё не полученных evidence и market source. После проверки команда атомарно публикует комплект, который повторно читает обычный `finmath.freeze_fixture --release`. Исследовательский runner, экспорт исходных записей, фактические результаты 1 000 ячеек и визуальная проверка команды нужны перед исследовательской заморозкой. Синтетический загрузчик `--fixture` остаётся доступен для проверки inference.

### Run the final-test matrix

After the team accepts the #17 freeze and records the final seed release in the
registered protocol, provide the accepted freeze SHA256, its train/validation
release, the separately held seed manifest and a pinned release build from the
market source commit in the freeze.

Run from the same clean Git revision of the Python runner and `finmath` package
throughout the experiment. Keep the protocol and Python environment files
(`pyproject.toml`, `uv.lock`, `.python-version`) at that revision. Ignored local
environments and inputs under `artifacts/` can stay in the checkout.
The runner records Git HEAD as `experiment_commit` in `identity.json` and
`matrix/provenance.json`. Use it for the [submission](research-release.md).
The simulator's `source_commit` remains pinned by the freeze. Resuming requires
the same `experiment_commit`, even when the simulator is unchanged.

```bash
uv run --locked --group release python scripts/run_market_final_test.py \
  --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" \
  --release "$RELEASE" --seed-manifest "$FINAL_SEEDS" \
  --executable "$RUN_SCENARIO" --build-pin "$BUILD_PIN" \
  --build-pin-sha256 "$BUILD_PIN_SHA256" --work "$FINAL_WORK" --workers 6
```

The runner verifies the freeze and build before reading the registered seed
manifest. It uses the frozen checkpoint, market configuration and band widths
for all 50 seeds and five fee levels. Use a separate work directory for this
matrix. Repeat the command with the same directory to verify and skip completed
cells. A failed cell can be retried without discarding economic losses in
successful cells.

Once all 1,000 cells are complete, `matrix/metrics.json` contains the rows for the
[final statistics CLI](metrics-and-statistics.md#run-the-final-analysis).
`matrix/provenance.json` records the metrics and source hashes, freeze hash,
protocol and seed manifest hashes, and simulator build. Keep the work directory
for the audit of individual cells.
