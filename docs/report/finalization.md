# Воспроизведение таблиц и подготовка итогового отчёта

[Текст исследования](study.md) пока описывает валидацию. Итоговые данные
появятся после [фиксации стратегий](https://github.com/incRED1bl/Deep-Hedging/issues/17),
[прогона закрытой выборки](https://github.com/incRED1bl/Deep-Hedging/issues/18)
и [проверки анализа](https://github.com/incRED1bl/Deep-Hedging/issues/19).
Сохраните в тексте сведения об отборе и валидации с явной пометкой выборки.

## Как повторить расчёт по валидации

Задайте `VALIDATION_WORK` как каталог полного
[прогона валидации](../market-handoff.md#run-the-validation-matrix) с файлом
`matrix/runs.json` и каталогом [`matrix/source/`](../market-evidence-storage.md#producer-and-freeze).
В `MARKET_SOURCE_SHA256` укажите полученную отдельно от владельца прогона
контрольную сумму `matrix/source/market-source.json`. Для [исходного прогона](https://github.com/incRED1bl/Deep-Hedging/issues/15#issuecomment-7548950633)
и [независимого повтора](https://github.com/incRED1bl/Deep-Hedging/issues/16#issuecomment-7649390128)
суммы различаются, поскольку индекс включает хеш исполняемого файла.

Запустите команду из корня репозитория. Она сверит SHA-256 файла метрик
с закреплённым ниже значением, проверит индекс и каждую из 1 000 ячеек.
Число частично исполненных заявок хеджеров за дни 501–2 500 берём из
`ledger_totals` каждой ячейки. В `runs.json` этого счётчика нет.

```bash
PYTHONPATH=src python -B - "${VALIDATION_WORK:?}/matrix" "${MARKET_SOURCE_SHA256:?}" <<'PY'
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean

from finmath.market_evidence import encode_evidence, parse_evidence_object, read_evidence_file
from finmath.market_source import CELL_DIRECTORY, SOURCE_NAME, source_rows

matrix = Path(sys.argv[1])
runs_sha256 = "61e1472331095714b1cd1e5d0f2641231a0a4d10735500138e349c4e54895962"
data = read_evidence_file(matrix / "runs.json", runs_sha256)
rows = parse_evidence_object(data, "runs.json")["runs"]
directory = matrix / "source"
data = read_evidence_file(directory / SOURCE_NAME, sys.argv[2])
source = parse_evidence_object(data, SOURCE_NAME)
if (
    source["schema_version"] != 2
    or source["split"] != "validation"
    or source["purpose"] != "interactive_market_runner_source"
    or source["fixture_only"] is not False
    or source["final_test_included"] is not False
):
    raise ValueError("Expected the indexed validation export")

seeds = range(30000, 30050)
policies = ("bs", "leland", "band", "dl")
fees = (0, 5, 10, 20, 40)
index = {}
pending = {}
for row in rows:
    m = row["metrics"]
    key = int(m["seed"]), m["policy"], m["cost_bps"]
    name = "validation-{}-{}-{}bps".format(*key)
    if key in index or row["scenario_id"] != name or row["status"] != "completed":
        raise ValueError(f"{name}: duplicate, mismatched or incomplete run")
    if m.get("fixture_only", False) or m["equity_observed_days"] != m["observed_days"]:
        raise ValueError(f"{name}: fixture or incomplete equity data")
    index[key] = m
    pending[name] = row["source_record_sha256"]
if set(index) != set(product(seeds, policies, fees)):
    raise ValueError("Unexpected validation matrix")

partial = 0
for cell in source_rows(source, directory / CELL_DIRECTORY):
    name = cell["scenario_id"]
    if sha256(encode_evidence(cell)).hexdigest() != pending.pop(name, None):
        raise ValueError(f"{name}: source differs from runs.json")
    count = cell["ledger_totals"]["partial_fill_orders"]
    if type(count) is not int or count < 0:
        raise ValueError(f"{name}: invalid partial fill count")
    partial += count
if pending:
    raise ValueError(f"Missing {len(pending)} source cells")


def avg(policy, cost, field):
    return fmean(index[s, policy, cost][field] for s in seeds)


v = "annualized_realized_volatility"
u = "executed_shares_per_day"
rmse = "hedging_error_rmse"
commission = "total_commission_paid"
pnl = "net_pnl_observed"
for p in policies:
    print(p, 100 * avg(p, 10, v), avg(p, 10, u), 100 * avg(p, 10, rmse),
          avg(p, 10, commission), avg(p, 10, pnl))
for c in fees:
    gap = avg("dl", c, v) - avg("bs", c, v)
    relative = avg("dl", c, u) / avg("bs", c, u) - 1
    print(c, 100 * gap, 100 * relative, 100 * avg("dl", c, rmse))
for field in ("hedging_error_tail_loss", "unfilled_hedge_demand_share", "max_drawdown"):
    print(field, [100 * avg(p, 10, field) for p in policies])
print("partial hedge orders", partial)
print("contracts", sum(m["complete_contracts_count"] for m in index.values()))
print("losses", sum(m["net_pnl_observed"] < 0 for m in index.values()))
print("limits", sum(m["limit_hit_count"] for m in index.values()))
print("negative equity days", sum(m["negative_equity_days"] for m in index.values()))
print("minimum hedger equity", min(m["min_hedger_equity"] for m in index.values()))
print("no-trade days", sum(m["no_trade_day_share"] * m["observed_days"] for m in index.values()))
PY
```

Первые четыре строки дают средние по 50 сценариям при 10 б.п. для таблицы 2.
Следующие пять содержат ΔV в процентных пунктах, относительное изменение U
в процентах и RMSE сети в процентах номинала для таблицы 3. Далее идут
показатели риска и исполнения. В строке `partial hedge orders` должно быть
190 321. Округляйте только при переносе чисел в текст.

## Проверка входных данных после итогового анализа

Возьмите принятый `analysis.json` из [итогового анализа](../metrics-and-statistics.md#run-the-final-analysis)
и строки метрик тех же 1 000 запусков. Проверьте `analysis_mode = final`,
совпадение `protocol_sha256` и `seed_manifest_sha256` с утверждёнными
значениями, версию кода, конфигурацию рынка и модель. Второй участник
должен воспроизвести контрольный запуск и анализ. При неполной матрице
приостановите подготовку итоговых выводов. Убыточные сценарии сохраняйте.

## Изменения в тексте

1. **Раздел 6.** После валидации добавьте отдельный подраздел об итоговой
   выборке. Из `hypotheses` перенесите для H1–H3 число сценариев,
   оценку эффекта, t-статистику, степени свободы, исходное и скорректированное
   по Холму p-значения, оба 95%-х интервала (`t_ci` и `bootstrap_ci`).
   Для каждого теста укажите решение по `estimable` и `rejected` до округления.
   Неопределённые значения обозначайте «н/д» с причиной. Сохраните все три
   гипотезы вне зависимости от результата.
2. **Единицы.** Для H1 умножьте оценку и границы интервалов на 100, чтобы
   перейти к процентным пунктам годовой волатильности. Для H3 выполните тот
   же пересчёт на каждые дополнительные 10 б.п. комиссии. Для H2 оставьте
   акции в день. Относительное изменение в процентах показывайте отдельно.
3. **Раздел 7.** По `descriptive_contrasts` постройте таблицы и рисунки для
   DL относительно BS, Leland и зоны бездействия на всех пяти ставках.
   В 75 сочетаниях сравниваются волатильность, оборот, комиссии, P&L и RMSE.
   При пропусках сохраните число полных пар и «н/д» для оценки и интервала.
   Из исходных строк дополните сравнение хвостовым риском, просадкой,
   долей дней без сделок, неисполненным объёмом, лимитами и отрицательным
   капиталом с указанием полноты наблюдений.
4. **Устойчивость выводов.** По `diagnostics` и `ci_disagreement` опишите
   асимметрию, влияние отдельных сценариев, смену знака при последовательном
   исключении по одному сценарию и расхождения интервалов по включению нуля.
   Сопоставьте ΔV при каждой ставке с общим наклоном. Отделите эти
   описательные сравнения от трёх зарегистрированных тестов.
5. **Аннотация и раздел 8.** Обновите статус отчёта и выводы по итоговой
   выборке. Обсудите размер эффектов, риск хеджера и активность рынка вместе.
   Проверьте, что у каждого рисунка есть ссылка из текста, подпись, выборка,
   единицы и направление разности. Перенесите те же результаты на слайды.

Перед сдачей сверьте PDF, ссылки на источники и экспорт `results.csv`
по [инструкции для комплекта сдачи](../research-release.md). Округляйте
значения только при отображении. В открытые материалы включайте публичные
идентификаторы данных и контрольные суммы. Закрытые архивы, подписи
и персональные сведения храните отдельно.
