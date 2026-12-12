# Воспроизведение таблиц и подготовка итогового отчёта

[Текст исследования](study.md) пока описывает валидацию. Итоговые данные
появятся после [фиксации стратегий](https://github.com/incRED1bl/Deep-Hedging/issues/17),
[прогона закрытой выборки](https://github.com/incRED1bl/Deep-Hedging/issues/18)
и [проверки анализа](https://github.com/incRED1bl/Deep-Hedging/issues/19).
Сохраните в тексте сведения об отборе и валидации с явной пометкой выборки.

## Как повторить расчёт по валидации

Для проверки таблиц 2 и 3 нужен `matrix/runs.json` из полного
[прогона валидации](../market-handoff.md#run-the-validation-matrix).
Задайте `VALIDATION_WORK` как каталог этого прогона. Команда проверяет
состав 1 000 ячеек и рассчитывает средние показателей по 50 сценариям.
Первые четыре строки содержат уровни метрик при 10 б.п. Следующие пять
показывают изменение волатильности в процентных пунктах, относительное
изменение оборота в процентах и RMSE сети в процентах номинала.
Затем идут проверки показателей риска, исполнения и полноты наблюдений.
Округляйте только при переносе чисел в текст.

SHA-256 файла `runs.json`, по которому рассчитаны таблицы,
равен `61e1472331095714b1cd1e5d0f2641231a0a4d10735500138e349c4e54895962`.

```bash
python - "$VALIDATION_WORK/matrix/runs.json" <<'PY'
import json
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

rows = json.loads(Path(sys.argv[1]).read_bytes())["runs"]
seeds = range(30000, 30050)
policies = ("bs", "leland", "band", "dl")
fees = (0, 5, 10, 20, 40)
index = {}
for row in rows:
    m = row["metrics"]
    key = int(m["seed"]), m["policy"], m["cost_bps"]
    assert row["scenario_id"] == "validation-{}-{}-{}bps".format(*key)
    assert row["status"] == "completed" and not m.get("fixture_only", False)
    assert key not in index
    index[key] = m
assert set(index) == set(product(seeds, policies, fees))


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
print("contracts", sum(m["complete_contracts_count"] for m in index.values()))
print("losses", sum(m["net_pnl_observed"] < 0 for m in index.values()))
print("limits", sum(m["limit_hit_count"] for m in index.values()))
print("negative equity days", sum(m["negative_equity_days"] for m in index.values()))
print("no-trade days", sum(m["no_trade_day_share"] * m["observed_days"] for m in index.values()))
PY
```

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
