"""Render or verify the paired study exhibits from finmath.statistics analysis.json."""

import argparse
from hashlib import sha256
from itertools import product
from math import isclose
from pathlib import Path

from finmath.data_release import parse_finite_json, parse_seeds
from finmath.research_protocol import read_protocol
from finmath.statistics import (
    DEFAULT_C0_BPS,
    DEFAULT_COMPARATORS,
    DEFAULT_COST_BPS_GRID,
    final_protocol,
    holm_adjust,
)
from finmath.statistics._exhibit_plots import (
    FEES,
    METRICS,
    PNL,
    POLICIES,
    RMSE,
    U,
    V,
    diagnostics,
    effects,
)

_FAILURE_METRICS = {
    "max_drawdown": "Макс. просадка, доля",
    "no_trade_day_share": "Дни без сделок, доля",
    "unfilled_hedge_demand_share": "Неисполненный объём, доля",
    "limit_hit_count": "Срабатывания лимитов",
    "negative_equity_days": "Дни с отрицательным капиталом",
    "min_hedger_equity": "Мин. капитал, USD",
    "mean_open_calls_shares": "Открытые call, акций",
    "hedging_error_tail_loss": "Хвостовая потеря, доля",
}


def _require(row, **expected):
    for key, value in expected.items():
        if type(row[key]) is not type(value) or row[key] != value:
            raise ValueError(f"expected {key}={value!r}")


def _check_ci(ci, level, *, bootstrap=False, family=False):
    _require(
        ci,
        level=level,
        method="seed-block-percentile-bootstrap" if bootstrap else "student-t",
        coverage_type="familywise-bonferroni" if family else "marginal",
    )
    low, high = ci["lower"], ci["upper"]
    if ci["degenerate"] is True and not bootstrap:
        _require(ci, lower=None, upper=None)
    elif (
        type(ci["degenerate"]) is not bool
        or type(low) not in (int, float)
        or type(high) not in (int, float)
        or low > high
        or (ci["degenerate"] and low != high)
    ):
        raise ValueError("invalid interval")


def _contrast_index(contrasts, metrics, n, level):
    rows = {}
    for row in contrasts:
        cost = row["cost_bps"]
        key = row["comparator"], cost, row["metric"]
        missing = row["n_missing_pairs"]
        if (
            key in rows
            or type(cost) is not int
            or type(missing) is not int
            or not 0 <= missing <= n
        ):
            raise ValueError(f"invalid or duplicate contrast {key}")
        _require(row, treatment="dl", n_seeds=n, n_complete_pairs=n - missing)
        if missing:
            if row["metric"] != RMSE and row["metric"] not in _FAILURE_METRICS:
                raise ValueError(f"unexpected missing pairs for {key}")
            _require(row, estimate=None, bootstrap_ci=None, relative_change=None)
        else:
            if type(row["estimate"]) not in (float, int):
                raise ValueError(f"missing estimate for {key}")
            _check_ci(row["bootstrap_ci"], level, bootstrap=True)
        rows[key] = row
    expected = set(product(DEFAULT_COMPARATORS, DEFAULT_COST_BPS_GRID, metrics))
    if rows.keys() != expected:
        raise ValueError(f"expected all {len(expected)} contrasts for {tuple(metrics)}")
    return rows


def _index(data: dict, mode: str) -> dict:
    """Check that the planned labels describe this analysis before rendering any files."""
    if mode not in ("fixture", "final"):
        raise ValueError("mode must be fixture or final")
    _require(
        data,
        analysis_mode=mode,
        multiple_testing="holm-3-hypotheses",
        bootstrap_unit="whole-market-seed-block",
    )
    raw = final_protocol.REGISTERED_PROTOCOL.read_bytes()
    protocol = read_protocol(raw)
    if mode == "final":
        # Read only the public protocol. Authentication of private inputs belongs to #13.
        manifest = protocol["final_test_seed_manifest"]
        if (
            sha256(raw).hexdigest() != final_protocol.APPROVED_PROTOCOL_SHA256
            or protocol["status"] != "approved"
            or protocol["team_review_completed"] is not True
            or manifest["used_for_runs"] is not True
        ):
            raise ValueError("final exhibits require the approved #17 freeze release")
        _require(
            data,
            protocol_sha256=final_protocol.APPROVED_PROTOCOL_SHA256,
            seed_manifest_sha256=manifest["sha256"],
            n_seeds=protocol["market_replications"],
            alpha=protocol["alpha"],
            ci_level=protocol["ci_level"],
            bootstrap_resamples=protocol["bootstrap"]["resamples"],
            bootstrap_seed=protocol["bootstrap"]["seed"],
        )
    n = len(parse_seeds(data["seeds"], source="analysis seeds"))
    _require(data, n_seeds=n)
    alpha, level = data["alpha"], data["ci_level"]
    if n < 2 or not (0 < alpha < 1 and 0 < level < 1):
        raise ValueError("invalid sample size, alpha or interval level")

    rows = _contrast_index(data["descriptive_contrasts"], METRICS, n, level)
    if "failure_contrasts" in data:
        rows.update(_contrast_index(data["failure_contrasts"], _FAILURE_METRICS, n, level))

    hypotheses = data["hypotheses"]
    holm = holm_adjust([h["p_raw"] for h in hypotheses])
    for h, spec, adjusted in zip(hypotheses, protocol["hypotheses"], holm, strict=True):
        name = spec["id"]
        _require(
            h,
            hypothesis_id=name,
            n_seeds=n,
            df=n - 1,
            endpoint=spec["endpoint"],
            alternative=spec["alternative"],
            contrast=spec["contrast"],
            alpha=alpha,
            p_adjusted=adjusted,
            rejected=h["estimable"] and adjusted < alpha,
        )
        if type(h["estimable"]) is not bool or h["estimable"] != (h["statistic"] is not None):
            raise ValueError(f"inconsistent t statistic for {name}")
        if name in ("H1", "H2"):
            primary = rows["bs", DEFAULT_C0_BPS, h["endpoint"]]
            if not isclose(h["estimate"], primary["estimate"], abs_tol=1e-14):
                raise ValueError(f"{name} estimate differs from 10 bps DL minus BS")
        if not h["estimable"] and h["p_raw"] != 1:
            raise ValueError(f"{name} non-estimable t-test requires p=1")
        _check_ci(h["t_ci"], level)
        _check_ci(h["bonferroni_t_ci"], 1 - alpha / 3, family=True)
        _check_ci(h["bootstrap_ci"], level, bootstrap=True)
        diag = data["diagnostics"][name]
        _require(diag, n_seeds=n, mean=h["estimate"])
        labels = (
            diag["min_seed"],
            diag["max_seed"],
            diag["most_influential_seed"],
            *diag["outlier_seeds"],
        )
        if not set(labels).issubset(data["seeds"]):
            raise ValueError(f"unknown seed in {name} diagnostics")
        counts = diag["histogram_counts"]
        if (
            len(diag["qq_points"]) != n
            or len(diag["histogram_edges"]) != len(counts) + 1
            or sum(counts) != n
            or min(counts) < 0
        ):
            raise ValueError(f"incomplete diagnostics for {name}")
    return rows


def _fmt(value):
    return "NA" if value is None else f"{value:.6g}"


def _interval(ci):
    if ci["lower"] is None:
        return "NA"
    if ci["degenerate"]:
        return f"{_fmt(ci['lower'])} (точка)"
    return f"[{_fmt(ci['lower'])}, {_fmt(ci['upper'])}]"


def _cell(row):
    if row["estimate"] is None:
        return f"NA ({row['n_complete_pairs']}/{row['n_seeds']})"
    if row["bootstrap_ci"]["degenerate"]:
        return _interval(row["bootstrap_ci"])
    return f"{_fmt(row['estimate'])} {_interval(row['bootstrap_ci'])}"


def _decision(h, fixture):
    if fixture:
        return "Демонстрация, без решения"
    if not h["estimable"]:
        return "Тест неоценим"
    return "Отклоняем H₀" if h["rejected"] else "Нет оснований отклонить H₀"


def _sensitivity(rows):
    primary = [rows["bs", c, V] for c in DEFAULT_COST_BPS_GRID]
    values = [row["estimate"] for row in primary]
    negative = all(v < 0 for v in values[1:])
    flips = min(values) < 0 < max(values)
    notes = [
        "При всех положительных ставках оценка ΔV отрицательна."
        if negative
        else "Среди положительных ставок есть хотя бы одна с оценкой ΔV ≥ 0.",
        "Знак меняется." if flips else "На сетке нет смены знака с плюса на минус или обратно.",
    ]
    degenerate, crosses = [], []
    for row in primary:
        ci = row["bootstrap_ci"]
        if ci["degenerate"]:
            degenerate.append(str(row["cost_bps"]))
        elif ci["lower"] <= 0 <= ci["upper"]:
            crosses.append(str(row["cost_bps"]))
    if crosses:
        notes.append(f"Интервал включает ноль при {', '.join(crosses)} б.п.")
    if degenerate:
        notes.append(f"Бутстрэп вырожден при {', '.join(degenerate)} б.п.")
    return " ".join(notes)


def _tradeoff(rows, policy, cost):
    fees, risk = (rows[policy, cost, metric]["estimate"] for metric in (FEES, RMSE))
    fee_label = "Комиссии ниже" if fees < 0 else "Комиссии выше" if fees > 0 else "Комиссии равны"
    if risk is None:
        return f"{fee_label}, риск по RMSE неизвестен"
    error = "выше" if risk > 0 else "ниже" if risk < 0 else "та же"
    return f"{fee_label}, RMSE {error}"


def _report(data, rows, digest):
    fixture = data["analysis_mode"] == "fixture"
    lines = [
        "# Сравнение нейросетевого и классического хеджирования",
        "",
        "**FIXTURE · Демонстрация. Выводы по H1–H3 не делаем.**"
        if fixture
        else "**FINAL · Результаты итогового анализа.**",
        "",
        f"SHA256 файла `analysis.json` — `{digest}`.",
        "",
        "## Гипотезы H1–H3",
        "",
        "При комиссии 10 б.п. сравниваем DL с Black–Scholes по годовой волатильности "
        "в долях (H1) и рыночному обороту в акциях за день (H2). Эффект равен DL минус BS. "
        "H3 проверяет средний наклон разности волатильности по пяти ставкам, на каждые "
        "10 б.п. Наклон внутри каждого seed оценивается отдельно. Отрицательный наклон "
        "не гарантирует монотонность или снижение волатильности при 10 б.п.",
        "",
        "Все альтернативы односторонние, эффект < 0. Применяем поправку Холма при "
        f"α = {data['alpha']}. N — число рыночных seeds. Отсутствие оснований отклонить "
        "H₀ не доказывает равенство стратегий.",
        "",
        "| Гипотеза | N | Эффект | t | df | p | p Холма | Решение |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for h in data["hypotheses"]:
        lines.append(
            f"| {h['hypothesis_id']} | {h['n_seeds']} | {_fmt(h['estimate'])} | "
            f"{_fmt(h['statistic'])} | {h['df']} | {_fmt(h['p_raw'])} | "
            f"{_fmt(h['p_adjusted'])} | {_decision(h, fixture)} |"
        )
    lines += [
        "",
        "Двусторонние t-интервалы и процентильный бутстрэп имеют маргинальный "
        f"уровень {100 * data['ci_level']:.6g}%. Для бутстрэпа использованы целые блоки seeds, "
        f"повторов {data['bootstrap_resamples']}, seed {data['bootstrap_seed']}. "
        "Интервалы Бонферрони учитывают три сравнения. Интервалы не заменяют решение "
        "по Холму. При нулевой дисперсии t-интервал не определён, точечный бутстрэп "
        "не даёт гарантии покрытия.",
        "",
        "| Гипотеза | t-ДИ | Бутстрэп | Бонферрони | Изменение к BS, доля | d_z |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for h in data["hypotheses"]:
        lines.append(
            f"| {h['hypothesis_id']} | {_interval(h['t_ci'])} | "
            f"{_interval(h['bootstrap_ci'])} | {_interval(h['bonferroni_t_ci'])} | "
            f"{_fmt(h['relative_change'])} | {_fmt(h['standardized_dz'])} |"
        )

    lines += [
        "",
        "## Описательные сравнения",
        "",
        "В таблицах указаны парные разности DL минус стратегия сравнения и "
        "маргинальные интервалы бутстрэпа. Комиссия в базисных пунктах односторонняя. "
        "Отдельные точки сетки не добавляют гипотез к семейству H1–H3.",
        "",
        "### Чувствительность волатильности к комиссии",
        "",
        "**DL минус BS.** " + _sensitivity(rows),
        "",
        "![Разности годовой волатильности](sensitivity.svg)",
        "",
        "| Ставка, б.п. | Black–Scholes | Leland | Пороговая |",
        "| ---: | --- | --- | --- |",
    ]
    for cost in DEFAULT_COST_BPS_GRID:
        cells = " | ".join(_cell(rows[p, cost, V]) for p in DEFAULT_COMPARATORS)
        lines.append(f"| {cost} | {cells} |")

    lines += [
        "",
        "### Оборот, комиссии и ошибка хеджирования",
        "",
        "Рыночный оборот охватывает всех участников. Снижение оборота само по себе "
        "не доказывает экономию хеджеров. Сравниваем уплаченные ими комиссии с RMSE "
        "нормированной ошибки по полным контрактам. Комиссии уже входят в чистый P&L. "
        "В последнем столбце сопоставлены только точечные оценки. "
        "NA означает неполные данные, в скобках указано число доступных пар из N. "
        "Без полной RMSE нельзя судить о цене экономии в единицах риска.",
        "",
        "![Оборот и риск](turnover-risk.svg)",
        "",
        "| Сравнение | б.п. | Оборот, акций/день | Комиссии, USD | RMSE, доля | "
        "Чистый P&L, USD | Комиссии и риск |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for policy, cost in product(DEFAULT_COMPARATORS, DEFAULT_COST_BPS_GRID):
        cells = " | ".join(_cell(rows[policy, cost, metric]) for metric in (U, FEES, RMSE, PNL))
        lines.append(f"| {POLICIES[policy]} | {cost} | {cells} | {_tradeoff(rows, policy, cost)} |")

    lines += ["", "### Неблагоприятные исходы", ""]
    if "failure_contrasts" in data:
        lines += [
            "Средние парные разности DL минус стратегия сравнения и маргинальные интервалы "
            "бутстрэпа. Отдельных проверок гипотез нет. Положительная разность означает "
            "большее значение у DL, в том числе более высокий минимум капитала. "
            "Сравниваем долю неисполненного объёма заявок хеджеров после лимитов и средний "
            "дневной объём открытых коротких call. Хвостовая потеря — средняя нормированная "
            "потеря по худшим 5% полных контрактов запуска с округлением числа контрактов вверх. "
            "При пропуске пары вместо оценки и интервала указано NA с числом полных пар из N.",
            "",
            "| Сравнение | б.п. | " + " | ".join(_FAILURE_METRICS.values()) + " |",
            "| --- | ---: |" + " --- |" * len(_FAILURE_METRICS),
        ]
        for policy, cost in product(DEFAULT_COMPARATORS, DEFAULT_COST_BPS_GRID):
            cells = " | ".join(_cell(rows[policy, cost, metric]) for metric in _FAILURE_METRICS)
            lines.append(f"| {POLICIES[policy]} | {cost} | {cells} |")
    else:
        lines.append(
            "В этой версии анализа нет поля `failure_contrasts`. Для дополнительной таблицы "
            "пересчитайте `analysis.json` по исходным метрикам версией "
            "`finmath.statistics` с поддержкой §6.7 протокола."
        )

    lines += [
        "",
        "## Диагностика и ограничения",
        "",
        "![Гистограммы и нормальные Q–Q](diagnostics.svg)",
        "",
        "Проверяем распределения парных разностей и наклонов по рыночным seeds. "
        "Диапазон LOO показывает, как меняется среднее, когда по очереди исключаем "
        "по одному seed. В скобках у экстремумов указан seed.",
        "",
        "| Гипотеза | Асимметрия | Эксцесс | Минимум | Максимум | "
        "Диапазон LOO | Самый влиятельный seed | Выбросы по IQR |",
        "| --- | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for name in ("H1", "H2", "H3"):
        d = data["diagnostics"][name]
        lines.append(
            f"| {name} | {_fmt(d['skewness'])} | {_fmt(d['excess_kurtosis'])} | "
            f"{_fmt(d['min_value'])} ({d['min_seed']}) | "
            f"{_fmt(d['max_value'])} ({d['max_seed']}) | "
            f"[{_fmt(d['leave_one_out_min'])}, {_fmt(d['leave_one_out_max'])}] | "
            f"{d['most_influential_seed']} | {', '.join(d['outlier_seeds']) or 'нет'} |"
        )
    for h in data["hypotheses"]:
        name = h["hypothesis_id"]
        if data["diagnostics"][name]["sign_flips_on_leave_one_out"]:
            lines += ["", f"**{name}.** При исключении одного seed знак оценки неустойчив."]
        if data["ci_disagreement"][name]:
            lines += ["", f"**{name}.** t-интервал и бутстрэп расходятся по включению нуля."]
        if not h["estimable"]:
            lines += [
                "",
                f"**{name}.** Эффект постоянен и отличен от нуля. "
                "Для поправки Холма принято p = 1.",
            ]
    lines += [
        "",
        "При тяжёлых хвостах и влиянии отдельных seeds вывод может быть неустойчив "
        "даже при отклонении H₀. Малое N ограничивает оценку формы распределения. "
        "До экономической интерпретации нужны отдельные проверки простоев, просадок, "
        "отрицательного капитала, лимитов, неисполненных заявок и открытых контрактов. "
        "Снижение волатильности само по себе "
        "не доказывает повышение устойчивости рынка.",
        "",
    ]
    return "\n".join(lines)


def render_exhibits(raw: bytes, mode: str) -> dict[str, bytes]:
    data = parse_finite_json(raw, source="analysis.json")
    rows = _index(data, mode)
    digest = sha256(raw).hexdigest()
    files = {
        "sensitivity.svg": effects(data, digest, rows, (V,), "Волатильность и ставка комиссии"),
        "turnover-risk.svg": effects(
            data, digest, rows, (U, FEES, RMSE, PNL), "Оборот рынка и риск хеджеров"
        ),
        "diagnostics.svg": diagnostics(data, digest),
        "index.md": _report(data, rows, digest),
    }
    return {name: content.encode("utf-8") for name, content in files.items()}


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--mode", choices=("fixture", "final"), required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory, or existing with --check"
    )
    parser.add_argument("--check", action="store_true", help="compare bytes without writing")
    args = parser.parse_args(argv)
    try:
        files = render_exhibits(args.analysis.read_bytes(), args.mode)
        if not args.check:
            args.output.mkdir(parents=True)
        for name, content in files.items():
            path = args.output / name
            if args.check:
                if path.read_bytes() != content:
                    raise ValueError(f"{path} differs from regenerated output")
            else:
                with path.open("xb") as stream:
                    stream.write(content)
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as error:
        parser.exit(1, f"exhibits failed: {error}\n")


if __name__ == "__main__":
    main()
