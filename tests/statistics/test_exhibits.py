"""Exercise the actual statistical output without reading any study runs."""

import json
from hashlib import sha256
from itertools import product
from xml.etree import ElementTree as ET

import pytest

from finmath.metrics import RunMetricsRow
from finmath.statistics import analyze_protocol_matrix, final_protocol
from finmath.statistics.exhibits import main, render_exhibits


def _rows(n):
    rows = []
    for policy, cost, seed in product(
        ("bs", "dl", "leland", "band"), (0, 5, 10, 20, 40), range(1000, 1000 + n)
    ):
        dl = policy == "dl"
        # DL saves on commissions at the cost of higher RMSE. One pair is incomplete.
        missing = (policy, cost, seed) == ("band", 40, 1000)
        error = None if missing else 0.02 if dl else 0.01
        slope = (1 + 0.1 * (seed % 2)) / 1000
        rows.append(
            RunMetricsRow(
                policy=policy,
                cost_bps=cost,
                seed=seed,
                burn_in_days=500,
                observed_days=2000,
                days_per_year=252,
                hedger_count=40,
                annualized_realized_volatility=0.27 + cost * slope if dl else 0.3,
                executed_shares_per_day=9 if dl else 10,
                hedger_executed_shares_per_day=4,
                dollar_volume_per_day=1000,
                total_commission_paid=cost if dl else 2 * cost,
                net_pnl_observed=0,
                net_pnl_per_hedger=0,
                lifetime_net_pnl=0,
                complete_contracts_count=0 if missing else 1,
                incomplete_contracts_excluded=0,
                hedging_error_mean=error,
                hedging_error_rmse=error,
                hedging_error_tail_loss=error,
                max_drawdown=0.1,
                no_trade_day_share=0,
                unfilled_hedge_demand_share=0,
                limit_hit_count=0,
                negative_equity_days=0,
                min_hedger_equity=10,
                mean_open_calls_shares=1,
                zero_booked_fee_share=None,
                equity_observed_days=2000,
            )
        )
    return rows


@pytest.fixture
def analysis():
    return analyze_protocol_matrix(
        _rows(4), mode="fixture", bootstrap_resamples=25, ci_level=0.9
    ).to_dict()


def _bytes(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def test_exhibits_cover_all_pairs_and_diagnostics_without_fixture_claims(analysis):
    raw = _bytes(analysis)
    files = render_exhibits(raw, "fixture")
    assert set(files) == {"index.md", "sensitivity.svg", "turnover-risk.svg", "diagnostics.svg"}
    for content in files.values():
        assert b"FIXTURE" in content
        assert sha256(raw).hexdigest().encode() in content
    report = files["index.md"].decode()
    assert report.count("Демонстрация, без решения") == 3
    assert "Отклоняем" not in report
    assert "Знак меняется" in report
    assert "Комиссии ниже, RMSE выше" in report
    assert "NA (3/4)" in report and "риск по RMSE неизвестен" in report
    assert "0 (точка)" in report
    for policy in ("Black–Scholes", "Leland", "Пороговая"):
        for cost in (0, 5, 10, 20, 40):
            assert f"| {policy} | {cost} |" in report
    sensitivity = ET.fromstring(files["sensitivity.svg"])
    circles = sensitivity.findall("{*}circle")
    assert len(circles) == 15
    # The last point in the BS group is positive. Earlier points are negative.
    assert float(circles[0].get("cx")) < 697 < float(circles[4].get("cx"))
    risk = ET.fromstring(files["turnover-risk.svg"])
    assert len(risk.findall("{*}circle")) == 59
    assert "NA (3/4)" in "".join(risk.itertext())
    diag = ET.fromstring(files["diagnostics.svg"])
    assert "нулевая дисперсия" in "".join(diag.itertext())


def test_optional_failure_table_preserves_sign_intervals_and_missing_pairs(analysis):
    analysis.pop("failure_contrasts", None)
    old = render_exhibits(_bytes(analysis), "fixture")["index.md"].decode()
    assert "нет поля `failure_contrasts`" in old
    # Reuse serialized contrasts so this test works with both analyzer versions.
    metrics = (
        "max_drawdown",
        "no_trade_day_share",
        "unfilled_hedge_demand_share",
        "limit_hit_count",
        "negative_equity_days",
        "min_hedger_equity",
        "mean_open_calls_shares",
        "hedging_error_tail_loss",
    )
    pairs = [
        row for row in analysis["descriptive_contrasts"] if row["metric"] == "hedging_error_rmse"
    ]
    entries = [dict(row, metric=metric) for row in reversed(pairs) for metric in metrics]
    drawdown = next(
        row
        for row in analysis["descriptive_contrasts"]
        if row["metric"] == "annualized_realized_volatility" and row["cost_bps"] == 10
    )
    entries[0] = dict(drawdown, metric="max_drawdown", comparator="band", cost_bps=40)
    analysis["failure_contrasts"] = entries
    report = render_exhibits(_bytes(analysis), "fixture")["index.md"].decode()
    before, table = report.split("### Неблагоприятные исходы")
    assert (
        before.split("## Гипотезы")[1]
        == old.split("## Гипотезы")[1].split("### Неблагоприятные исходы")[0]
    )
    rows = [
        line for line in table.split("## Диагностика")[0].splitlines() if line.startswith("| ")
    ][2:]
    assert len(rows) == 15 and all(row.count("|") == 11 for row in rows)
    assert rows[0].startswith("| Black–Scholes | 0 | 0.01 (точка)")
    assert rows[-1].startswith("| Пороговая | 40 | -0.0195 [")
    assert rows[-1].count("NA (3/4)") == 7
    entries.pop()
    with pytest.raises(ValueError, match="120"):
        render_exhibits(_bytes(analysis), "fixture")


def test_synthetic_postfreeze_keeps_all_three_decisions(synthetic_final_inputs):
    analysis = analyze_protocol_matrix(_rows(50), **synthetic_final_inputs).to_dict()
    report = render_exhibits(_bytes(analysis), "final")["index.md"].decode()
    assert "| H1 | 50 | -0.0195 |" in report
    decisions = [line for line in report.splitlines() if " | 50 | " in line]
    assert len(decisions) == 3
    assert "Отклоняем H₀" in decisions[0]
    assert "Тест неоценим" in decisions[1]
    assert "Нет оснований отклонить H₀" in decisions[2]
    analysis["seed_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="seed_manifest_sha256"):
        render_exhibits(_bytes(analysis), "final")


def test_unreleased_protocol_blocks_even_a_relabelled_result(
    analysis, synthetic_final_inputs, monkeypatch
):
    synthetic = final_protocol.REGISTERED_PROTOCOL
    registration = json.loads(synthetic.read_bytes())
    registration["final_test_seed_manifest"]["used_for_runs"] = False
    synthetic.write_bytes(_bytes(registration))
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", sha256(synthetic.read_bytes()).hexdigest()
    )
    analysis["analysis_mode"] = "final"
    with pytest.raises(ValueError, match="#17"):
        render_exhibits(_bytes(analysis), "final")


def test_no_mode_promotion_or_silent_complete_case_reporting(analysis):
    with pytest.raises(ValueError, match="analysis_mode"):
        render_exhibits(_bytes(analysis), "final")
    rows = analysis["descriptive_contrasts"]
    missing = next(row for row in rows if row["n_missing_pairs"])
    missing["estimate"] = 0
    with pytest.raises(ValueError, match="estimate"):
        render_exhibits(_bytes(analysis), "fixture")
    missing["estimate"] = None
    rows.pop()
    with pytest.raises(ValueError, match="75"):
        render_exhibits(_bytes(analysis), "fixture")
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        render_exhibits(_bytes(analysis), "fixture")


def test_rejects_changed_holm_decision(analysis):
    h = analysis["hypotheses"][0]
    h["rejected"] = not h["rejected"]
    with pytest.raises(ValueError, match="rejected"):
        render_exhibits(_bytes(analysis), "fixture")


def test_cli_checks_every_byte_without_replacing_files(analysis, tmp_path):
    source, output = tmp_path / "analysis.json", tmp_path / "exhibits"
    source.write_bytes(_bytes(analysis))
    args = ["--mode", "fixture", "--analysis", str(source), "--output", str(output)]
    main(args)
    main([*args, "--check"])
    for path in output.iterdir():
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(SystemExit, match="1"):
            main([*args, "--check"])
        assert path.read_bytes() == original + b" "
        path.write_bytes(original)
    with pytest.raises(SystemExit, match="1"):
        main(args)
    main([*args, "--check"])
