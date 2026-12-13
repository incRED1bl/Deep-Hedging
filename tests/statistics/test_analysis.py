"""Substantive statistical tests for issue #13 (protocol #1 confirmatory & descriptive analysis)."""

from __future__ import annotations

import json
import random
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

import pytest

from finmath.metrics import RunMetricsRow
from finmath.statistics import (
    analyze_protocol_matrix,
    distribution_diagnostics,
    final_protocol,
    holm_adjust,
    paired_t_test,
    seed_block_bootstrap,
    seed_ols_slopes,
    seed_slope_test,
    student_t_ppf,
)


def _make_row(
    *,
    policy: str,
    cost_bps: int,
    seed: int,
    vol: float,
    turnover: float,
    commission: float = 10.0,
    net_pnl: float = 0.0,
    rmse: float | None = 0.02,
) -> RunMetricsRow:
    return RunMetricsRow(
        policy=policy,
        cost_bps=cost_bps,
        seed=seed,
        burn_in_days=500,
        observed_days=2000,
        days_per_year=252,
        hedger_count=40,
        annualized_realized_volatility=vol,
        executed_shares_per_day=turnover,
        hedger_executed_shares_per_day=turnover * 0.4,
        dollar_volume_per_day=turnover * 100.0,
        total_commission_paid=commission if cost_bps else 0.0,
        net_pnl_observed=net_pnl,
        net_pnl_per_hedger=net_pnl / 40.0,
        lifetime_net_pnl=net_pnl,
        complete_contracts_count=100 if rmse is not None else 0,
        incomplete_contracts_excluded=4,
        hedging_error_mean=0.001 if rmse is not None else None,
        hedging_error_rmse=rmse,
        hedging_error_tail_loss=0.05 if rmse is not None else None,
        max_drawdown=0.08,
        no_trade_day_share=0.01,
        unfilled_hedge_demand_share=0.02,
        limit_hit_count=0,
        negative_equity_days=None,
        min_hedger_equity=None,
        mean_open_calls_shares=400.0,
        zero_booked_fee_share=0.0 if cost_bps > 0 else None,
    )


def test_holm_adjust_preserves_order_and_enforces_stepdown_monotonicity() -> None:
    # Sorted: 0.01 (*3=0.03), 0.02 (*2=0.04), 0.04 (*1=0.04) -> [0.04, 0.03, 0.04]
    assert holm_adjust([0.04, 0.01, 0.02]) == pytest.approx((0.04, 0.03, 0.04))
    # Monotonicity clamp: 0.02*3=0.06 > 0.025*2=0.05 -> second gets 0.06
    assert holm_adjust([0.02, 0.025, 0.5]) == pytest.approx((0.06, 0.06, 0.5))
    # Upper bound at 1.0
    assert holm_adjust([0.4, 0.6, 0.8]) == pytest.approx((1.0, 1.0, 1.0))


def test_paired_t_test_matches_hand_calculation_and_coverage_types() -> None:
    bs = [0.20, 0.22, 0.19, 0.21, 0.23]
    dl = [0.18, 0.19, 0.18, 0.17, 0.20]
    diffs = [d - b for d, b in zip(dl, bs, strict=True)]  # [-0.02, -0.03, -0.01, -0.04, -0.03]
    mean_d = sum(diffs) / 5
    sd_d = sqrt(sum((x - mean_d) ** 2 for x in diffs) / 4)
    se_d = sd_d / sqrt(5)

    res = paired_t_test(dl, bs, hypothesis_id="H1", endpoint="V", alternative="less", family_size=3)
    assert res.n_seeds == 5
    assert res.df == 4
    assert res.estimate == pytest.approx(mean_d)
    assert res.sd == pytest.approx(sd_d)
    assert res.se == pytest.approx(se_d)
    assert res.statistic == pytest.approx(mean_d / se_d)
    assert res.estimable is True
    assert res.p_raw < 0.005
    assert res.relative_change == pytest.approx(mean_d / (sum(bs) / 5))
    assert res.standardized_dz == pytest.approx(mean_d / sd_d)

    t95 = student_t_ppf(0.975, 4)
    assert res.t_ci.coverage_type == "marginal"
    assert res.t_ci.level == pytest.approx(0.95)
    assert res.t_ci.lower == pytest.approx(mean_d - t95 * se_d)
    assert res.t_ci.upper == pytest.approx(mean_d + t95 * se_d)

    t_bonf = student_t_ppf(1.0 - (0.05 / 3) / 2.0, 4)
    assert res.bonferroni_t_ci.coverage_type == "familywise-bonferroni"
    assert res.bonferroni_t_ci.level == pytest.approx(1.0 - 0.05 / 3)
    assert res.bonferroni_t_ci.lower == pytest.approx(mean_d - t_bonf * se_d)
    assert res.bonferroni_t_ci.upper == pytest.approx(mean_d + t_bonf * se_d)
    assert res.bonferroni_t_ci.lower < res.t_ci.lower


def test_paired_t_test_preserves_small_upper_tail() -> None:
    # Fifty differences have mean 20 and standard error 1.
    res = paired_t_test([13.0, 27.0] * 25, [0.0] * 50, alternative="greater")
    assert res.statistic == pytest.approx(20.0)
    # I_(49/449)(49/2, 1/2) / 2, evaluated with mpmath at 70 decimal places.
    assert res.p_raw == pytest.approx(1.6122074741867349e-25, rel=1e-12, abs=0)


def test_degenerate_zero_variance_and_zero_comparator_mean_follow_protocol() -> None:
    # All differences exactly zero -> statistic=0, p=1, t-CI undefined
    zero_res = paired_t_test([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert zero_res.statistic == 0.0
    assert zero_res.p_raw == 1.0
    assert zero_res.estimable is True
    assert zero_res.relative_change is None  # zero comparator mean -> NA, not inf
    assert zero_res.standardized_dz is None
    assert zero_res.t_ci.lower is None and zero_res.t_ci.degenerate is True

    # Constant nonzero effect across seeds -> non-estimable, p_raw=1 (never artificial p=0)
    const_res = paired_t_test([0.15, 0.15, 0.15, 0.15], [0.20, 0.20, 0.20, 0.20])
    assert const_res.estimate == pytest.approx(-0.05)
    assert const_res.statistic is None
    assert const_res.estimable is False
    assert const_res.p_raw == 1.0
    assert const_res.degenerate_reason == "zero_variance_nonzero_effect"
    assert const_res.t_ci.lower is None and const_res.t_ci.degenerate is True


def test_seed_slope_test_recovers_exact_within_seed_ols_slopes_and_seed_df() -> None:
    # Protocol grid x = [0, 0.5, 1, 2, 4] has mean(x)=1.5 and sum((x-1.5)^2)=10.
    x = [0.0, 0.5, 1.0, 2.0, 4.0]
    true_slopes = [-0.010, -0.014, -0.008, -0.012, -0.016, -0.010]
    intercepts = [0.005, -0.002, 0.001, 0.003, -0.004, 0.000]
    diffs_by_seed = [[a + b * xj for xj in x] for a, b in zip(intercepts, true_slopes, strict=True)]

    slopes = seed_ols_slopes(diffs_by_seed, x)
    assert slopes == pytest.approx(true_slopes, abs=1e-14)

    res = seed_slope_test(diffs_by_seed, x)
    expected_mean = sum(true_slopes) / len(true_slopes)
    expected_sd = sqrt(sum((b - expected_mean) ** 2 for b in true_slopes) / (len(true_slopes) - 1))
    assert res.n_seeds == 6
    assert res.df == 5  # seed-level df, never 6*5 - 2
    assert res.estimate == pytest.approx(expected_mean)
    assert res.se == pytest.approx(expected_sd / sqrt(6))
    assert res.p_raw < 0.001


def test_distribution_diagnostics_detects_outlier_and_leave_one_seed_out_sign_flip() -> None:
    # Nine mildly positive seeds plus one huge negative outlier that flips the overall mean < 0.
    seeds = list(range(1000, 1010))
    values = [0.01] * 9 + [-0.20]
    diag = distribution_diagnostics(values, seeds, name="H1: D_V(c0)", bins=5)

    assert diag.n_seeds == 10
    assert diag.mean < 0.0
    assert diag.min_seed == 1009
    assert diag.most_influential_seed == 1009
    assert 1009 in diag.outlier_seeds
    assert diag.sign_flips_on_leave_one_out is True
    assert diag.leave_one_out_max == pytest.approx(0.01)
    assert diag.skewness is not None and diag.skewness < 0.0
    assert diag.excess_kurtosis is not None
    assert len(diag.qq_points) == 10
    assert sum(diag.histogram_counts) == 10


def test_seed_block_bootstrap_resamples_whole_blocks_deterministically() -> None:
    rng = random.Random(42)
    x = [rng.gauss(-0.02, 0.01) for _ in range(30)]
    neg_x = [-v for v in x]
    const = [0.05] * 30

    b1 = seed_block_bootstrap(
        {"x": x, "neg_x": neg_x, "const": const}, resamples=2000, bootstrap_seed=71001
    )
    b2 = seed_block_bootstrap(
        {"x": x, "neg_x": neg_x, "const": const}, resamples=2000, bootstrap_seed=71001
    )
    assert b1 == b2
    # Whole-seed-block resampling guarantees exact mirror symmetry for neg_x = -x
    assert b1["neg_x"].lower == pytest.approx(-b1["x"].upper, abs=1e-14)
    assert b1["neg_x"].upper == pytest.approx(-b1["x"].lower, abs=1e-14)
    # Zero variance -> degenerate point bootstrap, no 95% coverage claim
    assert b1["const"].degenerate is True
    assert b1["const"].lower == pytest.approx(0.05)
    assert b1["const"].upper == pytest.approx(0.05)


def test_analyze_protocol_matrix_full_4x5x50_synthetic_and_rejects_incomplete(
    synthetic_final_inputs,
) -> None:
    rng = random.Random(12345)
    seeds = list(range(1000, 1050))
    costs = (0, 5, 10, 20, 40)
    rows: list[RunMetricsRow] = []

    for seed in seeds:
        base_vol = 0.20 + rng.gauss(0.0, 0.02)
        base_turn = 500.0 + rng.gauss(0.0, 40.0)
        seed_slope = -0.008 + rng.gauss(0.0, 0.003)
        for cost in costs:
            x = cost / 10.0
            bs_vol = max(0.05, base_vol + 0.002 * x + rng.gauss(0.0, 0.002))
            dl_vol = max(0.05, bs_vol - 0.015 + seed_slope * x + rng.gauss(0.0, 0.003))
            leland_vol = max(0.05, bs_vol - 0.005)
            band_vol = max(0.05, bs_vol - 0.008)

            bs_turn = max(10.0, base_turn - 5.0 * x + rng.gauss(0.0, 5.0))
            dl_turn = max(10.0, bs_turn - 80.0 + rng.gauss(0.0, 10.0))
            leland_turn = max(10.0, bs_turn - 20.0)
            band_turn = max(10.0, bs_turn - 50.0)

            rows.append(
                _make_row(policy="bs", cost_bps=cost, seed=seed, vol=bs_vol, turnover=bs_turn)
            )
            rows.append(
                _make_row(policy="dl", cost_bps=cost, seed=seed, vol=dl_vol, turnover=dl_turn)
            )
            rows.append(
                _make_row(
                    policy="leland", cost_bps=cost, seed=seed, vol=leland_vol, turnover=leland_turn
                )
            )
            rows.append(
                _make_row(policy="band", cost_bps=cost, seed=seed, vol=band_vol, turnover=band_turn)
            )

    assert len(rows) == 1000
    result = analyze_protocol_matrix(rows, **synthetic_final_inputs)

    assert result.n_seeds == 50
    assert (result.alpha, result.ci_level, result.bootstrap_resamples, result.bootstrap_seed) == (
        0.05,
        0.95,
        20_000,
        71_001,
    )
    report = result.to_dict()
    assert (
        report["protocol_sha256"]
        == sha256(final_protocol.REGISTERED_PROTOCOL.read_bytes()).hexdigest()
    )
    assert (
        report["seed_manifest_sha256"]
        == sha256(synthetic_final_inputs["seed_manifest"].read_bytes()).hexdigest()
    )
    assert result.multiple_testing == "holm-3-hypotheses"
    assert result.bootstrap_unit == "whole-market-seed-block"
    assert [h.hypothesis_id for h in result.hypotheses] == ["H1", "H2", "H3"]
    for h in result.hypotheses:
        assert h.df == 49
        assert h.estimate < 0.0
        assert h.p_adjusted is not None and h.p_adjusted < 0.05
        assert h.rejected is True
        assert h.bootstrap_ci is not None and h.bootstrap_ci.upper < 0.0

    # 3 comparators * 5 costs * 5 descriptive metrics = 75 rows
    assert len(result.descriptive_contrasts) == 75
    expected_metrics = (
        "max_drawdown",
        "no_trade_day_share",
        "unfilled_hedge_demand_share",
        "limit_hit_count",
        "negative_equity_days",
        "min_hedger_equity",
        "mean_open_calls_shares",
        "hedging_error_tail_loss",
    )
    assert len(report["failure_contrasts"]) == 120
    assert [
        (row["comparator"], row["cost_bps"], row["metric"]) for row in report["failure_contrasts"]
    ] == list(product(("bs", "leland", "band"), costs, expected_metrics))
    for row in report["failure_contrasts"]:
        assert row["treatment"] == "dl" and row["n_seeds"] == 50
        if row["metric"] in {"negative_equity_days", "min_hedger_equity"}:
            assert row["n_missing_pairs"] == 50
            assert row["bootstrap_ci"] is row["estimate"] is None
        else:
            assert row["n_complete_pairs"] == 50
            assert row["bootstrap_ci"]["level"] == 0.95
    assert set(result.diagnostics) == {"H1", "H2", "H3"}

    # Full JSON serialization without NaN/Inf
    encoded = json.dumps(result.to_dict(), allow_nan=False)
    assert '"multiple_testing": "holm-3-hypotheses"' in encoded

    # Removing one cell must fail loudly (no silent complete-case filtering)
    with pytest.raises(ValueError, match="incomplete matrix"):
        analyze_protocol_matrix(rows[:-1], **synthetic_final_inputs)

    # Duplicate run key must fail loudly
    with pytest.raises(ValueError, match="duplicate"):
        analyze_protocol_matrix([*rows, rows[0]], **synthetic_final_inputs)


def test_failure_contrasts_share_seed_draws_without_changing_inference():
    from dataclasses import replace

    rows = [
        _make_row(
            policy=policy,
            cost_bps=cost,
            seed=seed,
            vol=0.2,
            turnover=100 + (seed - 1000 if policy == "dl" else 0),
        )
        for policy, cost, seed in product(
            ("bs", "leland", "band", "dl"), (0, 5, 10, 20, 40), range(1000, 1010)
        )
    ]
    settings = dict(mode="fixture", bootstrap_resamples=201, bootstrap_seed=47)
    baseline = analyze_protocol_matrix(rows, **settings)
    updated = [
        replace(
            row,
            # At 10 bps DL minus BS equals the turnover difference in H2 seed by seed.
            limit_hit_count=row.seed - 1000 if row.policy == "dl" else 0,
            mean_open_calls_shares=400 - row.cost_bps if row.policy == "band" else 400,
            negative_equity_days=1 if row.policy == "leland" else 0,
            min_hedger_equity=-2 if row.policy == "leland" else 5,
            equity_observed_days=2000,
        )
        for row in reversed(rows)
    ]
    result = analyze_protocol_matrix(updated, **settings)
    assert replace(result, failure_contrasts=baseline.failure_contrasts) == baseline
    contrasts = {(r.metric, r.comparator, r.cost_bps): r for r in result.failure_contrasts}
    hits = contrasts["limit_hit_count", "bs", 10]
    assert hits.estimate == 4.5 and hits.relative_change is None
    assert hits.bootstrap_ci == result.hypotheses[1].bootstrap_ci
    assert not hits.bootstrap_ci.degenerate
    assert contrasts["negative_equity_days", "leland", 5].estimate == -1
    assert contrasts["min_hedger_equity", "leland", 5].estimate == 7
    exposure = contrasts["mean_open_calls_shares", "band", 40]
    assert exposure.estimate == 40
    assert exposure.relative_change == pytest.approx(40 / 360)
    assert exposure.bootstrap_ci.degenerate
    assert exposure.bootstrap_ci.lower == exposure.bootstrap_ci.upper == 40


def test_failure_diagnostics_markdown_distinguishes_missing_pairs_from_points(tmp_path):
    from finmath.statistics.cli import main

    metrics = tmp_path / "metrics.json"
    report = tmp_path / "analysis.json"
    markdown = tmp_path / "analysis.md"
    rows = [
        _make_row(
            policy=policy,
            cost_bps=cost,
            seed=seed,
            vol=0.2,
            turnover=100,
            rmse=None if (cost, seed) == (10, 1000) else 0.02,
        ).to_dict()
        for policy, cost, seed in product(("bs", "dl"), (0, 5, 10, 20, 40), (1000, 1001))
    ]
    metrics.write_text(json.dumps(rows), encoding="utf-8")
    assert (
        main(
            [
                "--mode",
                "fixture",
                "--input",
                str(metrics),
                "--output-json",
                str(report),
                "--output-markdown",
                str(markdown),
            ]
        )
        == 0
    )
    contrasts = json.loads(report.read_bytes())["failure_contrasts"]
    tail = next(
        r for r in contrasts if r["metric"] == "hedging_error_tail_loss" and r["cost_bps"] == 10
    )
    assert (tail["n_missing_pairs"], tail["n_complete_pairs"]) == (1, 1)
    assert tail["estimate"] is tail["relative_change"] is tail["bootstrap_ci"] is None
    table = markdown.read_text(encoding="utf-8").split("## Failure Diagnostics")[1]
    assert "worst 5%" in table and "marginal 95%" in table
    assert "| hedging_error_tail_loss | bs | 10 | 1/2 | NA | NA | NA |" in table
    assert "| limit_hit_count | bs | 10 | 2/2 | 0 | NA | 0 (degenerate) |" in table


def test_decimal_constant_differences_do_not_create_significance():
    result = paired_t_test([0.0] * 50, [0.007] * 50)
    assert result.sd == 0
    assert result.estimable is False
    assert result.p_raw == 1
    curves = [[0.1] * 5] * 25 + [[0.2] * 5] * 25
    assert seed_ols_slopes(curves, [0, 0.5, 1, 2, 4]) == (0.0,) * 50
    result = seed_slope_test(curves, [0, 0.5, 1, 2, 4])
    assert result.estimate == 0
    assert result.p_raw == 1


@pytest.mark.parametrize("missing", ["seed", "band", "leland", "cell"])
def test_final_matrix_requires_manifest_blocks_and_all_policies(missing, synthetic_final_inputs):
    seeds = list(range(1000, 1050))
    rows = [
        _make_row(policy=p, cost_bps=c, seed=s, vol=0.2, turnover=100)
        for p in ("bs", "leland", "band", "dl")
        for c in (0, 5, 10, 20, 40)
        for s in seeds
    ]
    if missing == "seed":
        rows = [r for r in rows if r.seed != seeds[0]]
    elif missing == "cell":
        rows.pop()
    else:
        rows = [r for r in rows if r.policy != missing]
    with pytest.raises(ValueError, match="incomplete matrix"):
        analyze_protocol_matrix(rows, **synthetic_final_inputs)


def test_fixture_mode_is_explicit_and_final_requires_manifest():
    rows = [
        _make_row(policy=p, cost_bps=c, seed=s, vol=0.2, turnover=100)
        for p in ("bs", "dl")
        for c in (0, 5, 10, 20, 40)
        for s in (1000, 1001)
    ]
    with pytest.raises(ValueError, match="manifest"):
        analyze_protocol_matrix(rows)
    with pytest.raises(ValueError, match="manifest"):
        analyze_protocol_matrix(rows, expected_seeds=[1000, 1001])
    result = analyze_protocol_matrix(
        rows, mode="fixture", alpha=0.5, ci_level=0.5, bootstrap_resamples=1, bootstrap_seed=0
    )
    assert result.to_dict()["analysis_mode"] == "fixture"
    assert (result.alpha, result.ci_level, result.bootstrap_resamples, result.bootstrap_seed) == (
        0.5,
        0.5,
        1,
        0,
    )


def _protocol_rows() -> tuple[list[RunMetricsRow], list[int]]:
    seeds = list(range(1000, 1050))
    return [
        _make_row(policy=p, cost_bps=c, seed=s, vol=0.2 + (s - 1000) * 0.001, turnover=100)
        for p in ("bs", "leland", "band", "dl")
        for c in (0, 5, 10, 20, 40)
        for s in seeds
    ], seeds


def test_final_rejects_an_unverified_seed_list_and_exploratory_settings():
    rows, seeds = _protocol_rows()
    with pytest.raises(ValueError, match="manifest"):
        analyze_protocol_matrix(
            rows,
            expected_seeds=seeds,
            alpha=0.5,
            ci_level=0.5,
            bootstrap_resamples=1,
            bootstrap_seed=0,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("burn_in_days", 499),
        ("observed_days", 1999),
        ("days_per_year", 1),
        ("hedger_count", 39),
    ],
)
@pytest.mark.parametrize("as_mapping", [False, True])
@pytest.mark.parametrize("affected_policy", ["dl", "all"])
def test_final_analysis_rejects_nonprotocol_run_metadata(
    field, value, as_mapping, affected_policy, synthetic_final_inputs
):
    from dataclasses import replace

    rows, _ = _protocol_rows()
    # The same daily volatility looks smaller for DL if it is annualized with D=1.
    rows = [
        replace(
            r,
            **{field: value},
            annualized_realized_volatility=r.annualized_realized_volatility / sqrt(252),
        )
        if affected_policy == "all" or r.policy == affected_policy
        else r
        for r in rows
    ]
    inputs = [r.to_dict() for r in rows] if as_mapping else rows
    with pytest.raises(ValueError, match=field):
        analyze_protocol_matrix(inputs, **synthetic_final_inputs)


@pytest.mark.parametrize("missing", ["one_dl", "one_bs", "one_both", "all_dl"])
def test_missing_rmse_keeps_all_contrasts_and_whole_seed_population(
    missing, synthetic_final_inputs
):
    rows, seeds = _protocol_rows()
    rows = [
        _make_row(
            policy=r.policy,
            cost_bps=r.cost_bps,
            seed=r.seed,
            vol=r.annualized_realized_volatility,
            turnover=100,
            rmse=None,
        )
        if r.cost_bps == 10
        and (
            (missing == "all_dl" and r.policy == "dl")
            or (
                r.seed == seeds[0]
                and (
                    r.policy in {"bs", "dl"}
                    if missing == "one_both"
                    else r.policy == ("bs" if missing == "one_bs" else "dl")
                )
            )
        )
        else r
        for r in rows
    ]
    result = analyze_protocol_matrix(rows, **synthetic_final_inputs)
    assert result.seeds == tuple(seeds)
    assert all(h.n_seeds == 50 for h in result.hypotheses)
    assert len(result.descriptive_contrasts) == 75
    rmse = [r for r in result.descriptive_contrasts if r.metric == "hedging_error_rmse"]
    assert len(rmse) == 15
    for row in result.descriptive_contrasts:
        affected = (
            row.metric == "hedging_error_rmse"
            and row.cost_bps == 10
            and (missing != "one_bs" or row.comparator == "bs")
        )
        n_missing = (50 if missing == "all_dl" else 1) if affected else 0
        assert row.n_seeds == 50
        assert row.n_missing_pairs == n_missing
        assert row.n_complete_pairs == 50 - n_missing
        if affected:
            assert row.estimate is row.relative_change is row.bootstrap_ci is None
        else:
            assert row.estimate is not None and row.bootstrap_ci is not None
    encoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert len(encoded["descriptive_contrasts"]) == 75
    assert sum(r["bootstrap_ci"] is None for r in encoded["descriptive_contrasts"]) == (
        1 if missing == "one_bs" else 3
    )


def test_fixture_analysis_keeps_nonprotocol_calendars_explicit():
    from dataclasses import replace

    rows = [
        replace(
            _make_row(policy=p, cost_bps=c, seed=s, vol=0.2, turnover=100),
            burn_in_days=0,
            observed_days=10,
            days_per_year=360,
            hedger_count=2,
        )
        for p in ("bs", "dl")
        for c in (0, 5, 10, 20, 40)
        for s in (1000, 1001)
    ]
    result = analyze_protocol_matrix(rows, mode="fixture", bootstrap_resamples=10)
    assert result.analysis_mode == "fixture"
    assert all(
        r.n_complete_pairs == 2 and r.n_missing_pairs == 0 for r in result.descriptive_contrasts
    )


def test_analysis_validates_preexisting_typed_rows_before_using_them():
    row = _make_row(policy="bs", cost_bps=10, seed=7, vol=0.2, turnover=100)
    # Restoring a legacy instance can bypass the current dataclass constructor.
    object.__setattr__(row, "schema_version", 1)
    with pytest.raises(ValueError, match="schema"):
        analyze_protocol_matrix([row], mode="fixture", bootstrap_resamples=10)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("alpha", 0.5),
        ("ci_level", 0.5),
        ("bootstrap_resamples", 1),
        ("bootstrap_seed", 0),
    ],
)
def test_final_requires_each_registered_setting(synthetic_final_inputs, setting, value):
    rows, _ = _protocol_rows()
    with pytest.raises(ValueError, match=setting):
        analyze_protocol_matrix(rows, **synthetic_final_inputs, **{setting: value})


def test_final_rejects_changed_manifest_bytes(synthetic_final_inputs):
    rows, _ = _protocol_rows()
    manifest = synthetic_final_inputs["seed_manifest"]
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="manifest SHA256"):
        analyze_protocol_matrix(rows, **synthetic_final_inputs)


def test_edited_protocol_cannot_reuse_the_approval_of_another_revision(synthetic_final_inputs):
    rows, _ = _protocol_rows()
    path = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol["alpha"] = 0.5
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="approved protocol SHA256"):
        analyze_protocol_matrix(rows, **synthetic_final_inputs)


def test_analysis_uses_the_registered_protocol_from_the_package(tmp_path, monkeypatch):
    registered = Path(__file__).resolve().parents[2] / "research/protocol-v1.json"
    assert final_protocol.REGISTERED_PROTOCOL.read_bytes() == registered.read_bytes()
    monkeypatch.chdir(tmp_path)
    local_protocol = tmp_path / "research/protocol-v1.json"
    local_protocol.parent.mkdir()
    local_protocol.write_bytes(b"invalid")
    assert final_protocol.REGISTERED_PROTOCOL.read_bytes() == registered.read_bytes()


@pytest.mark.parametrize(
    "approval",
    [
        {"status": "pending-team-review"},
        {"team_review_completed": False},
    ],
)
def test_draft_protocol_cannot_open_final_manifest(synthetic_final_inputs, approval):
    path = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol.update(approval)
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="team approval"):
        analyze_protocol_matrix([], seed_manifest=path.parent / "absent")


def test_ratified_unfrozen_protocol_cannot_open_final_manifest(synthetic_final_inputs, monkeypatch):
    path = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol["final_test_seed_manifest"]["used_for_runs"] = False
    path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", sha256(path.read_bytes()).hexdigest()
    )
    for manifest_arg in (synthetic_final_inputs["seed_manifest"], path.parent / "absent"):
        with pytest.raises(ValueError, match="issue #17 freeze"):
            analyze_protocol_matrix([], seed_manifest=manifest_arg)


@pytest.mark.parametrize(
    "values,error",
    [
        ([str(i) for i in range(49)], "exactly 50"),
        (["0"] * 50, "duplicate"),
        ([0], "decimal seed strings"),
        ([str(2**64)], "u64 range"),
    ],
)
def test_final_checks_authenticated_manifest_contents(
    synthetic_final_inputs, values, error, monkeypatch
):
    manifest = synthetic_final_inputs["seed_manifest"]
    manifest.write_text(json.dumps(values), encoding="utf-8")
    path = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol["final_test_seed_manifest"]["sha256"] = sha256(manifest.read_bytes()).hexdigest()
    path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", sha256(path.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match=error):
        analyze_protocol_matrix([], **synthetic_final_inputs)


def test_final_cli_writes_verified_analysis(synthetic_final_inputs, tmp_path, capsys):
    from finmath.statistics.__main__ import main

    rows, _ = _protocol_rows()
    rows_path = tmp_path / "metrics.json"
    rows_path.write_text(json.dumps([row.to_dict() for row in rows]), encoding="utf-8")
    main(
        ["--rows", str(rows_path), "--seed-manifest", str(synthetic_final_inputs["seed_manifest"])]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["analysis_mode"] == "final"
    assert (
        report["protocol_sha256"]
        == sha256(final_protocol.REGISTERED_PROTOCOL.read_bytes()).hexdigest()
    )
    assert (
        report["seed_manifest_sha256"]
        == sha256(synthetic_final_inputs["seed_manifest"].read_bytes()).hexdigest()
    )
    assert report["bootstrap_seed"] == 71001
    assert report["n_seeds"] == 50


def test_final_uses_the_registered_values_and_exact_uint64_seed_set(
    synthetic_final_inputs, monkeypatch
):
    from dataclasses import replace

    rows, seeds = _protocol_rows()
    last_seed = 2**64 - 1
    manifest = synthetic_final_inputs["seed_manifest"]
    manifest.write_text(
        json.dumps({"seeds": [str(seed) for seed in [*seeds[:-1], last_seed]]}), encoding="utf-8"
    )
    path = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol.update(alpha=0.1, ci_level=0.9)
    protocol["bootstrap"].update(resamples=15, seed=3)
    protocol["final_test_seed_manifest"]["sha256"] = sha256(manifest.read_bytes()).hexdigest()
    path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", sha256(path.read_bytes()).hexdigest()
    )

    with pytest.raises(ValueError, match="20 missing, 20 unexpected"):
        analyze_protocol_matrix(rows, **synthetic_final_inputs)
    rows = [replace(row, seed=last_seed) if row.seed == seeds[-1] else row for row in rows]
    report = analyze_protocol_matrix(rows, **synthetic_final_inputs).to_dict()
    assert report["seeds"][-1] == str(last_seed)
    assert (
        report["alpha"],
        report["ci_level"],
        report["bootstrap_resamples"],
        report["bootstrap_seed"],
    ) == (
        0.1,
        0.9,
        15,
        3,
    )
    assert all(h["alpha"] == 0.1 and h["t_ci"]["level"] == 0.9 for h in report["hypotheses"])
