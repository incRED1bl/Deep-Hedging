"""CLI integration tests and statistical property verification for issue #13."""

# AI assistance: Antigravity (Google DeepMind). Protocol #1 and docs/metrics-and-statistics.md.

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from finmath.experiments.registry import SCHEMA as REGISTRY_SCHEMA
from finmath.metrics import RunMetricsRow
from finmath.statistics import (
    DEFAULT_COMPARATORS,
    DEFAULT_COST_BPS_GRID,
    analyze_protocol_matrix,
    cli,
    holm_adjust,
    paired_t_test,
    seed_block_bootstrap,
    seed_slope_test,
)
from finmath.statistics.cli import load_expected_seeds, load_metric_rows, main, run_analysis

_POLICIES = ("dl", *DEFAULT_COMPARATORS)


def _load_final_protocol_module() -> object | None:
    try:
        return importlib.import_module("finmath.statistics.final_protocol")
    except ImportError:
        return None


def _patch_final_protocol(
    monkeypatch: pytest.MonkeyPatch,
    *,
    protocol_path: Path,
    approved_sha256: str | None,
) -> None:
    monkeypatch.setattr(cli, "REGISTERED_PROTOCOL_PATH", protocol_path)
    monkeypatch.setattr(cli, "APPROVED_PROTOCOL_SHA256", approved_sha256)
    final_protocol = _load_final_protocol_module()
    if final_protocol is not None:
        monkeypatch.setattr(final_protocol, "REGISTERED_PROTOCOL", protocol_path)
        monkeypatch.setattr(final_protocol, "APPROVED_PROTOCOL_SHA256", approved_sha256)


def _make_row_dict(
    *,
    policy: str,
    cost_bps: int,
    seed: int,
    vol: float,
    turnover: float,
    commission: float = 10.0,
    net_pnl: float = 0.0,
    rmse: float = 0.02,
) -> dict[str, object]:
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
        complete_contracts_count=100,
        incomplete_contracts_excluded=4,
        hedging_error_mean=0.001,
        hedging_error_rmse=rmse,
        hedging_error_tail_loss=0.05,
        max_drawdown=0.08,
        no_trade_day_share=0.01,
        unfilled_hedge_demand_share=0.02,
        limit_hit_count=0,
        negative_equity_days=0,
        min_hedger_equity=10.0,
        equity_observed_days=2000,
        mean_open_calls_shares=400.0,
        zero_booked_fee_share=0.0 if cost_bps > 0 else None,
    ).to_dict()


def _build_synthetic_matrix(
    seeds: list[int],
    *,
    rng: random.Random,
    v_effect: float = 0.0,
    u_effect: float = 0.0,
    slope_effect: float = 0.0,
    noise_v: float = 0.015,
    noise_u: float = 4.0,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        base_vol = 0.20 + rng.gauss(0.0, 0.02)
        base_turn = 100.0 + rng.gauss(0.0, 10.0)
        seed_slope = slope_effect + rng.gauss(0.0, 0.005)
        for cost in DEFAULT_COST_BPS_GRID:
            x = cost / 10.0
            for policy in _POLICIES:
                if policy == "dl":
                    vol = base_vol + v_effect + seed_slope * (x - 1.0) + rng.gauss(0.0, noise_v)
                    turn = base_turn + u_effect + rng.gauss(0.0, noise_u)
                else:
                    vol = base_vol + 0.0005 * x + rng.gauss(0.0, noise_v * 0.5)
                    turn = base_turn + rng.gauss(0.0, noise_u * 0.5)
                rows.append(
                    _make_row_dict(
                        policy=policy,
                        cost_bps=cost,
                        seed=seed,
                        vol=vol,
                        turnover=turn,
                    )
                )
    return rows


def _create_sqlite_db(path: Path, rows: list[dict[str, object]]) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(REGISTRY_SCHEMA)
        conn.execute(
            "INSERT INTO provenance (id, manifest_json) VALUES (1, ?)",
            (json.dumps({"schema_version": 1}),),
        )
        for ordinal, row in enumerate(rows):
            conn.execute(
                "INSERT INTO runs (ordinal, policy, cost_bps, seed, status, metrics_json) "
                "VALUES (?, ?, ?, ?, 'done', ?)",
                (ordinal, row["policy"], row["cost_bps"], row["seed"], json.dumps(row)),
            )
        # Include a pending row without metrics_json to verify WHERE status='done' filtering.
        conn.execute(
            "INSERT INTO runs (ordinal, policy, cost_bps, seed, status, metrics_json) "
            "VALUES (?, 'dl', 99, '999999', 'pending', NULL)",
            (len(rows),),
        )
        conn.commit()


def test_load_metric_rows_formats_and_cli_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(2026)
    fixture_seeds = [1000 + i for i in range(6)]
    fixture_rows = _build_synthetic_matrix(
        fixture_seeds, rng=rng, v_effect=-0.02, u_effect=-5.0, slope_effect=-0.01
    )

    json_list_path = tmp_path / "rows_list.json"
    json_list_path.write_text(json.dumps(fixture_rows), encoding="utf-8")

    json_obj_path = tmp_path / "rows_obj.json"
    json_obj_path.write_text(json.dumps({"rows": fixture_rows}), encoding="utf-8")

    jsonl_path = tmp_path / "rows.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in fixture_rows) + "\n\n",
        encoding="utf-8",
    )

    sqlite_path = tmp_path / "registry.sqlite"
    _create_sqlite_db(sqlite_path, fixture_rows)

    loaded_list = load_metric_rows(json_list_path)
    loaded_obj = load_metric_rows(json_obj_path)
    loaded_jsonl = load_metric_rows(jsonl_path)
    loaded_sqlite = load_metric_rows(sqlite_path)

    assert len(loaded_list) == len(fixture_rows)
    assert loaded_obj == loaded_list
    assert loaded_jsonl == loaded_list
    assert loaded_sqlite == loaded_list

    # Fixture mode CLI writing JSON and Markdown outputs
    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"
    exit_code = main(
        [
            "--input",
            str(sqlite_path),
            "--mode",
            "fixture",
            "--bootstrap-resamples",
            "100",
            "--bootstrap-seed",
            "42",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]
    )
    assert exit_code == 0
    stdout_summary = json.loads(capsys.readouterr().out)
    assert stdout_summary["analysis_mode"] == "fixture"
    assert stdout_summary["n_seeds"] == 6
    assert set(stdout_summary["hypotheses"].keys()) == {"H1", "H2", "H3"}
    assert set(stdout_summary["outputs"].keys()) == {"json", "markdown"}
    assert out_json.is_file()
    assert out_md.is_file()
    report_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert report_payload["analysis_mode"] == "fixture"
    assert report_payload["n_seeds"] == 6
    assert "Protocol #1" in out_md.read_text(encoding="utf-8")

    # Fixture mode CLI without output paths prints Markdown to stdout
    exit_code_stdout = main(
        [
            "--input",
            str(jsonl_path),
            "--mode",
            "fixture",
            "--bootstrap-resamples",
            "100",
        ]
    )
    assert exit_code_stdout == 0
    md_stdout = capsys.readouterr().out
    assert "## Confirmatory Hypotheses (H1-H3)" in md_stdout

    # Fixture mode with pinned seeds including > 2**53 uint64 decimal strings
    uint64_seeds = [2**63 + i for i in range(6)]
    seeds_path = tmp_path / "fixture_seeds.json"
    seeds_path.write_text(json.dumps({"seeds": [str(s) for s in uint64_seeds]}), encoding="utf-8")
    assert load_expected_seeds(seeds_path) == uint64_seeds


def test_final_mode_protocol_and_manifest_enforcement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(2027)
    final_seeds = [2**63 + i for i in range(50)]
    final_rows = _build_synthetic_matrix(
        final_seeds, rng=rng, v_effect=-0.02, u_effect=-5.0, slope_effect=-0.01
    )
    final_json = tmp_path / "final_rows.json"
    final_json.write_text(json.dumps(final_rows), encoding="utf-8")

    manifest_bytes = json.dumps(
        {"schema_version": 1, "seeds": [str(s) for s in final_seeds]}
    ).encode("utf-8")
    seeds_path = tmp_path / "final_seeds.json"
    seeds_path.write_bytes(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    repo_protocol = json.loads(cli.REGISTERED_PROTOCOL_PATH.read_text(encoding="utf-8"))

    # (a) Pending protocol (matching SHA256, but not approved) -> rejected on team approval
    pending_protocol = dict(repo_protocol)
    pending_protocol["status"] = "pending-team-review"
    pending_protocol["team_review_completed"] = False
    pending_protocol["final_test_seed_manifest"] = dict(repo_protocol["final_test_seed_manifest"])
    pending_protocol["final_test_seed_manifest"]["sha256"] = manifest_sha256

    pending_protocol_path = tmp_path / "pending-protocol-v1.json"
    pending_protocol_path.write_text(json.dumps(pending_protocol), encoding="utf-8")
    _patch_final_protocol(
        monkeypatch,
        protocol_path=pending_protocol_path,
        approved_sha256=None,
    )

    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(seeds_path),
            ]
        )
        == 1
    )
    assert "team approval" in capsys.readouterr().err.lower()

    # Build an approved protocol copy in tmp_path (post-freeze synthetic fixture)
    approved_protocol = dict(repo_protocol)
    approved_protocol["status"] = "approved"
    approved_protocol["team_review_completed"] = True
    approved_protocol["final_test_seed_manifest"] = dict(repo_protocol["final_test_seed_manifest"])
    approved_protocol["final_test_seed_manifest"]["sha256"] = manifest_sha256
    approved_protocol["final_test_seed_manifest"]["used_for_runs"] = True

    approved_protocol_path = tmp_path / "approved-protocol-v1.json"
    approved_protocol_bytes = json.dumps(approved_protocol).encode("utf-8")
    approved_protocol_path.write_bytes(approved_protocol_bytes)
    approved_protocol_sha256 = hashlib.sha256(approved_protocol_bytes).hexdigest()
    _patch_final_protocol(
        monkeypatch,
        protocol_path=approved_protocol_path,
        approved_sha256=None,
    )

    # (a2) Approved protocol with unpinned/mismatched APPROVED_PROTOCOL_SHA256 -> rejected
    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(seeds_path),
            ]
        )
        == 1
    )
    assert "approved protocol sha256" in capsys.readouterr().err.lower()

    _patch_final_protocol(
        monkeypatch,
        protocol_path=approved_protocol_path,
        approved_sha256=approved_protocol_sha256,
    )

    # (b) SHA256 mismatch on manifest -> rejected
    mismatched_seeds_path = tmp_path / "mismatched_seeds.json"
    mismatched_seeds_path.write_text(
        json.dumps({"seeds": [str(2**63 + 100 + i) for i in range(50)]}),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(mismatched_seeds_path),
            ]
        )
        == 1
    )
    assert "sha256" in capsys.readouterr().err.lower()

    # (c) Bootstrap overrides in final mode -> rejected
    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(seeds_path),
                "--bootstrap-resamples",
                "100",
            ]
        )
        == 1
    )
    assert "--bootstrap-resamples" in capsys.readouterr().err

    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(seeds_path),
                "--bootstrap-seed",
                "42",
            ]
        )
        == 1
    )
    assert "--bootstrap-seed" in capsys.readouterr().err

    # (d) Approved protocol + matching manifest + no bootstrap override -> succeeds with 20000/71001
    final_out_json = tmp_path / "final_report.json"
    exit_code_final = main(
        [
            "--input",
            str(final_json),
            "--mode",
            "final",
            "--expected-seeds",
            str(seeds_path),
            "--output-json",
            str(final_out_json),
        ]
    )
    assert exit_code_final == 0
    final_summary = json.loads(capsys.readouterr().out)
    assert final_summary["analysis_mode"] == "final"
    assert final_summary["n_seeds"] == 50
    assert final_summary["protocol_sha256"] == approved_protocol_sha256
    assert final_summary["seed_manifest_sha256"] == manifest_sha256
    final_report = json.loads(final_out_json.read_text(encoding="utf-8"))
    assert final_report["analysis_mode"] == "final"
    assert final_report["bootstrap_resamples"] == 20_000
    assert final_report["bootstrap_seed"] == 71_001
    assert final_report["protocol_sha256"] == approved_protocol_sha256
    assert final_report["seed_manifest_sha256"] == manifest_sha256


def test_cli_validation_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = random.Random(7)
    rows = _build_synthetic_matrix([1000, 1001, 1002], rng=rng)
    valid_json = tmp_path / "valid.json"
    valid_json.write_text(json.dumps(rows), encoding="utf-8")

    # 1. mode="final" without --expected-seeds
    assert main(["--input", str(valid_json), "--mode", "final"]) == 1
    assert "--expected-seeds" in capsys.readouterr().err

    # 2. NaN / Infinity in JSON
    nan_json = tmp_path / "nan.json"
    bad_rows = [dict(rows[0], annualized_realized_volatility=float("nan"))]
    nan_json.write_text(json.dumps(bad_rows, allow_nan=True), encoding="utf-8")
    assert main(["--input", str(nan_json), "--mode", "fixture"]) == 1
    assert "non-finite" in capsys.readouterr().err

    inf_jsonl = tmp_path / "inf.jsonl"
    inf_jsonl.write_text('{"annualized_realized_volatility": Infinity}\n', encoding="utf-8")
    assert main(["--input", str(inf_jsonl), "--mode", "fixture"]) == 1
    assert "non-finite" in capsys.readouterr().err

    # 3. Existing --output-json / --output-markdown must not be overwritten
    existing_json = tmp_path / "existing.json"
    existing_json.write_text("keep-me", encoding="utf-8")
    assert (
        main(
            [
                "--input",
                str(valid_json),
                "--mode",
                "fixture",
                "--output-json",
                str(existing_json),
            ]
        )
        == 1
    )
    assert "refusing to overwrite" in capsys.readouterr().err
    assert existing_json.read_text(encoding="utf-8") == "keep-me"

    existing_md = tmp_path / "existing.md"
    existing_md.write_text("keep-md", encoding="utf-8")
    assert (
        main(
            [
                "--input",
                str(valid_json),
                "--mode",
                "fixture",
                "--output-markdown",
                str(existing_md),
            ]
        )
        == 1
    )
    assert "refusing to overwrite" in capsys.readouterr().err
    assert existing_md.read_text(encoding="utf-8") == "keep-md"

    # 4. Empty inputs (JSON, JSONL, SQLite) and non-JSON in SQLite
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    assert main(["--input", str(empty_json), "--mode", "fixture"]) == 1
    assert capsys.readouterr().err

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n   \n", encoding="utf-8")
    assert main(["--input", str(empty_jsonl), "--mode", "fixture"]) == 1
    assert capsys.readouterr().err

    empty_db = tmp_path / "empty.sqlite"
    with closing(sqlite3.connect(empty_db)) as conn:
        conn.executescript(REGISTRY_SCHEMA)
        conn.commit()
    assert main(["--input", str(empty_db), "--mode", "fixture"]) == 1
    assert capsys.readouterr().err

    corrupt_db = tmp_path / "corrupt.db"
    with closing(sqlite3.connect(corrupt_db)) as conn:
        conn.executescript(REGISTRY_SCHEMA)
        conn.execute(
            "INSERT INTO runs (ordinal, policy, cost_bps, seed, status, metrics_json) "
            "VALUES (0, 'dl', 10, '1000', 'done', 'not-json')"
        )
        conn.commit()
    assert main(["--input", str(corrupt_db), "--mode", "fixture"]) == 1
    assert capsys.readouterr().err

    # 5. Valid JSON missing required RunMetricsRow fields -> handled as validation error (exit 1)
    missing_fields_json = tmp_path / "missing_fields.json"
    missing_fields_json.write_text(
        json.dumps([{"schema_version": 2, "policy": "dl"}]),
        encoding="utf-8",
    )
    assert main(["--input", str(missing_fields_json), "--mode", "fixture"]) == 1
    assert "error:" in capsys.readouterr().err


def test_permutation_invariance_of_rows_and_expected_seeds() -> None:
    rng = random.Random(101)
    seeds = [1000 + i for i in range(12)]
    rows = _build_synthetic_matrix(
        seeds, rng=rng, v_effect=-0.015, u_effect=-3.0, slope_effect=-0.008
    )

    shuffled_rows = list(rows)
    rng.shuffle(shuffled_rows)
    shuffled_seeds = list(seeds)
    rng.shuffle(shuffled_seeds)

    res_orig = run_analysis(
        rows,
        mode="fixture",
        expected_seeds=seeds,
        bootstrap_resamples=150,
        bootstrap_seed=77,
    )
    res_perm = run_analysis(
        shuffled_rows,
        mode="fixture",
        expected_seeds=shuffled_seeds,
        bootstrap_resamples=150,
        bootstrap_seed=77,
    )

    assert res_orig.seeds == res_perm.seeds
    for h_orig, h_perm in zip(res_orig.hypotheses, res_perm.hypotheses, strict=True):
        assert h_orig.hypothesis_id == h_perm.hypothesis_id
        assert h_orig.estimate == pytest.approx(h_perm.estimate)
        assert h_orig.statistic == pytest.approx(h_perm.statistic)
        assert h_orig.p_raw == pytest.approx(h_perm.p_raw)
        assert h_orig.p_adjusted == pytest.approx(h_perm.p_adjusted)
        assert h_orig.t_ci.lower == pytest.approx(h_perm.t_ci.lower)
        assert h_orig.t_ci.upper == pytest.approx(h_perm.t_ci.upper)


def test_type_i_error_calibration_under_h0() -> None:
    rng = random.Random(12345)
    n_replications = 200
    n_seeds = 50
    cost_multipliers = tuple(c / 10.0 for c in DEFAULT_COST_BPS_GRID)
    false_rejections = 0

    for _ in range(n_replications):
        dv = [rng.gauss(0.0, 0.02) for _ in range(n_seeds)]
        du = [rng.gauss(0.0, 5.0) for _ in range(n_seeds)]
        dv_mat = [[rng.gauss(0.0, 0.02) for _ in cost_multipliers] for _ in range(n_seeds)]

        h1 = paired_t_test(
            dv, [0.0] * n_seeds, hypothesis_id="H1", endpoint="V", alternative="less"
        )
        h2 = paired_t_test(
            du, [0.0] * n_seeds, hypothesis_id="H2", endpoint="U", alternative="less"
        )
        h3 = seed_slope_test(
            dv_mat, cost_multipliers, hypothesis_id="H3", endpoint="slope", alternative="less"
        )
        p_adj = holm_adjust([h1.p_raw, h2.p_raw, h3.p_raw])
        if any(p <= 0.05 for p in p_adj):
            false_rejections += 1

    fwer = false_rejections / n_replications
    assert 0.01 <= fwer <= 0.11


def test_power_under_h1() -> None:
    rng = random.Random(9876)
    seeds = [1000 + i for i in range(50)]
    rows = _build_synthetic_matrix(
        seeds,
        rng=rng,
        v_effect=-0.02,
        u_effect=-5.0,
        slope_effect=-0.015,
        noise_v=0.01,
        noise_u=3.0,
    )
    result = analyze_protocol_matrix(
        rows,
        mode="fixture",
        expected_seeds=seeds,
        bootstrap_resamples=200,
        bootstrap_seed=55,
    )
    assert len(result.hypotheses) == 3
    for h in result.hypotheses:
        assert h.p_adjusted is not None
        assert h.p_adjusted < 0.01
        assert h.rejected is True


def test_seed_block_bootstrap_ci_coverage() -> None:
    rng = random.Random(54321)
    n_matrices = 100
    n_seeds = 50
    true_mean = -0.02
    covered = 0

    for rep in range(n_matrices):
        obs = [true_mean + rng.gauss(0.0, 0.03) for _ in range(n_seeds)]
        ci = seed_block_bootstrap(
            {"H1": obs},
            resamples=300,
            bootstrap_seed=1000 + rep,
            ci_level=0.95,
        )["H1"]
        assert ci.lower is not None and ci.upper is not None
        if ci.lower <= true_mean <= ci.upper:
            covered += 1

    coverage = covered / n_matrices
    assert 0.85 <= coverage <= 1.00


def test_holm_adjust_properties() -> None:
    raw = [0.04, 0.01, 0.02]
    adj = holm_adjust(raw)

    # Exact manual formula for 3 hypotheses:
    # sorted: (0.01, idx=1) -> 3*0.01 = 0.03
    #         (0.02, idx=2) -> max(0.03, 2*0.02) = 0.04
    #         (0.04, idx=0) -> max(0.04, 1*0.04) = 0.04
    assert adj == pytest.approx((0.04, 0.03, 0.04))

    for p_r, p_a in zip(raw, adj, strict=True):
        assert p_a >= p_r
        assert p_a <= 1.0

    # Order preservation after sorting by raw p-values
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    sorted_adj = [adj[i] for i in order]
    assert sorted_adj == sorted(sorted_adj)


def test_final_mode_missing_registered_protocol_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(2029)
    final_seeds = [2**63 + i for i in range(50)]
    final_rows = _build_synthetic_matrix(
        final_seeds, rng=rng, v_effect=-0.02, u_effect=-5.0, slope_effect=-0.01
    )
    final_json = tmp_path / "final_rows.json"
    final_json.write_text(json.dumps(final_rows), encoding="utf-8")

    seeds_path = tmp_path / "final_seeds.json"
    seeds_path.write_text(
        json.dumps({"schema_version": 1, "seeds": [str(s) for s in final_seeds]}),
        encoding="utf-8",
    )

    missing_protocol_path = tmp_path / "missing-protocol-v1.json"
    _patch_final_protocol(
        monkeypatch,
        protocol_path=missing_protocol_path,
        approved_sha256=None,
    )

    assert (
        main(
            [
                "--input",
                str(final_json),
                "--mode",
                "final",
                "--expected-seeds",
                str(seeds_path),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert str(missing_protocol_path) in err
    if _load_final_protocol_module() is None:
        assert "repository checkout" in err
        assert "research/protocol-v1.json" in err


def test_final_mode_seed_manifest_forward_compatibility(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(2030)
    final_seeds = [2**63 + i for i in range(50)]
    final_rows = _build_synthetic_matrix(
        final_seeds, rng=rng, v_effect=-0.02, u_effect=-5.0, slope_effect=-0.01
    )
    final_json = tmp_path / "final_rows.json"
    final_json.write_text(json.dumps(final_rows), encoding="utf-8")

    manifest_bytes = json.dumps(
        {"schema_version": 1, "seeds": [str(s) for s in final_seeds]}
    ).encode("utf-8")
    seeds_path = tmp_path / "final_seeds.json"
    seeds_path.write_bytes(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    repo_protocol = json.loads(cli.REGISTERED_PROTOCOL_PATH.read_text(encoding="utf-8"))
    approved_protocol = dict(repo_protocol)
    approved_protocol["status"] = "approved"
    approved_protocol["team_review_completed"] = True
    approved_protocol["final_test_seed_manifest"] = dict(repo_protocol["final_test_seed_manifest"])
    approved_protocol["final_test_seed_manifest"]["sha256"] = manifest_sha256
    approved_protocol["final_test_seed_manifest"]["used_for_runs"] = True
    approved_protocol_bytes = json.dumps(approved_protocol).encode("utf-8")
    approved_protocol_path = tmp_path / "approved-protocol-v1.json"
    approved_protocol_path.write_bytes(approved_protocol_bytes)
    approved_protocol_sha256 = hashlib.sha256(approved_protocol_bytes).hexdigest()

    _patch_final_protocol(
        monkeypatch,
        protocol_path=approved_protocol_path,
        approved_sha256=approved_protocol_sha256,
    )

    recorded_calls: list[dict[str, object]] = []
    real_analyze = analyze_protocol_matrix

    def _stub_analyze_protocol_matrix(
        rows: object,
        *,
        mode: str = "fixture",
        seed_manifest: object = None,
        alpha: float = 0.05,
        ci_level: float = 0.95,
        bootstrap_resamples: int = 20_000,
        bootstrap_seed: int = 71_001,
        c0_bps: int = 10,
    ) -> object:
        recorded_calls.append(
            {
                "mode": mode,
                "seed_manifest": seed_manifest,
                "alpha": alpha,
                "ci_level": ci_level,
                "bootstrap_resamples": bootstrap_resamples,
                "bootstrap_seed": bootstrap_seed,
                "c0_bps": c0_bps,
            }
        )
        if "seed_manifest" in inspect.signature(real_analyze).parameters:
            return real_analyze(
                rows,  # type: ignore[arg-type]
                mode=mode,
                seed_manifest=seed_manifest,  # type: ignore[call-arg]
                alpha=alpha,
                ci_level=ci_level,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed,
                c0_bps=c0_bps,
            )
        return real_analyze(
            rows,  # type: ignore[arg-type]
            mode=mode,
            expected_seeds=final_seeds,
            alpha=alpha,
            ci_level=ci_level,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
            c0_bps=c0_bps,
        )

    monkeypatch.setattr(cli, "analyze_protocol_matrix", _stub_analyze_protocol_matrix)

    final_out_json = tmp_path / "forward_compat_report.json"
    exit_code = main(
        [
            "--input",
            str(final_json),
            "--mode",
            "final",
            "--seed-manifest",
            str(seeds_path),
            "--output-json",
            str(final_out_json),
        ]
    )
    assert exit_code == 0
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["mode"] == "final"
    assert recorded_calls[0]["seed_manifest"] == seeds_path
    summary = json.loads(capsys.readouterr().out)
    assert summary["protocol_sha256"] == approved_protocol_sha256
    assert summary["seed_manifest_sha256"] == manifest_sha256


def test_final_cli_rejects_unfrozen_protocol(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    final_seeds = [2**63 + i for i in range(50)]
    final_rows = _build_synthetic_matrix(final_seeds, rng=random.Random(2031))
    final_json = tmp_path / "final_rows.json"
    final_json.write_text(json.dumps(final_rows), encoding="utf-8")

    manifest_bytes = json.dumps({"seeds": [str(s) for s in final_seeds]}).encode("utf-8")
    seeds_path = tmp_path / "final_seeds.json"
    seeds_path.write_bytes(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    repo_protocol = json.loads(cli.REGISTERED_PROTOCOL_PATH.read_text(encoding="utf-8"))
    unfrozen_protocol = dict(repo_protocol)
    unfrozen_protocol["status"] = "approved"
    unfrozen_protocol["team_review_completed"] = True
    unfrozen_protocol["final_test_seed_manifest"] = dict(repo_protocol["final_test_seed_manifest"])
    unfrozen_protocol["final_test_seed_manifest"]["sha256"] = manifest_sha256
    unfrozen_protocol["final_test_seed_manifest"]["used_for_runs"] = False

    protocol_bytes = json.dumps(unfrozen_protocol).encode("utf-8")
    protocol_path = tmp_path / "unfrozen-approved-protocol-v1.json"
    protocol_path.write_bytes(protocol_bytes)
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()

    _patch_final_protocol(
        monkeypatch,
        protocol_path=protocol_path,
        approved_sha256=protocol_sha256,
    )

    argv = [
        "--input",
        str(final_json),
        "--mode",
        "final",
        "--expected-seeds",
        str(seeds_path),
    ]
    assert main(argv) == 1
    assert "issue #17 freeze" in capsys.readouterr().err.lower()

    monkeypatch.setattr(cli, "_load_final_protocol_module", lambda: None)
    assert main(argv) == 1
    assert "issue #17 freeze" in capsys.readouterr().err.lower()

    with pytest.raises(ValueError, match="issue #17 freeze"):
        cli._verify_and_load_final_manifest(tmp_path / "absent.json")


@pytest.mark.parametrize("alias", ["identical", "parent", "symlink"])
def test_cli_rejects_output_aliases_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], alias: str
) -> None:
    sqlite_path = tmp_path / "runs.sqlite"
    rows = _build_synthetic_matrix(list(range(1000, 1006)), rng=random.Random(1))
    _create_sqlite_db(sqlite_path, rows)
    report = tmp_path / "report"
    if alias == "identical":
        markdown = report
    elif alias == "parent":
        (tmp_path / "nested").mkdir()
        markdown = tmp_path / "nested" / ".." / "report"
    else:
        (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
        markdown = tmp_path / "alias" / "report"
    assert (
        main(
            [
                "--input",
                str(sqlite_path),
                "--mode",
                "fixture",
                "--bootstrap-resamples",
                "10",
                "--output-json",
                str(report),
                "--output-markdown",
                str(markdown),
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "distinct paths" in captured.err
    assert captured.out == ""
    assert not report.exists()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "other", ["out/report/nested", "out/report/../summary", "alias/report/child/../../summary"]
)
def test_cli_rejects_nested_outputs_without_creating_files(tmp_path, capsys, reverse, other):
    out = tmp_path / "out"
    out.mkdir()
    if other.startswith("alias/"):
        (tmp_path / "alias").symlink_to(out, target_is_directory=True)
    paths = [out / "report", tmp_path / other]
    if reverse:
        paths.reverse()
    assert (
        main(
            [
                "--input",
                str(tmp_path / "unused.sqlite"),
                "--mode",
                "fixture",
                "--output-json",
                str(paths[0]),
                "--output-markdown",
                str(paths[1]),
            ]
        )
        == 1
    )
    assert "without nesting" in capsys.readouterr().err
    assert list(out.iterdir()) == []


@pytest.mark.parametrize(
    "other",
    [
        "unused/..",
        "file/child",
        "file/../summary",
        "dangling/child",
        "missing/../file/child",
        "missing/../file/../summary",
        "missing/../dangling/child",
        "missing/../dangling/../summary",
        "missing/../sub/..",
    ],
)
def test_cli_rejects_unusable_output_parents_before_writing(tmp_path, capsys, other):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "file").write_text("unchanged")
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    assert (
        main(
            [
                "--mode",
                "fixture",
                "--input",
                str(tmp_path / "unused.sqlite"),
                "--output-json",
                str(out / "report"),
                "--output-markdown",
                str(tmp_path / other),
            ]
        )
        == 1
    )
    assert "output" in capsys.readouterr().err
    assert not (tmp_path / "unused").exists()
    assert not (tmp_path / "missing").exists()
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("target_kind", ["file", "symlink", "dangling", "dir"])
def test_cli_rejects_existing_output_via_missing_parent_before_writing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    reverse: bool,
    target_kind: str,
) -> None:
    sqlite_path = tmp_path / "runs.sqlite"
    rows = _build_synthetic_matrix(list(range(1000, 1006)), rng=random.Random(11))
    _create_sqlite_db(sqlite_path, rows)

    existing = tmp_path / "existing.md"
    if target_kind == "file":
        existing.write_text("keep-md", encoding="utf-8")
    elif target_kind == "symlink":
        target_file = tmp_path / "target.md"
        target_file.write_text("keep-target", encoding="utf-8")
        existing.symlink_to(target_file)
    elif target_kind == "dangling":
        existing.symlink_to(tmp_path / "nonexistent.md")
    else:
        existing.mkdir()

    other_out = tmp_path / "out.json"
    traversed_out = tmp_path / "missing" / ".." / "existing.md"
    paths = [other_out, traversed_out]
    if reverse:
        paths.reverse()

    assert (
        main(
            [
                "--input",
                str(sqlite_path),
                "--mode",
                "fixture",
                "--bootstrap-resamples",
                "10",
                "--output-json",
                str(paths[0]),
                "--output-markdown",
                str(paths[1]),
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "refusing to overwrite" in captured.err
    assert captured.out == ""
    assert not other_out.exists()
    assert not (tmp_path / "missing").exists()
    if target_kind == "file":
        assert existing.read_text(encoding="utf-8") == "keep-md"
    elif target_kind == "symlink":
        assert existing.is_symlink()
        assert (tmp_path / "target.md").read_text(encoding="utf-8") == "keep-target"
    elif target_kind == "dangling":
        assert existing.is_symlink()
        assert not existing.exists()
    else:
        assert existing.is_dir()


def test_cli_allows_valid_output_via_missing_parent_traversal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sqlite_path = tmp_path / "runs.sqlite"
    rows = _build_synthetic_matrix(list(range(1000, 1006)), rng=random.Random(12))
    _create_sqlite_db(sqlite_path, rows)

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "missing" / ".." / "new.md"
    assert (
        main(
            [
                "--input",
                str(sqlite_path),
                "--mode",
                "fixture",
                "--bootstrap-resamples",
                "10",
                "--output-json",
                str(out_json),
                "--output-markdown",
                str(out_md),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["outputs"].keys()) == {"json", "markdown"}
    assert out_json.is_file()
    assert (tmp_path / "new.md").is_file()


def test_output_paths_allow_traversing_a_shared_directory(tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    cli._check_output_paths(tmp_path / "report", alias / "shared" / ".." / "summary")
    cli._check_output_paths(tmp_path / "shared" / "report", alias / "shared" / ".." / "summary")
    assert not (tmp_path / "shared").exists()


@pytest.mark.parametrize("path_kind", ["loop", "parent_loop", "traversed_loop"])
@pytest.mark.parametrize("single_output", [False, True])
def test_cli_handles_output_symlink_loop(tmp_path, capsys, path_kind, single_output):
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    out = tmp_path / "out"
    out.mkdir()
    if path_kind == "loop":
        md_path = loop
    elif path_kind == "parent_loop":
        md_path = loop / "report"
    else:
        md_path = tmp_path / "missing" / ".." / "loop" / "report"
    argv = [
        "--input",
        str(tmp_path / "unused.sqlite"),
        "--mode",
        "fixture",
        "--output-markdown",
        str(md_path),
    ]
    if not single_output:
        argv.extend(["--output-json", str(out / "report")])
    assert main(argv) == 1
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()
    assert list(out.iterdir()) == []


def test_validate_output_path_converts_resolve_runtime_error_to_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raise_loop(self: Path, strict: bool = False) -> Path:
        raise RuntimeError(f"Symlink loop from {self}")

    monkeypatch.setattr(Path, "resolve", _raise_loop)
    with pytest.raises(ValueError, match="cannot resolve output path"):
        cli._validate_output_path(tmp_path / "missing" / ".." / "report.md")


def test_cli_rejects_case_aliases_on_destination_filesystem(tmp_path, capsys):
    if not cli._case_insensitive_directory(tmp_path):
        pytest.skip("destination filesystem distinguishes case")
    out = tmp_path / "out"
    out.mkdir()
    assert (
        main(
            [
                "--input",
                str(tmp_path / "unused.sqlite"),
                "--mode",
                "fixture",
                "--output-json",
                str(out / "report"),
                "--output-markdown",
                str(out / "REPORT"),
            ]
        )
        == 1
    )
    assert "distinct paths" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_case_sensitive_destinations_allow_distinct_case_paths(tmp_path):
    if cli._case_insensitive_directory(tmp_path):
        pytest.skip("destination filesystem ignores case")
    cli._check_output_paths(tmp_path / "report", tmp_path / "REPORT")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("suffix", ["", "nested", "../summary"])
def test_cli_rejects_unicode_aliases_without_writing(tmp_path, capsys, reverse, suffix):
    if not cli._directory_aliases(tmp_path, "\u00e9", "e\u0301"):
        pytest.skip("destination filesystem distinguishes Unicode normalization")
    out = tmp_path / "out"
    out.mkdir()
    paths = [out / "report-\u00e9", out / "report-e\u0301"]
    paths[1] = paths[1] / suffix
    if reverse:
        paths.reverse()
    assert (
        main(
            [
                "--input",
                str(tmp_path / "unused.sqlite"),
                "--mode",
                "fixture",
                "--output-json",
                str(paths[0]),
                "--output-markdown",
                str(paths[1]),
            ]
        )
        == 1
    )
    assert "distinct paths" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_normalization_sensitive_destinations_allow_distinct_unicode_paths(tmp_path):
    if cli._directory_aliases(tmp_path, "\u00e9", "e\u0301"):
        pytest.skip("destination filesystem ignores Unicode normalization")
    cli._check_output_paths(tmp_path / "report-\u00e9", tmp_path / "report-e\u0301")
    assert list(tmp_path.iterdir()) == []
