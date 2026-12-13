# Pin tampering and inference regression cases.

import hashlib
import io
import json
import math
import platform
import runpy
import shutil
import struct
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from validation_fixtures import write_synthetic_calibration

from finmath import market_handoff
from finmath.data_release import verify_release
from finmath.freeze_fixture import load_fixture, load_frozen
from finmath.hedge_diagnostics import HedgeDay, HedgeTrace, render_figure
from finmath.market_cell_export import _journal_digest
from finmath.market_evidence import (
    _execution_orders,
    _verify_execution,
    _verify_run,
    build_market_plan,
    build_plan_provenance,
    encode_evidence,
    verify_market_release_config,
)
from finmath.market_handoff import finalize_freeze
from finmath.market_journal import CHUNK_DAYS
from finmath.market_matrix import FIGURE_CELL, cell_hashes
from finmath.market_source import CELL_DIRECTORY, SOURCE_NAME, write_market_source
from finmath.metrics import DailyMarketRecord, summarize_run
from finmath.statistics import final_protocol

_MOCK_FIGURE_TRACE = HedgeTrace(
    160, 30000, 0.0, 10_000, (HedgeDay(500, 30, 0, 0), HedgeDay(501, 31, 1, 0))
)


def test_handoff_requires_the_pinned_replay_market_shock_scales(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "crates/market-sim/tests/fixtures"
    config = json.loads((fixture / "integrated-scenario.json").read_bytes())
    original = {
        "public_fundamental": 0.015,
        "fundamentalist_private": 0.008,
        "trend_private": 0.008,
        "noise_private": 0.012,
    }
    (tmp_path / "simulation-config.json").write_text(json.dumps(config))
    verify_market_release_config(config | {"shock_scales": original}, tmp_path)
    candidate = config | {"shock_scales": original | {"public_fundamental": 0.04}}
    with pytest.raises(ValueError, match="shock_scales differs"):
        verify_market_release_config(candidate, tmp_path)
    (tmp_path / "simulation-config.json").write_text(json.dumps(candidate))
    verify_market_release_config(candidate, tmp_path)


def _write_json(path, data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def bundle(tmp_path):
    first_layer = [[0.0] * 6 for _ in range(32)]
    first_layer[0][0] = 1.5
    first_layer[0][-1] = 1.0
    second_layer = [[0.0] * 32 for _ in range(32)]
    second_layer[0][0] = 1.0
    output_layer = [[1.0] + [0.0] * 31]
    normalization = {
        "mean": [0.1, 0, 0, 0, 0, 0],
        "scale": [2.0, 1, 1, 1, 1, 0.004],
    }
    checkpoint_hash = _write_json(
        tmp_path / "checkpoint.json",
        {
            "schema_version": 2,
            "normalization": normalization,
            "layers": [
                {"weights": first_layer, "bias": [0.0] * 32},
                {"weights": second_layer, "bias": [0.0] * 32},
                {"weights": output_layer, "bias": [-0.2]},
            ],
        },
    )
    fees = [0, 5, 10, 20, 40]
    manifest = {
        "schema_version": 1,
        "purpose": "synthetic_fixture",
        "source_commit": "a" * 40,
        "final_test_included": False,
        "kaggle": None,
        "fees_bps": fees,
        "normalization_sha256": hashlib.sha256(
            json.dumps(normalization, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "files": {"checkpoint.json": checkpoint_hash},
    }
    records = []
    for fee in fees:
        for log_moneyness in (-0.1, 0.3):
            commission = fee / 10_000
            hidden = math.tanh(0.75 * (log_moneyness - 0.1) + fee / 40)
            reference_fraction = 1 / (1 + math.exp(0.2 - math.tanh(hidden)))
            records.append(
                {
                    "fee_bps": fee,
                    "features": [log_moneyness, 10 / 252, 0.2, 0.3, 1, commission],
                    "target_fraction": reference_fraction,
                }
            )
    payload = {
        "actions.json": {"schema_version": 1, "split": "fixture", "records": records},
        "run.json": {
            "purpose": "synthetic_fixture",
            "seed": 40000,
            "runtime": {
                "python": platform.python_version(),
                "pytorch": None,
                "cuda": None,
                "device": "cpu",
            },
            "config": {
                "width": 32,
                "learning_rate": 0.0003,
                "epochs": 5,
                "commissions": [fee / 10_000 for fee in fees],
            },
            "checkpoint_sha256": checkpoint_hash,
        },
        "selection.json": {
            "schema_version": 1,
            "split": "fixture",
            "status": "selected",
            "criterion": "mean-of-five-per-cost-entropic-risks",
            "model": {
                "training_seed": 40000,
                "width": 32,
                "learning_rate": 0.0003,
                "epoch": 5,
                "risk": 0.001,
                "checkpoint_sha256": checkpoint_hash,
            },
            "band_width_by_fee_bps": dict.fromkeys(map(str, fees), 0.025),
        },
    }
    for name, data in payload.items():
        manifest["files"][name] = _write_json(tmp_path / name, data)
    return tmp_path, manifest


def _load_bundle(bundle):
    directory, manifest = bundle
    pin = _write_json(directory / "manifest.json", manifest)
    return load_fixture(directory, pin)


def test_reproduces_pinned_synthetic_checkpoint(bundle):
    model = _load_bundle(bundle)
    rows = [[0.1, 10 / 252, 0.2, 0.3, 1, commission] for commission in (0.0, 0.004)]
    low, high = model.target_fractions(rows)
    assert 0 < low < high < 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("purpose", "final_evaluation"),
        ("final_test_included", True),
        ("kaggle", {"kernel": "example/test"}),
    ],
)
def test_rejects_non_fixture_bundle(bundle, field, value):
    _, manifest = bundle
    manifest[field] = value
    with pytest.raises(ValueError, match="expected schema v1 synthetic_fixture"):
        _load_bundle(bundle)


def test_needs_external_manifest_pin(bundle):
    directory, manifest = bundle
    _write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest.json: SHA256"):
        load_fixture(directory, "0" * 64)


def test_rejects_modified_payload(bundle):
    directory, _ = bundle
    (directory / "checkpoint.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint.json: SHA256"):
        _load_bundle(bundle)


def test_rejects_modified_normalization_even_with_recomputed_checkpoint_pin(bundle):
    directory, manifest = bundle
    checkpoint = directory / "checkpoint.json"
    data = json.loads(checkpoint.read_bytes())
    data["normalization"]["mean"][0] = 0.5
    manifest["files"]["checkpoint.json"] = _write_json(checkpoint, data)
    with pytest.raises(ValueError, match="normalization SHA256"):
        _load_bundle(bundle)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", {"checkpoint_sha256": "0" * 64}),
        ("split", "validation"),
        ("status", "blocked"),
    ],
)
def test_rejects_incompatible_selection_even_with_recomputed_pin(bundle, field, value):
    directory, manifest = bundle
    report = directory / "selection.json"
    data = json.loads(report.read_bytes())
    data[field] = value
    manifest["files"]["selection.json"] = _write_json(report, data)
    with pytest.raises(ValueError, match="selection must match"):
        _load_bundle(bundle)


@pytest.mark.parametrize(("field", "value"), [("epochs", 10), ("learning_rate", 0.001)])
def test_rejects_run_config_that_differs_from_selected_checkpoint(bundle, field, value):
    directory, manifest = bundle
    path = directory / "run.json"
    run = json.loads(path.read_bytes())
    run["config"][field] = value
    manifest["files"]["run.json"] = _write_json(path, run)
    with pytest.raises(ValueError, match="selection must match"):
        _load_bundle(bundle)


@pytest.mark.parametrize(
    ("modify", "match"),
    [
        (lambda records: records.__delitem__(slice(-2, None)), "all five fee levels"),
        (lambda records: records[0].update(target_fraction=0.9), "reference actions"),
    ],
)
def test_rejects_incomplete_or_incorrect_reference_actions(bundle, modify, match):
    directory, manifest = bundle
    actions = directory / "actions.json"
    data = json.loads(actions.read_bytes())
    modify(data["records"])
    manifest["files"]["actions.json"] = _write_json(actions, data)
    with pytest.raises(ValueError, match=match):
        _load_bundle(bundle)


def _replay_paths(seeds):
    """Encode the four tiny replay arrays without requiring the optional release group."""
    episode_count = len(seeds)
    sample_count = episode_count * 21
    arrays = {
        "episode_seed": ("<u8", "Q", (episode_count,), seeds),
        "spot": ("<f8", "d", (episode_count, 21), [100.0] * sample_count),
        "vol_observed": ("<f8", "d", (episode_count, 21), [0.2] * sample_count),
        "strike": ("<f8", "d", (episode_count,), [100.0] * episode_count),
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED) as archive:
        for name, (dtype, format_code, shape, values) in arrays.items():
            header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode()
            padding = -(10 + len(header) + 1) % 64
            header += b" " * padding + b"\n"
            archive.writestr(
                f"{name}.npy",
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + struct.pack(f"<{len(values)}{format_code}", *values),
            )
    return buffer.getvalue()


@pytest.fixture
def frozen_train_seeds():
    return list(reversed(range(20_000, 30_000)))


@pytest.fixture
def research_bundle(bundle, tmp_path_factory, request, frozen_train_seeds, monkeypatch):
    # Exercise every policy and fee for one interactive seed. The planner tests cover all 50.
    monkeypatch.setattr("finmath.market_evidence.VALIDATION_SEEDS", (30000,))
    directory, manifest = bundle
    release = tmp_path_factory.mktemp("release")
    options = getattr(request, "param", {})
    generation_mode = options.get("generation_mode", "exogenous_pretrain")
    validation_seeds = list(reversed(range(30000, 30050)))
    config_fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/market-sim/tests/fixtures/integrated-scenario.json"
    )
    payloads = {
        "simulation-config.json": config_fixture.read_bytes(),
        "train-seeds.json": json.dumps(list(map(str, frozen_train_seeds))).encode(),
        "validation-seeds.json": json.dumps(list(map(str, validation_seeds))).encode(),
        "DATA_CARD.md": b"Synthetic provenance fixture",
    }
    if generation_mode == "exogenous_pretrain":
        payloads["train-paths.npz"] = _replay_paths(frozen_train_seeds)
        payloads["validation-paths.npz"] = _replay_paths(validation_seeds)
    for name, payload in payloads.items():
        (release / name).write_bytes(payload)
    if options.get("uncalibrated_fixture"):
        (release / "calibration.json").write_text('{"status":"uncalibrated_fixture"}')
    else:
        write_synthetic_calibration(release / "simulation-config.json")
    payloads["calibration.json"] = (release / "calibration.json").read_bytes()
    release_manifest = _write_json(
        release / "manifest.json",
        {
            "schema_version": 1,
            "purpose": "train_validation",
            "final_test_included": False,
            "raw_market_data_included": False,
            "release_id": "synthetic-test",
            "generator_commit": "b" * 40,
            "generation_mode": generation_mode,
            **({"fixture_only": True} if options.get("fixture_only") else {}),
            "created_at_utc": "2026-11-27T21:00:00Z",
            "uv_lock_sha256": "a" * 64,
            "calibration_file": "calibration.json",
            "simulation_config_file": "simulation-config.json",
            "splits": {
                split: {
                    "seeds_file": f"{split}-seeds.json",
                    "episode_count": len(
                        frozen_train_seeds if split == "train" else validation_seeds
                    ),
                }
                for split in ("train", "validation")
            },
            "files": [
                {
                    "path": name,
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                for name, payload in payloads.items()
            ],
        },
    )
    manifest.update(
        purpose="research_freeze",
        kaggle={"kernel": "example-user/example-kernel", "kernel_version": 2},
        calibration_sha256=hashlib.sha256(payloads["calibration.json"]).hexdigest(),
    )
    for name, updates in (
        (
            "run.json",
            {
                "purpose": "train_validation",
                "source_commit": "c" * 40,
                "kaggle": manifest["kaggle"],
                "dataset_manifest_sha256": release_manifest,
                "checkpoint_epoch": 15,
                "train_seeds": list(map(str, frozen_train_seeds)),
                "validation_seeds": list(map(str, validation_seeds)),
            },
        ),
        (
            "selection.json",
            {
                "split": "validation",
                "validation_seeds": sorted(validation_seeds),
                "episode_count": len(validation_seeds),
                "blockers": [],
            },
        ),
        ("actions.json", {"split": "validation"}),
    ):
        path = directory / name
        payload = json.loads(path.read_bytes()) | updates
        if name == "run.json":
            payload["runtime"]["pytorch"] = "0.0.0-mock"
            payload["config"].update(
                epochs=100,
                batch_episodes_per_commission=256,
                shuffle_seed=40000,
                risk_aversion=50,
                horizon=20,
                normalization_split="train",
                optimizer="Adam",
                fill_model="continuous_lot_full_fill_next_close",
                adam_defaults={
                    "lr": 0.0003,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "weight_decay": 0,
                    "amsgrad": False,
                    "maximize": False,
                    "capturable": False,
                    "differentiable": False,
                },
                replay_terms={
                    "commission": 0.001,
                    "size_shares": 1,
                    "days_per_year": 252,
                    "annual_funding_rate": 0,
                    "max_order_shares": 1,
                    "max_position_shares": 500,
                },
                replay_instrument={
                    "lot_size_micros": 10000,
                    "cash_decimal_places": 8,
                    "tick_value_per_share": 1000000,
                },
            )
        if name == "selection.json":
            model = payload["model"]
            model["epoch"] = 15
            fee_keys = [str(fee) for fee in manifest["fees_bps"]]
            candidates = product((32, 64), (0.0003, 0.001), range(5, 101, 5))
            payload["model_candidates"] = [
                dict(
                    model,
                    status="eligible",
                    decision="selected",
                    risk_by_fee_bps=dict.fromkeys(fee_keys, model["risk"]),
                )
                if (width, rate, epoch) == (model["width"], model["learning_rate"], model["epoch"])
                else {
                    "width": width,
                    "learning_rate": rate,
                    "epoch": epoch,
                    "status": "failed",
                }
                for width, rate, epoch in candidates
            ]
            payload["band_candidates_by_fee_bps"] = {
                fee: [
                    {
                        "width": width,
                        "status": "eligible",
                        "risk": 0.001,
                        "risk_by_fee_bps": {fee: 0.001},
                        "decision": "selected",
                    }
                    if width == selected
                    else {"width": width, "status": "failed"}
                    for width in (0.0, 0.01, 0.025, 0.05, 0.10, 0.20)
                ]
                for fee, selected in payload["band_width_by_fee_bps"].items()
            }
        manifest["files"][name] = _write_json(path, payload)

    manifest["files"]["dataset-pin.json"] = _write_json(
        directory / "dataset-pin.json",
        {
            "dataset": "example-user/example-dataset",
            "dataset_version": 3,
            "release_id": "synthetic-test",
            "manifest_sha256": release_manifest,
            "generator_commit": "b" * 40,
        },
    )
    _mock_interactive_transfer(directory, manifest, payloads)
    return directory, manifest, release


def _mock_interactive_transfer(directory, manifest, release_files):
    # Structured test vectors for the acceptance reader. No market execution occurs here.
    config_path = Path(__file__).resolve().parents[1] / "crates/market-sim/tests/fixtures"
    config_path = config_path / "integrated-scenario.json"
    config_data = config_path.read_bytes()
    (directory / "market-config.json").write_bytes(config_data)
    files = manifest["files"]
    files["market-config.json"] = hashlib.sha256(config_data).hexdigest()
    config = json.loads(config_data)
    provenance = build_plan_provenance(
        market_commit=manifest["source_commit"],
        market_config_sha256=files["market-config.json"],
        release_provenance={
            field: hashlib.sha256(release_files.get(name, b"")).hexdigest()
            for field, name in (
                ("calibration_sha256", "calibration.json"),
                ("simulation_config_sha256", "simulation-config.json"),
                ("validation_paths_sha256", "validation-paths.npz"),
            )
        },
        dataset_pin=json.loads((directory / "dataset-pin.json").read_bytes()),
        run=json.loads((directory / "run.json").read_bytes()),
        checkpoint_sha256=files["checkpoint.json"],
        selection_sha256=files["selection.json"],
        normalization_sha256=manifest["normalization_sha256"],
    )
    plan = build_market_plan(
        config, json.loads((directory / "selection.json").read_bytes()), provenance
    )
    files["market-plan.json"] = _write_json(directory / "market-plan.json", plan)
    action_path = directory / "actions.json"
    actions = json.loads(action_path.read_bytes())
    original = {action["fee_bps"]: action for action in actions["records"]}
    records = []
    runs = []
    source_rows = []
    checkpoint_text = (directory / "checkpoint.json").read_text()
    # Each seller writes a fresh 20-day call at its own phase in the rotation.
    contracts = [
        {
            "id": 40 * issue + seller_index,
            "issued_at": issue,
            "expires_at": issue + 20,
            "size_shares": 1,
            "issue_close_ticks": 10_000,
            "settled": True,
            "net_pnl_cash_units": (1 if seller_index < 20 else -1) * 1_000_000_000,
        }
        for seller_index in range(40)
        for issue in range(500 + seller_index % 20, 2481, 20)
    ]
    assert len(contracts) == 3962
    for cell in plan["cells"]:
        identifier = cell["scenario_id"]
        fee = cell["cost_bps"]
        opening = 30
        demand = 1
        sample = {"observation_step": 500, "hedger_id": 160}
        if cell["policy"] == "dl":
            action = original[fee]
            action_features = action["features"][:]
            action_features[0] = 0.0
            reference = 1 / (1 + math.exp(0.2 - math.tanh(math.tanh(-0.075 + fee / 40))))
            records.append(
                {
                    **action,
                    **sample,
                    "scenario_id": identifier,
                    "features": action_features,
                    "target_fraction": reference,
                }
            )
            sample.update(
                observation={
                    "close_ticks": 10_000,
                    "strike_ticks": 10_000,
                    "expires_at": 510,
                    "annualized_volatility": 0.2,
                },
                target_shares=reference,
                target_fraction=reference,
                features=action_features,
            )
            demand = math.trunc(reference * 100 - opening)
        filled = int(cell["policy"] != "leland")
        notional = 100_000_000 * filled
        booked_fee = fee * 10_000 * filled
        sample.update(
            opening_lots=opening,
            requested_lots=demand,
            submitted_lots=demand,
            closing_lots=opening + filled,
            limit_hit=False,
            stock_cash_delta_units=-notional - booked_fee,
            fills=[
                {
                    "type": "fill",
                    "buyer": 160,
                    "seller": 0,
                    "lots": 1,
                    "price_ticks": 10_000,
                    "fee_account": 200,
                    "notional": {"currency": "USD", "units": notional},
                    "fee_per_side": {"currency": "USD", "units": booked_fee},
                }
            ]
            if filled
            else [],
        )
        policy = {
            "method": cell["requested"]["method"],
            "trading_days_per_year": 252,
            "annual_funding_rate": 0.0,
        }
        if cell["policy"] == "band":
            policy["half_width"] = cell["requested"]["band_half_width"]
        if cell["policy"] == "dl":
            policy["checkpoint_json"] = checkpoint_text
        effective = config | {"seed": int(cell["seed"]), "one_way_commission": fee / 10_000}
        source_row = {
            "scenario_id": identifier,
            "opening": {
                "schema_version": 1,
                "step": 0,
                "close_ticks": config["instrument"]["initial_close_ticks"],
                "metadata": {
                    **{
                        key: effective[key]
                        for key in (
                            "seed",
                            "one_way_commission",
                            "population",
                            "limits",
                            "call",
                            "trading_days_per_year",
                            "burn_in_days",
                            "observed_days",
                            "annual_funding_rate",
                        )
                    },
                    "lot_size_micros": 10_000,
                    "cash_decimal_places": 8,
                    "tick_value_per_share": {"units": 1_000_000, "currency": "USD"},
                    "fee_account": 200,
                    "policy": policy,
                },
            },
            "effective_config_json": encode_evidence(effective).decode(),
            "observations": [sample],
            "journal_sha256": hashlib.sha256(identifier.encode()).hexdigest(),
            "contract_outcomes": contracts,
            "ledger_totals": {
                "hedger_requested_lots": demand,
                "hedger_unfilled_lots": demand - filled,
                "hedger_commission_cash_units": booked_fee,
                "hedger_equity_burn_in_cash_units": 0,
                "hedger_equity_terminal_cash_units": 500_000_000,
                "complete_contracts_count": len(contracts),
                "positive_cost_fills": int(fee > 0) * filled,
                "zero_booked_fee_fills": 0,
                "full_fill_orders": int(filled == demand),
                "partial_fill_orders": int(0 < filled < demand),
                "unfilled_orders": int(filled == 0),
            },
        }
        source_rows.append(source_row)
        metrics = {
            "schema_version": 2,
            "seed": cell["seed"],
            "policy": cell["policy"],
            "cost_bps": fee,
            "burn_in_days": 500,
            "observed_days": 2000,
            "days_per_year": 252,
            "hedger_count": 40,
            "annualized_realized_volatility": 0.2 if filled else 0.0,
            "executed_shares_per_day": 0.01 * filled / 2000,
            "hedger_executed_shares_per_day": 0.01 * filled / 2000,
            "dollar_volume_per_day": filled / 2000,
            "total_commission_paid": booked_fee / 100_000_000,
            "net_pnl_observed": 5.0,
            "net_pnl_per_hedger": 0.125,
            "lifetime_net_pnl": 5.5,
            "complete_contracts_count": len(contracts),
            "incomplete_contracts_excluded": 1038,  # 1000 pre-window and 38 still open.
            "hedging_error_mean": 0.0,
            "hedging_error_rmse": 0.1,
            "hedging_error_tail_loss": 0.1,
            "max_drawdown": 0.25 if filled else 0.0,
            "no_trade_day_share": (2000 - filled) / 2000,
            "unfilled_hedge_demand_share": (demand - filled) / demand,
            "limit_hit_count": 0,
            "negative_equity_days": 0,
            "min_hedger_equity": 0.5,
            "equity_observed_days": 2000,
            "mean_open_calls_shares": 38,
            "zero_booked_fee_share": 0 if fee and filled else None,
        }
        runs.append(
            {
                "scenario_id": identifier,
                "status": "completed",
                "effective_config_sha256": cell["effective_config_sha256"],
                "journal_sha256": source_row["journal_sha256"],
                "applied": cell["requested"],
                "metrics": metrics,
                "source_record_sha256": hashlib.sha256(encode_evidence(source_row)).hexdigest(),
            }
        )
    actions["records"] = records
    files["actions.json"] = _write_json(action_path, actions)
    figure = "positions-and-trades.svg"
    figure_data = render_figure(
        _MOCK_FIGURE_TRACE,
        label=records[0]["scenario_id"],
        measurements=("positions", "trades"),
        opening_anchor=True,
        suffix=".svg",
    )
    (directory / figure).write_bytes(figure_data)
    files[figure] = hashlib.sha256(figure_data).hexdigest()
    source_path = directory / "market-source.json"
    files[source_path.name] = _write_json(
        source_path,
        {
            "schema_version": 1,
            "purpose": "interactive_market_runner_source",
            "split": "validation",
            "fixture_only": False,
            "final_test_included": False,
            "source_commit": manifest["source_commit"],
            "executable_sha256": "e" * 64,
            "plan_sha256": files["market-plan.json"],
            "runs": source_rows,
        },
    )
    files["interactive-validation.json"] = _write_json(
        directory / "interactive-validation.json",
        {
            "schema_version": 1,
            "purpose": "interactive_market_validation",
            "split": "validation",
            "status": "passed",
            "final_test_included": False,
            "fixture_only": False,
            "source_commit": manifest["source_commit"],
            "executable_sha256": "e" * 64,
            "checkpoint_sha256": files["checkpoint.json"],
            "plan_sha256": files["market-plan.json"],
            "provenance": provenance,
            "source_sha256": files["market-source.json"],
            "scenario_ids": [record["scenario_id"] for record in records],
            "figures": [figure],
            "figure_windows": {
                figure: {
                    "scenario_id": records[0]["scenario_id"],
                    "first_step": 500,
                    "last_step": 501,
                    "hedger_id": 160,
                    "measurements": ["positions", "trades"],
                },
            },
            "artifact_sha256": {name: files[name] for name in ("actions.json", figure)},
            "runs": runs,
            "limitations": "Mock evidence to exercise the parser.",
        },
    )


def _rebind_mock_selection(directory, manifest):
    files = manifest["files"]
    plan_path = directory / "market-plan.json"
    plan = json.loads(plan_path.read_bytes())
    plan["provenance"]["selection_sha256"] = files["selection.json"]
    files[plan_path.name] = _write_json(plan_path, plan)
    evidence_path = directory / "interactive-validation.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["plan_sha256"] = files[plan_path.name]
    source_path = directory / "market-source.json"
    source = json.loads(source_path.read_bytes())
    source["plan_sha256"] = files[plan_path.name]
    files[source_path.name] = _write_json(source_path, source)
    evidence["source_sha256"] = files[source_path.name]
    evidence["provenance"] = plan["provenance"]
    files[evidence_path.name] = _write_json(evidence_path, evidence)


def _load_research(research_bundle):
    directory, manifest, release = research_bundle
    pin = _write_json(directory / "manifest.json", manifest)
    return load_frozen(directory, pin, release)


def test_final_runner_authenticates_the_freeze_before_planning(
    research_bundle, tmp_path_factory, monkeypatch
):
    directory, manifest, release = research_bundle
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    verify = runpy.run_path(str(scripts / "run_market_final_test.py"))["verify_inputs"]
    monkeypatch.setitem(
        verify.__globals__, "verify_build", lambda _args, commit: {"source_commit": commit}
    )
    registration = tmp_path_factory.mktemp("final-registration")
    seed_manifest = registration / "synthetic-final-seeds.json"
    protocol_path = registration / "synthetic-final-protocol.json"
    monkeypatch.setattr(final_protocol, "REGISTERED_PROTOCOL", protocol_path)
    args = SimpleNamespace(
        freeze=directory,
        freeze_sha256=_write_json(directory / "manifest.json", manifest),
        release=release,
        seed_manifest=seed_manifest,
    )

    def register(seeds, active):
        seed_manifest.write_bytes(json.dumps([str(seed) for seed in seeds]).encode())
        protocol = json.loads((scripts.parent / "research/protocol-v1.json").read_bytes())
        protocol["final_test_seed_manifest"].update(
            sha256=hashlib.sha256(seed_manifest.read_bytes()).hexdigest(), used_for_runs=active
        )
        pin = _write_json(protocol_path, protocol)
        monkeypatch.setattr(final_protocol, "APPROVED_PROTOCOL_SHA256", pin)
        return pin

    register(range(90_000, 90_050), False)
    seed_manifest.unlink()
    with pytest.raises(ValueError, match="requires issue #17 freeze release"):
        verify(args)

    register([30_000, *range(90_001, 90_050)], True)
    with pytest.raises(ValueError, match="overlap a reserved protocol seed space"):
        verify(args)

    protocol_pin = register(range(90_000, 90_050), True)
    cells, identity, config, checkpoint = verify(args)
    assert len({cell["scenario_id"] for cell in cells}) == 1000
    assert {int(cell["seed"]) for cell in cells} == set(range(90_000, 90_050))
    assert all(cell["scenario_id"].startswith("final-test-") for cell in cells)
    assert identity["freeze_sha256"] == args.freeze_sha256
    assert identity["protocol_sha256"] == protocol_pin
    seed_pin = hashlib.sha256(seed_manifest.read_bytes()).hexdigest()
    assert identity["seed_manifest_sha256"] == seed_pin
    assert identity["checkpoint_sha256"] == hashlib.sha256(checkpoint).hexdigest()
    assert (config["burn_in_days"], config["observed_days"]) == (500, 2000)

    (directory / "checkpoint.json").write_bytes(b"tampered")
    seed_manifest.unlink()
    with pytest.raises(ValueError, match="checkpoint.json: SHA256 differs"):
        verify(args)


def test_freeze_loads_indexed_source_and_detects_per_cell_tampering(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "market-source.json"
    index = json.loads(path.read_bytes())
    cells = directory / "market-source-cells"
    cells.mkdir()
    entries = []
    for row in reversed(index["runs"]):
        identifier = row["scenario_id"]
        digest = _write_json(cells / f"{identifier}.json", row)
        entries.append({"scenario_id": identifier, "sha256": digest})
    index.update(schema_version=2, runs=entries)
    manifest["files"][path.name] = _write_json(path, index)
    report = directory / "interactive-validation.json"
    evidence = json.loads(report.read_bytes())
    evidence["source_sha256"] = manifest["files"][path.name]
    manifest["files"][report.name] = _write_json(report, evidence)
    _load_research(research_bundle)

    # A well-formed SVG with updated digests must still match its cell's sampled executions.
    figure = directory / evidence["figures"][0]
    original_figure = figure.read_bytes()
    figure.write_bytes(original_figure.replace(b"</svg>", b"<!-- changed --></svg>"))
    assert figure.read_bytes() != original_figure
    digest = hashlib.sha256(figure.read_bytes()).hexdigest()
    evidence["artifact_sha256"][figure.name] = manifest["files"][figure.name] = digest
    manifest["files"][report.name] = _write_json(report, evidence)
    with pytest.raises(ValueError, match="figure differs from the sampled market executions"):
        _load_research(research_bundle)
    figure.write_bytes(original_figure)
    digest = hashlib.sha256(original_figure).hexdigest()
    evidence["artifact_sha256"][figure.name] = manifest["files"][figure.name] = digest
    manifest["files"][report.name] = _write_json(report, evidence)

    last = cells / (entries[-1]["scenario_id"] + ".json")
    with last.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256 differs"):
        _load_research(research_bundle)
    # An error in the first cell must reach the verifier before it reads the broken last cell.
    first_id = entries[0]["scenario_id"]
    next(run for run in evidence["runs"] if run["scenario_id"] == first_id)["status"] = "failed"
    manifest["files"][report.name] = _write_json(report, evidence)
    with pytest.raises(ValueError, match=f"{first_id}: applied inputs"):
        _load_research(research_bundle)


def _write_handoff(work, directory, manifest):
    handoff = work / "handoff"
    candidate = handoff / "candidate"
    candidate.mkdir(parents=True)
    files = manifest["files"]
    plan_files = {name: files[name] for name in ("market-plan.json", "market-config.json")}
    for name in plan_files:
        shutil.copyfile(directory / name, handoff / name)
    prepared_files = {}
    for name in ("checkpoint.json", "run.json", "selection.json", "dataset-pin.json"):
        shutil.copyfile(directory / name, candidate / name)
        prepared_files[name] = files[name]
    for name in ("submission.json", "provenance.json", "validation-pnl.json"):
        prepared_files[name] = _write_json(candidate / name, {})
    preparation_pin = _write_json(
        candidate / "preparation.json",
        {
            "schema_version": 1,
            "purpose": "validation_selected_candidate",
            "final_test_included": False,
            "files": prepared_files,
            "normalization_sha256": manifest["normalization_sha256"],
            "kaggle": manifest["kaggle"],
        },
    )
    handoff_pin = _write_json(
        handoff / "handoff.json",
        {
            "schema_version": 1,
            "purpose": "selected_candidate_market_handoff",
            "split": "validation",
            "final_test_included": False,
            "candidate_preparation_sha256": preparation_pin,
            "files": plan_files,
        },
    )
    return handoff, handoff_pin


def _write_validation_work(work, directory, handoff_pin, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    publish = runpy.run_path(str(scripts / "run_market_validation.py"))["publish"]
    source = json.loads((directory / SOURCE_NAME).read_bytes())
    report = json.loads((directory / "interactive-validation.json").read_bytes())
    actions = json.loads((directory / "actions.json").read_bytes())["records"]
    identity = {
        "handoff_sha256": handoff_pin,
        "plan_sha256": source["plan_sha256"],
        "provenance": report["provenance"],
        "source_commit": source["source_commit"],
        "executable_sha256": source["executable_sha256"],
        "build": {
            "rustc_version": "rustc 1.100.1",
            "target": "aarch64-apple-darwin",
            "profile": {
                "base": "release",
                "opt_level": "3",
                "debug_info": False,
                "debug_assertions": False,
            },
        },
    }
    work.mkdir()
    _write_json(work / "identity.json", identity)
    directories = []
    for row, run in zip(source["runs"], report["runs"], strict=True):
        identifier = row["scenario_id"]
        cell = work / "cells" / identifier
        directories.append(cell)
        journal = cell / "journal"
        journal.mkdir(parents=True)
        if identifier == FIGURE_CELL:
            # Opening balance 30 lots. The first observed auction buys one lot.
            for step in range(521):
                day = {"schema_version": 1, "step": step, "postings": []}
                if step == 0:
                    day.update(
                        row["opening"], postings=[{"type": "opening", "agent": 160, "net_lots": 30}]
                    )
                if step == 501:
                    day["postings"] = row["observations"][0]["fills"]
                with (journal / f"{step - step % CHUNK_DAYS:010d}.jsonl").open("a") as stream:
                    stream.write(json.dumps(day) + "\n")
        else:
            _write_json(journal / "0000000000.json", row["opening"])
        if len(directories) == 1:
            row["ledger_totals"]["hedger_equity_terminal_cash_units"] = -500_000_000
            run["metrics"].update(net_pnl_observed=-5.0, net_pnl_per_hedger=-0.125)
        row["journal_sha256"] = run["journal_sha256"] = _journal_digest(journal)
        (cell / "config.json").write_text(row["effective_config_json"])
        (cell / "source.json").write_bytes(encode_evidence(row))
        run["source_record_sha256"] = hashlib.sha256(encode_evidence(row)).hexdigest()
        records = [action for action in actions if action["scenario_id"] == identifier]
        (cell / "actions.json").write_bytes(encode_evidence({"records": records}))
        (cell / "run.json").write_bytes(encode_evidence(run))
        _write_json(
            cell / "receipt.json",
            {
                "scenario_id": identifier,
                "journal_sha256": row["journal_sha256"],
                "files": cell_hashes(cell),
            },
        )
    return publish(work / "matrix", directories, identity)


def test_validation_report_checks_runner_output_before_publishing(
    research_bundle, tmp_path_factory, monkeypatch, capsys
):
    directory, manifest, release = research_bundle
    root = tmp_path_factory.mktemp("report")
    handoff, handoff_pin = _write_handoff(root, directory, manifest)
    work, evidence = root / "work", root / "evidence"
    source_pin = _write_validation_work(work, directory, handoff_pin, monkeypatch)

    def report(pin=source_pin):
        return market_handoff.report_validation(handoff, handoff_pin, release, work, pin, evidence)

    with pytest.raises(ValueError, match="SHA256 differs from its pin"):
        report("0" * 64)
    identity = work / "identity.json"
    original = identity.read_bytes()
    _write_json(identity, {"split": "final-test"})
    with pytest.raises(ValueError, match="expected validation runner output"):
        report()
    identity.write_bytes(original)

    index = work / "matrix/source" / SOURCE_NAME
    original = index.read_bytes()
    incomplete = json.loads(original)
    incomplete["runs"].pop()
    with pytest.raises(ValueError, match="source index differs"):
        report(_write_json(index, incomplete))
    index.write_bytes(original)

    for path, error in [
        (work / "matrix/actions.json", "published actions.json differs"),
        (work / "matrix/runs.json", "published runs.json differs"),
        (work / "matrix/provenance.json", "published provenance.json differs"),
        (work / "cells" / FIGURE_CELL / "journal/0000000000.jsonl", "differs from its receipt"),
    ]:
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=error):
            report()
        path.write_bytes(original)
        assert not evidence.exists()

    # The synthetic transfer supplies just one observation, so the real runner's
    # 20-auction figure must fail even though all receipt hashes agree.
    with pytest.raises(ValueError, match="missing figure observation"):
        report()
    assert not evidence.exists()
    monkeypatch.setattr(market_handoff, "FIGURE_WINDOW", (160, 500, 501))
    market_handoff.main(
        [
            "report",
            "--handoff",
            str(handoff),
            "--handoff-sha256",
            handoff_pin,
            "--release",
            str(release),
            "--work",
            str(work),
            "--market-source-sha256",
            source_pin,
            "--output",
            str(evidence),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert (result["cells"], result["dl_scenarios"], result["actions"]) == (20, 5, 5)
    assert result["negative_pnl_cells"] == 1
    assert {p.name for p in evidence.iterdir()} == {
        "interactive-validation.json",
        "actions.json",
        "positions-and-trades.svg",
    }
    report_bytes = (evidence / "interactive-validation.json").read_bytes()
    assert result["evidence_sha256"] == hashlib.sha256(report_bytes).hexdigest()
    assert json.loads(report_bytes)["runs"][0]["metrics"]["net_pnl_per_hedger"] == -0.125
    figure = "positions-and-trades.svg"
    assert (evidence / figure).read_bytes() == (directory / figure).read_bytes()
    assert json.loads((evidence / "actions.json").read_bytes()) == json.loads(
        (directory / "actions.json").read_bytes()
    )
    with pytest.raises(ValueError, match="destination already exists"):
        report()
    freeze = root / "freeze"
    frozen = finalize_freeze(
        handoff,
        handoff_pin,
        release,
        evidence,
        result["evidence_sha256"],
        freeze,
        market_source=work / "matrix/source" / SOURCE_NAME,
        market_source_sha256=source_pin,
    )
    assert load_frozen(freeze, frozen["manifest_sha256"], release)


def test_finalize_stages_indexed_cells_and_retries_after_bad_cell(
    research_bundle, tmp_path_factory
):
    directory, manifest, release = research_bundle
    work = tmp_path_factory.mktemp("transfer")
    handoff, handoff_pin = _write_handoff(work, directory, manifest)
    evidence = work / "evidence"
    evidence.mkdir()
    producer = work / "producer"
    source = json.loads((directory / SOURCE_NAME).read_bytes())
    rows = source.pop("runs")
    source_pin = write_market_source(producer, source, iter(rows))
    report = json.loads((directory / "interactive-validation.json").read_bytes())
    report["source_sha256"] = source_pin
    report_pin = _write_json(evidence / "interactive-validation.json", report)
    for name in ["actions.json", *report["figures"]]:
        shutil.copyfile(directory / name, evidence / name)
    output = work / "freeze"

    def finalize():
        return finalize_freeze(
            handoff,
            handoff_pin,
            release,
            evidence,
            report_pin,
            output,
            market_source=producer / SOURCE_NAME,
            market_source_sha256=source_pin,
        )

    last = producer / CELL_DIRECTORY / (rows[-1]["scenario_id"] + ".json")
    original = last.read_bytes()
    last.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="SHA256 differs"):
        finalize()
    assert not output.exists()
    last.write_bytes(original)
    result = finalize()
    last.unlink()
    assert load_frozen(output, result["manifest_sha256"], release)


def test_loads_research_contract_with_mock_provenance(research_bundle):
    model = _load_research(research_bundle)
    [fraction] = model.target_fractions([[0.1, 10 / 252, 0.2, 0.3, 1, 0.004]])
    assert 0 < fraction < 1


def test_research_freeze_cli_does_not_import_handoff(research_bundle):
    directory, manifest, release = research_bundle
    pin = _write_json(directory / "manifest.json", manifest)
    code = (
        'import runpy, sys; sys.modules["finmath.market_handoff"] = None; '
        "from finmath import market_evidence; market_evidence.VALIDATION_SEEDS = (30000,); "
        'runpy.run_module("finmath.freeze_fixture", run_name="__main__")'
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(directory), pin, "--release", str(release)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Verified research bundle across 0, 5, 10, 20 and 40 bps.\n"


def test_finalize_cli_verifies_staged_evidence_without_freeze_cli(
    research_bundle, tmp_path_factory
):
    directory, manifest, release = research_bundle
    transfer = tmp_path_factory.mktemp("transfer")
    handoff, handoff_pin = _write_handoff(transfer, directory, manifest)
    files = manifest["files"]
    evidence = transfer / "evidence"
    evidence.mkdir()
    evidence_file = evidence / "interactive-validation.json"
    for name in (evidence_file.name, "actions.json", "positions-and-trades.svg"):
        (evidence / name).write_bytes((directory / name).read_bytes())
    output = transfer / "freeze"
    code = (
        'import runpy, sys; sys.modules["finmath.freeze_fixture"] = None; '
        "from finmath import market_evidence; market_evidence.VALIDATION_SEEDS = (30000,); "
        'runpy.run_module("finmath.market_handoff", run_name="__main__")'
    )

    def finalize(evidence_pin):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                "finalize",
                "--handoff",
                str(handoff),
                "--handoff-sha256",
                handoff_pin,
                "--release",
                str(release),
                "--evidence",
                str(evidence),
                "--evidence-sha256",
                evidence_pin,
                "--market-source",
                str(directory / "market-source.json"),
                "--market-source-sha256",
                files["market-source.json"],
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    original_evidence = evidence_file.read_bytes()
    changed_evidence = json.loads(original_evidence) | {"plan_sha256": "e" * 64}
    rejected = finalize(_write_json(evidence_file, changed_evidence))
    assert rejected.returncode == 1, rejected.stderr
    assert "must come from the pinned research market and plan" in rejected.stderr
    assert not output.exists()

    evidence_file.write_bytes(original_evidence)
    result = finalize(files[evidence_file.name])
    assert result.returncode == 0, result.stderr
    frozen_manifest = json.loads((output / "manifest.json").read_bytes())
    assert frozen_manifest["files"] == files
    assert frozen_manifest["handoff_sha256"] == handoff_pin
    load_frozen(output, json.loads(result.stdout)["manifest_sha256"], release)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("risk_aversion", 1, "risk_aversion"),
        ("normalization_split", "validation", "normalization_split"),
        ("batch_episodes_per_commission", 1, "batch_size"),
        ("shuffle_seed", 40001, "shuffle_seed"),
        ("epochs", 99, "epochs"),
        ("epochs", 95, "epochs"),
        ("commissions", [False, 0.0005, 0.001, 0.002, 0.004], "commissions"),
        ("horizon", 19, "horizon"),
        ("optimizer", "SGD", "optimizer"),
        ("adam_defaults.betas", [0.8, 0.99], "Adam"),
        ("adam_defaults.lr", 0.001, "Adam"),
        ("adam_defaults.maximize", True, "Adam"),
        ("adam_defaults.foreach", True, "Adam"),
        ("adam_defaults.fused", True, "Adam"),
        ("adam_defaults.decoupled_weight_decay", True, "Adam"),
        ("fill_model", "same_close", "fill_model"),
        ("replay_terms.max_order_shares", 2, "replay_terms"),
        ("replay_terms.size_shares", True, "replay_terms"),
        ("replay_instrument.lot_size_micros", 5000, "replay_instrument"),
    ],
)
def test_research_rejects_repinned_training_recipe(research_bundle, field, value, message):
    directory, manifest, _ = research_bundle
    path = directory / "run.json"
    run = json.loads(path.read_bytes())
    config = run["config"]
    *parents, field = field.split(".")
    for key in parents:
        config = config[key]
    config[field] = value
    manifest["files"][path.name] = _write_json(path, run)
    with pytest.raises(ValueError, match=message):
        _load_research(research_bundle)


@pytest.mark.parametrize("frozen_train_seeds", [range(20_000, 29_999)], ids=["missing-29999"])
def test_research_rejects_incomplete_training_split_even_when_run_matches_release(research_bundle):
    with pytest.raises(ValueError, match="all 10000 seeds"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    ("research_bundle", "reason"),
    [
        ({"fixture_only": True, "uncalibrated_fixture": True}, "fixture_only"),
        ({"fixture_only": True}, "fixture_only"),
        ({"uncalibrated_fixture": True}, "uncalibrated_fixture"),
    ],
    indirect=["research_bundle"],
    ids=["both-markers", "manifest-marker", "calibration-marker"],
)
def test_research_freeze_rejects_repinned_fixture_release(research_bundle, reason):
    directory, _, release = research_bundle
    verify_release(release, directory / "dataset-pin.json")
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    "research_bundle", [{"generation_mode": "interactive_seeded"}], indirect=True
)
def test_research_requires_exogenous_replay_paths(research_bundle):
    with pytest.raises(ValueError, match="requires an exogenous_pretrain release"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    ("candidate", "risk", "reason"),
    [
        ((64, 0.001, 100), -0.099, "complete #16 model audit"),
        ((32, 0.0003, 10), 0.001 + 5e-9, "complete #16 model audit"),
        ((64, 0.001, 100), math.nan, "must declare finite risk"),
    ],
)
def test_research_rechecks_model_winner(research_bundle, candidate, risk, reason):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == candidate:
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps=dict.fromkeys(fee_keys, risk),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


def test_research_rejects_mismatched_mlp_risk_vs_per_fee_mean(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    for row in selection["model_candidates"]:
        key = (row["width"], row["learning_rate"], row["epoch"])
        if key == (32, 0.0003, 15):
            row.update(risk=0.001, risk_by_fee_bps=dict.fromkeys(fee_keys, 0.1))
        elif key == (32, 0.0003, 20):
            row.update(
                status="eligible",
                risk=0.02,
                risk_by_fee_bps=dict.fromkeys(fee_keys, 0.02),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)


def test_research_rejects_mismatched_runner_up_and_band_risk_by_fee(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    original = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]

    selection = json.loads(json.dumps(original))
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 20):
            row.update(
                status="eligible",
                risk=0.02,
                risk_by_fee_bps=dict.fromkeys(fee_keys, 0.0001),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)

    selection = json.loads(json.dumps(original))
    for row in selection["band_candidates_by_fee_bps"]["20"]:
        if row["width"] == 0.025:
            row["risk_by_fee_bps"] = {"20": 0.1}
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)


def test_research_accepts_mlp_risk_matching_mean_of_varying_fee_risks(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    risk_by_fee = {"0": -0.013, "5": 0.007, "10": 0.019, "20": 0.041, "40": 0.111}
    reported_mean = sum(risk_by_fee.values()) / 5
    selection["model"]["risk"] = reported_mean
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 15):
            row.update(risk=reported_mean, risk_by_fee_bps=risk_by_fee)
    manifest["files"][path.name] = _write_json(path, selection)
    _rebind_mock_selection(directory, manifest)
    _load_research(research_bundle)


@pytest.mark.parametrize(
    "risk_by_fee",
    [
        None,
        [0.001] * 5,
        {"0": 0.001, "5": 0.001, "10": 0.001, "20": 0.001},
        {"0": 0.001, "5": 0.001, "10": 0.001, "20": 0.001, "40": 0.001, "80": 0.001},
        {"0": 0.001, "5": 0.001, "10": math.nan, "20": 0.001, "40": 0.001},
        {"0": False, "5": 0.0, "10": 0.0, "20": 0.0, "40": 0.0},
    ],
)
def test_research_rejects_invalid_risk_by_fee_bps(research_bundle, risk_by_fee):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 15):
            if risk_by_fee is None:
                row.pop("risk_by_fee_bps")
            else:
                row["risk_by_fee_bps"] = risk_by_fee
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="must declare finite risk"):
        _load_research(research_bundle)


@pytest.mark.parametrize(("width", "risk"), [(0.20, -0.099), (0.01, 0.001 + 5e-9)])
def test_research_rechecks_band_winner_for_each_fee(research_bundle, width, risk):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    for row in selection["band_candidates_by_fee_bps"]["20"]:
        if row["width"] == width:
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps={"20": risk},
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="selected band at 20 bps"):
        _load_research(research_bundle)


def test_research_breaks_ties_against_global_minimum_independent_of_row_order(
    research_bundle,
):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    model_risks = {
        (32, 0.0003, 5): 0.001 + 5e-9,
        (32, 0.0003, 20): 0.001 - 5e-9,
        (32, 0.001, 5): 0.001 - 5e-9,
        (64, 0.0003, 5): 0.001 - 8e-9,
    }
    for row in selection["model_candidates"]:
        key = (row["width"], row["learning_rate"], row["epoch"])
        if key in model_risks:
            risk = model_risks[key]
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps=dict.fromkeys(fee_keys, risk),
            )
    selection["model_candidates"].reverse()
    band_risks = {0.01: 0.001 + 5e-9, 0.05: 0.001 - 8e-9}
    for fee, rows in selection["band_candidates_by_fee_bps"].items():
        for row in rows:
            if row["width"] in band_risks:
                risk = band_risks[row["width"]]
                row.update(status="eligible", risk=risk, risk_by_fee_bps={fee: risk})
        rows.reverse()
    manifest["files"][path.name] = _write_json(path, selection)
    _rebind_mock_selection(directory, manifest)
    _load_research(research_bundle)


def test_research_requires_own_profile(bundle):
    directory, manifest = bundle
    pin = _write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="expected schema v1 research_freeze"):
        load_frozen(directory, pin, directory)


@pytest.mark.parametrize(
    ("name", "field", "value", "reason"),
    [
        ("selection.json", "split", "fixture", "selection must match"),
        ("selection.json", "validation_seeds", list(range(1000, 1050)), "validation scope"),
        ("selection.json", "blockers", ["unreported candidates"], "validation scope"),
        ("selection.json", "model_candidates", [], "complete #16 model audit"),
        ("run.json", "checkpoint_epoch", 100, "selection must match"),
        ("run.json", "train_seeds", [20000, 20001], "train seeds differ"),
        ("run.json", "kaggle", {"kernel_version": 99}, "Kaggle, source or runtime"),
        ("interactive-validation.json", "status", "blocked", "interactive validation evidence"),
        ("interactive-validation.json", "checkpoint_sha256", "0" * 64, "interactive validation"),
        ("interactive-validation.json", "scenario_ids", ["another"], "declared interactive"),
    ],
)
def test_rejects_inconsistent_research_evidence(research_bundle, name, field, value, reason):
    directory, manifest, _ = research_bundle
    path = directory / name
    payload = json.loads(path.read_bytes())
    payload[field] = value
    manifest["files"][name] = _write_json(path, payload)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


def test_research_requires_the_pinned_calibration(research_bundle):
    _, manifest, _ = research_bundle
    manifest["calibration_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="calibration.json: SHA256"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    ("modify", "reason"),
    [
        (lambda e: e.pop("purpose"), "must come from the pinned research market"),
        (lambda e: e.update(fixture_only=True), "must come from the pinned research market"),
        (lambda e: e.update(final_test_included=True), "must come from the pinned research market"),
        (lambda e: e["runs"].pop(), "missing 1 completed market cells"),
        (lambda e: e["runs"].append(e["runs"][0]), "duplicate or unexpected market cell"),
        (
            lambda e: e["runs"][0]["metrics"].update(seed="1000"),
            "inconsistent research market metrics",
        ),
        (
            lambda e: e["runs"][0]["metrics"].update(equity_observed_days=0),
            "incomplete or inconsistent",
        ),
        (
            lambda e: e["runs"][0]["metrics"].update(hedging_error_rmse=100.0),
            "hedging error metrics differ",
        ),
        (
            lambda e: e["runs"][0]["metrics"].update(hedging_error_mean=0.1),
            "hedging error metrics differ",
        ),
        (
            lambda e: e["runs"][0]["metrics"].update(hedging_error_tail_loss=0.0),
            "hedging error metrics differ",
        ),
        (lambda e: e["runs"][0]["applied"].update(band_half_width=0.05), "applied inputs"),
        (lambda e: e["artifact_sha256"].update({"actions.json": "0" * 64}), "artifact SHA256"),
        (
            lambda e: next(iter(e["figure_windows"].values())).update(last_step=2501),
            "invalid validation figure window",
        ),
        (
            lambda e: next(iter(e["figure_windows"].values())).update(last_step=502),
            "missing figure observation",
        ),
        (
            lambda e: next(iter(e["figure_windows"].values())).update(hedger_id=161),
            "missing figure observation",
        ),
        (
            lambda e: next(iter(e["figure_windows"].values())).update(
                scenario_id="validation-30000-bs-0bps"
            ),
            "differs from the sampled market",
        ),
    ],
)
def test_full_market_transfer_rejects_mismatches(research_bundle, modify, reason):
    directory, manifest, _ = research_bundle
    path = directory / "interactive-validation.json"
    evidence = json.loads(path.read_bytes())
    modify(evidence)
    manifest["files"][path.name] = _write_json(path, evidence)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


def test_market_transfer_checks_each_action_matches_the_cell_fee(research_bundle):
    directory, manifest, _ = research_bundle
    filename = "actions.json"
    actions = json.loads((directory / filename).read_bytes())
    data = actions["records"]
    # Swap the run keys across fees while preserving both five-fee and scenario coverage.
    data[0]["scenario_id"], data[1]["scenario_id"] = data[1]["scenario_id"], data[0]["scenario_id"]
    manifest["files"][filename] = _write_json(directory / filename, actions)
    evidence_path = directory / "interactive-validation.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["artifact_sha256"][filename] = manifest["files"][filename]
    manifest["files"][evidence_path.name] = _write_json(evidence_path, evidence)
    with pytest.raises(ValueError, match="mismatched DL action scenario, observation or fee"):
        _load_research(research_bundle)


def _replace_sample_with_five_lot_fill(row):
    record = row["observations"][0]
    record.update(requested_lots=5, submitted_lots=5, closing_lots=35)
    fill = record["fills"][0]
    fill["lots"] = 5
    fill["notional"]["units"] *= 5
    fill["fee_per_side"]["units"] *= 5
    record["stock_cash_delta_units"] *= 5


@pytest.mark.parametrize(
    ("modify", "reason"),
    [
        (
            lambda row: row["opening"]["metadata"]["policy"].update(method="band"),
            "original market opening differ",
        ),
        (
            lambda row: row["opening"]["metadata"].update(
                shock_scales={
                    "public_fundamental": 0.04,
                    "fundamentalist_private": 0.008,
                    "trend_private": 0.008,
                    "noise_private": 0.012,
                }
            ),
            "opening differs from the effective config",
        ),
        (lambda row: row["observations"][0].update(closing_lots=30), "booked execution sample"),
        (
            lambda row: row["observations"][0]["fills"][0]["fee_per_side"].update(units=1),
            "booked notional or commission",
        ),
        (
            lambda row: row["ledger_totals"].update(complete_contracts_count=0),
            "missing or inconsistent completed contract accounting",
        ),
        (
            lambda row: row["ledger_totals"].update(hedger_equity_terminal_cash_units=1),
            "incomplete or inconsistent",
        ),
        (_replace_sample_with_five_lot_fill, "sampled hedger_requested_lots exceeds"),
        (
            lambda row: row["observations"].append(row["observations"][0]),
            "duplicate original observation",
        ),
        (
            lambda row: row["contract_outcomes"][1].update(id=row["contract_outcomes"][0]["id"]),
            "inconsistent completed contract accounting",
        ),
        (
            lambda row: row["contract_outcomes"][0].update(issued_at=499, expires_at=519),
            "inconsistent completed contract accounting",
        ),
        (
            lambda row: row["contract_outcomes"][-1].update(issued_at=2481, expires_at=2501),
            "inconsistent completed contract accounting",
        ),
        (
            lambda row: row["contract_outcomes"][0].update(settled=False),
            "inconsistent completed contract accounting",
        ),
    ],
)
def test_market_transfer_verifies_original_runner_records(research_bundle, modify, reason):
    directory, manifest, _ = research_bundle
    source_path = directory / "market-source.json"
    source = json.loads(source_path.read_bytes())
    modify(source["runs"][0])
    manifest["files"][source_path.name] = _write_json(source_path, source)
    evidence_path = directory / "interactive-validation.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["source_sha256"] = manifest["files"][source_path.name]
    evidence["runs"][0]["source_record_sha256"] = hashlib.sha256(
        encode_evidence(source["runs"][0])
    ).hexdigest()
    manifest["files"][evidence_path.name] = _write_json(evidence_path, evidence)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


@pytest.mark.parametrize("defect", ["missing", "foreign_id", "swapped_dates"])
def test_freeze_rejects_repinned_contract_rotation_defects(research_bundle, defect):
    directory, manifest, _ = research_bundle
    source_path = directory / "market-source.json"
    report_path = directory / "interactive-validation.json"
    source = json.loads(source_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    booked, run = source["runs"][0], report["runs"][0]
    assert booked["scenario_id"] == run["scenario_id"]
    contracts = booked["contract_outcomes"]
    if defect == "missing":
        # Drop a call settling on the terminal close and reconcile every reported aggregate.
        contracts.remove(next(record for record in contracts if record["id"] == 99_200))
        booked["ledger_totals"]["complete_contracts_count"] = len(contracts)
        run["metrics"].update(
            complete_contracts_count=len(contracts), hedging_error_mean=0.1 / 3961
        )
    elif defect == "foreign_id":
        contracts[0]["id"] = 20_001  # Seller 1 is due on step 501, not 500.
    else:
        first, second = contracts[:2]
        for field in ("issued_at", "expires_at"):
            first[field], second[field] = second[field], first[field]

    files = manifest["files"]
    files[source_path.name] = _write_json(source_path, source)
    report["source_sha256"] = files[source_path.name]
    run["source_record_sha256"] = hashlib.sha256(encode_evidence(booked)).hexdigest()
    files[report_path.name] = _write_json(report_path, report)
    with pytest.raises(ValueError, match="missing or inconsistent completed contract accounting"):
        _load_research(research_bundle)


@pytest.fixture
def booked_market_cell(research_bundle):
    directory, _, _ = research_bundle
    source = json.loads((directory / "market-source.json").read_bytes())
    report = json.loads((directory / "interactive-validation.json").read_bytes())
    plan = json.loads((directory / "market-plan.json").read_bytes())
    config = json.loads((directory / "market-config.json").read_bytes())
    cell = next(cell for cell in plan["cells"] if cell["policy"] == "bs" and cell["cost_bps"] == 5)
    identifier = cell["scenario_id"]
    source_row = next(row for row in source["runs"] if row["scenario_id"] == identifier)
    report_row = next(row for row in report["runs"] if row["scenario_id"] == identifier)
    return report_row, source_row, cell, config


def _verify_booked_cell(booked_market_cell):
    report, source, _, _ = booked_market_cell
    report["source_record_sha256"] = hashlib.sha256(encode_evidence(source)).hexdigest()
    return _verify_run(*booked_market_cell)


@pytest.mark.parametrize(
    "order",
    json.loads((Path(__file__).parent / "fixtures/position-limited-orders.json").read_text()),
)
def test_handoff_reconciles_position_limited_orders(order):
    root = Path(__file__).resolve().parents[1]
    config = json.loads(
        (root / "crates/market-sim/tests/fixtures/integrated-scenario.json").read_text()
    )
    config["limits"].update(
        max_order_lots=100_000, max_abs_position_lots=order["max_abs_position_lots"]
    )
    config["call"]["size_shares"] = 1000
    step = config["burn_in_days"]
    action = {
        "scenario_id": "position-limited",
        "observation_step": step,
        "hedger_id": 160,
        "fee_bps": 0,
        "target_fraction": order["target_shares"] / config["call"]["size_shares"],
        "features": [0.0, 1 / 252, 0.2, 0.0, 1.0, 0.0],
    }
    execution = {
        **action,
        "observation": {
            "close_ticks": 100,
            "strike_ticks": 100,
            "expires_at": step + 1,
            "annualized_volatility": 0.2,
        },
        "opening_lots": 0,
        "closing_lots": 0,
        "target_shares": order["target_shares"],
        "requested_lots": order["requested_lots"],
        "submitted_lots": order["submitted_lots"],
        "limit_hit": True,
        "fills": [],
        "stock_cash_delta_units": 0,
    }
    cell = {"scenario_id": action["scenario_id"]}
    assert _verify_execution(execution, config, cell, {}) == (0, "unfilled_orders")
    _execution_orders(action, execution, config)
    with pytest.raises(ValueError, match="action target differs from the requested order"):
        _execution_orders(action, execution | {"requested_lots": order["submitted_lots"]}, config)


@pytest.mark.parametrize(
    ("field", "divisor"),
    [
        ("total_commission_paid", 1),
        ("net_pnl_observed", 1),
        ("net_pnl_per_hedger", 40),
    ],
)
def test_market_money_uses_exact_ledger_cash_units(booked_market_cell, field, divisor):
    report, source, _, _ = booked_market_cell
    anchor = 2**53 + 7
    million_cash_units = 1_000_000 * 100_000_000
    source["ledger_totals"].update(
        hedger_equity_burn_in_cash_units=anchor,
        hedger_equity_terminal_cash_units=anchor + million_cash_units,
        hedger_commission_cash_units=million_cash_units,
    )
    report["metrics"].update(
        total_commission_paid=1_000_000,
        net_pnl_observed=1_000_000,
        net_pnl_per_hedger=25_000,
    )
    _verify_booked_cell(booked_market_cell)
    expected = report["metrics"][field]
    report["metrics"][field] = math.nextafter(expected, math.inf)
    _verify_booked_cell(booked_market_cell)

    for changed_units in (1, 50_000):
        report["metrics"][field] = (million_cash_units + changed_units) / (100_000_000 * divisor)
        message = (
            "net_pnl_per_hedger"
            if changed_units == 50_000 and field.startswith("net_pnl")
            else "inconsistent research market metrics"
        )
        with pytest.raises(ValueError, match=message):
            _verify_booked_cell(booked_market_cell)


@pytest.mark.parametrize("field", ["net_pnl_observed", "total_commission_paid"])
def test_load_frozen_rechecks_large_cash_amounts_after_repinning(research_bundle, field):
    directory, manifest, _ = research_bundle
    source_path = directory / "market-source.json"
    report_path = directory / "interactive-validation.json"
    source = json.loads(source_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    run = next(
        run
        for run in report["runs"]
        if run["metrics"]["policy"] == "bs" and run["metrics"]["cost_bps"] == 5
    )
    booked = next(row for row in source["runs"] if row["scenario_id"] == run["scenario_id"])
    totals = booked["ledger_totals"]
    cash_units = 1_000_000 * 10**8
    totals["hedger_equity_terminal_cash_units"] = (
        totals["hedger_equity_burn_in_cash_units"] + cash_units
    )
    totals["hedger_commission_cash_units"] = cash_units
    files = manifest["files"]
    files[source_path.name] = _write_json(source_path, source)
    report["source_sha256"] = files[source_path.name]
    run["source_record_sha256"] = hashlib.sha256(encode_evidence(booked)).hexdigest()
    metrics = run["metrics"]
    metrics.update(
        net_pnl_observed=1_000_000, net_pnl_per_hedger=25_000, total_commission_paid=1_000_000
    )
    files[report_path.name] = _write_json(report_path, report)
    _load_research(research_bundle)

    metrics[field] = 1_000_000.0005
    metrics["net_pnl_per_hedger"] = metrics["net_pnl_observed"] / metrics["hedger_count"]
    files[report_path.name] = _write_json(report_path, report)
    with pytest.raises(ValueError, match="inconsistent research market metrics"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("executed_shares_per_day", 0.005 / 2000, "sampled market activity"),
        ("dollar_volume_per_day", 0.0, "sampled market activity"),
        ("no_trade_day_share", 1.0, "executed_shares_per_day must be zero"),
    ],
)
def test_load_frozen_rejects_market_activity_below_the_unchanged_source(
    research_bundle, field, value, message
):
    directory, manifest, _ = research_bundle
    path = directory / "interactive-validation.json"
    report = json.loads(path.read_bytes())
    run = next(run for run in report["runs"] if run["scenario_id"] == "validation-30000-bs-5bps")
    run["metrics"][field] = value
    manifest["files"][path.name] = _write_json(path, report)

    with pytest.raises(ValueError, match=message):
        _load_research(research_bundle)


def test_load_frozen_accepts_runner_rounding_for_sampled_market_activity(research_bundle):
    directory, manifest, _ = research_bundle
    source_path = directory / "market-source.json"
    report_path = directory / "interactive-validation.json"
    source = json.loads(source_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    identifier = "validation-30000-bs-5bps"
    booked = next(row for row in source["runs"] if row["scenario_id"] == identifier)
    run = next(row for row in report["runs"] if row["scenario_id"] == identifier)
    [first] = booked["observations"]
    [fill] = first["fills"]
    second_fill = {
        **fill,
        "lots": 9,
        "notional": {**fill["notional"], "units": 9 * fill["notional"]["units"]},
        "fee_per_side": {**fill["fee_per_side"], "units": 9 * fill["fee_per_side"]["units"]},
    }
    booked["observations"].append(
        {
            **first,
            "observation_step": first["observation_step"] + 1,
            "opening_lots": first["closing_lots"],
            "closing_lots": first["closing_lots"] + 9,
            "requested_lots": 9,
            "submitted_lots": 9,
            "stock_cash_delta_units": 9 * first["stock_cash_delta_units"],
            "fills": [second_fill],
        }
    )
    booked["ledger_totals"].update(
        hedger_requested_lots=10,
        hedger_commission_cash_units=10 * fill["fee_per_side"]["units"],
        full_fill_orders=2,
        positive_cost_fills=2,
    )

    daily = {
        observation["observation_step"] + 1: observation["fills"][0]
        for observation in booked["observations"]
    }
    burn_in = run["metrics"]["burn_in_days"]
    observed_days = run["metrics"]["observed_days"]
    quiet_day = DailyMarketRecord(
        step=burn_in,
        close_price=100.0,
        bilateral_executed_shares=0.0,
        hedger_executed_shares=0.0,
        hedger_commission_paid=0.0,
        hedger_total_equity=0.0,
        hedger_requested_shares=0.0,
        hedger_unfilled_shares=0.0,
        limit_hits=0,
        open_calls_shares=0.0,
        positive_cost_fills=0,
        zero_booked_fee_fills=0,
    )
    daily_records = []
    for step in range(burn_in, burn_in + observed_days + 1):
        if step not in daily:
            daily_records.append(replace(quiet_day, step=step))
            continue
        sampled_fill = daily[step]
        shares = sampled_fill["lots"] * 10_000 / 1_000_000
        daily_records.append(
            replace(
                quiet_day,
                step=step,
                bilateral_executed_shares=shares,
                hedger_executed_shares=shares,
                hedger_requested_shares=shares,
                dollar_volume=sampled_fill["notional"]["units"] / 100_000_000,
                hedger_commission_paid=sampled_fill["fee_per_side"]["units"] / 100_000_000,
                positive_cost_fills=1,
            )
        )
    metrics = summarize_run(
        policy="bs",
        cost_bps=5,
        seed=30000,
        daily_records=daily_records,
        burn_in_days=burn_in,
        observed_days=observed_days,
    )
    assert metrics.executed_shares_per_day == 4.9999999999999996e-05
    assert metrics.dollar_volume_per_day == 10 / observed_days
    run["metrics"].update(
        executed_shares_per_day=metrics.executed_shares_per_day,
        hedger_executed_shares_per_day=metrics.hedger_executed_shares_per_day,
        dollar_volume_per_day=metrics.dollar_volume_per_day,
        total_commission_paid=metrics.total_commission_paid,
        no_trade_day_share=metrics.no_trade_day_share,
    )
    files = manifest["files"]
    files[source_path.name] = _write_json(source_path, source)
    report["source_sha256"] = files[source_path.name]
    run["source_record_sha256"] = hashlib.sha256(encode_evidence(booked)).hexdigest()
    files[report_path.name] = _write_json(report_path, report)
    _load_research(research_bundle)

    exact_bound = 0.1 / observed_days
    for understated_volume, message in (
        (0.0, "no_trade_day_share must be 1"),
        (math.nextafter(exact_bound, 0.0, steps=9), "sampled market activity"),
    ):
        run["metrics"]["executed_shares_per_day"] = understated_volume
        files[report_path.name] = _write_json(report_path, report)
        with pytest.raises(ValueError, match=message):
            _load_research(research_bundle)


def test_load_frozen_accepts_market_activity_outside_the_sample(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "interactive-validation.json"
    report = json.loads(path.read_bytes())
    run = next(run for run in report["runs"] if run["scenario_id"] == "validation-30000-bs-5bps")
    run["metrics"].update(
        executed_shares_per_day=0.03 / 2000,
        dollar_volume_per_day=3 / 2000,
        no_trade_day_share=1998 / 2000,
    )
    manifest["files"][path.name] = _write_json(path, report)

    _load_research(research_bundle)


def test_market_money_accepts_the_binary64_representation_of_large_ledger_totals(
    booked_market_cell,
):
    report, source, _, _ = booked_market_cell
    units = 2**61 + 17
    cash_value = units / 100_000_000
    assert (
        cash_value.as_integer_ratio()[0] * 100_000_000 != units * cash_value.as_integer_ratio()[1]
    )
    source["ledger_totals"].update(
        hedger_equity_terminal_cash_units=units, hedger_commission_cash_units=units
    )
    report["metrics"].update(
        total_commission_paid=cash_value,
        net_pnl_observed=cash_value,
        net_pnl_per_hedger=cash_value / 40,
    )
    _verify_booked_cell(booked_market_cell)


def test_market_contract_errors_accept_rounding_from_quote_currency(booked_market_cell):
    report, source, _, _ = booked_market_cell
    for contract in source["contract_outcomes"]:
        contract.update(issue_close_ticks=30, net_pnl_cash_units=-10_000_000)
    shortfall = 0.1 / 0.3
    assert shortfall != 10_000_000 / 30_000_000
    report["metrics"].update(
        hedging_error_mean=shortfall,
        hedging_error_rmse=shortfall,
        hedging_error_tail_loss=shortfall,
    )
    _verify_booked_cell(booked_market_cell)


def test_sampled_fills_cannot_exceed_the_booked_total_with_same_requested_lots(booked_market_cell):
    report, source, _, _ = booked_market_cell
    _replace_sample_with_five_lot_fill(source)
    source["ledger_totals"].update(
        hedger_requested_lots=5,
        hedger_unfilled_lots=4,
        partial_fill_orders=1,
        full_fill_orders=0,
    )
    report["metrics"]["unfilled_hedge_demand_share"] = 0.8
    with pytest.raises(ValueError, match="sampled hedger_filled_lots exceeds"):
        _verify_booked_cell(booked_market_cell)


def test_sampled_unfilled_lots_cannot_exceed_the_booked_total(booked_market_cell):
    report, source, _, _ = booked_market_cell
    record = source["observations"][0]
    record.update(requested_lots=3, submitted_lots=3)
    source["ledger_totals"].update(
        hedger_requested_lots=3,
        hedger_unfilled_lots=1,
        partial_fill_orders=1,
        full_fill_orders=0,
    )
    report["metrics"].update(
        unfilled_hedge_demand_share=1 / 3, hedger_executed_shares_per_day=0.02 / 2000
    )
    with pytest.raises(ValueError, match="sampled hedger_unfilled_lots exceeds"):
        _verify_booked_cell(booked_market_cell)


@pytest.mark.parametrize("fill_count", [2, 7])
def test_bilateral_samples_preserve_distinct_fills_and_hedger_sides(booked_market_cell, fill_count):
    report, source, _, _ = booked_market_cell
    buyer = source["observations"][0]
    fill = buyer["fills"][0]
    fill["seller"] = 161
    fee = fill["fee_per_side"]["units"]
    notional = fill["notional"]["units"]
    buyer.update(
        requested_lots=fill_count,
        submitted_lots=fill_count,
        closing_lots=30 + fill_count,
        stock_cash_delta_units=-fill_count * (notional + fee),
        fills=[fill.copy() for _ in range(fill_count)],
    )
    seller = {
        **buyer,
        "hedger_id": 161,
        "requested_lots": -fill_count,
        "submitted_lots": -fill_count,
        "closing_lots": 30 - fill_count,
        "stock_cash_delta_units": fill_count * (notional - fee),
    }
    source["observations"].append(seller)
    source["ledger_totals"].update(
        hedger_requested_lots=2 * fill_count,
        hedger_commission_cash_units=2 * fill_count * fee,
        full_fill_orders=2,
        positive_cost_fills=fill_count,
    )
    report["metrics"].update(
        total_commission_paid=2 * fill_count * fee / 100_000_000,
        executed_shares_per_day=fill_count / 200_000,
        hedger_executed_shares_per_day=2 * fill_count / 200_000,
        dollar_volume_per_day=fill_count / 2000,
    )
    assert set(_verify_booked_cell(booked_market_cell)) == {(500, 160), (500, 161)}

    for field, message in (
        ("executed_shares_per_day", "cannot exceed both sides of market fills"),
        ("dollar_volume_per_day", "sampled market activity"),
    ):
        aggregate = report["metrics"][field]
        report["metrics"][field] = aggregate / 2
        with pytest.raises(ValueError, match=message):
            _verify_booked_cell(booked_market_cell)
        report["metrics"][field] = aggregate

    source["ledger_totals"]["full_fill_orders"] = 1
    with pytest.raises(ValueError, match="sampled full_fill_orders exceeds"):
        _verify_booked_cell(booked_market_cell)
    source["ledger_totals"]["full_fill_orders"] = 2

    source["ledger_totals"]["positive_cost_fills"] = fill_count - 1
    with pytest.raises(ValueError, match="sampled positive_cost_fills exceeds"):
        _verify_booked_cell(booked_market_cell)
    source["ledger_totals"]["positive_cost_fills"] = fill_count

    seller.update(fills=[fill], closing_lots=29, stock_cash_delta_units=notional - fee)
    with pytest.raises(ValueError, match="inconsistent bilateral fill samples"):
        _verify_booked_cell(booked_market_cell)


def test_sampled_trades_on_distinct_days_require_two_trade_days(booked_market_cell):
    report, source, _, _ = booked_market_cell
    [sample] = source["observations"]
    source["observations"].append(
        {
            **sample,
            "observation_step": 501,
            "opening_lots": sample["closing_lots"],
            "closing_lots": sample["closing_lots"] + 1,
        }
    )
    fee = sample["fills"][0]["fee_per_side"]["units"]
    source["ledger_totals"].update(
        hedger_requested_lots=2,
        hedger_commission_cash_units=2 * fee,
        full_fill_orders=2,
        positive_cost_fills=2,
    )
    report["metrics"].update(
        total_commission_paid=2 * fee / 100_000_000,
        executed_shares_per_day=0.02 / 2000,
        hedger_executed_shares_per_day=0.02 / 2000,
        dollar_volume_per_day=2 / 2000,
        no_trade_day_share=1998 / 2000,
    )
    assert set(_verify_booked_cell(booked_market_cell)) == {(500, 160), (501, 160)}

    report["metrics"]["no_trade_day_share"] = 1999 / 2000
    with pytest.raises(ValueError, match="sampled market activity"):
        _verify_booked_cell(booked_market_cell)


def test_research_rejects_relabelled_fixture_without_original_runner_source(research_bundle):
    directory, manifest, _ = research_bundle
    source = directory / "market-source.json"
    manifest["files"].pop(source.name)
    source.unlink()
    with pytest.raises(ValueError, match="missing research_freeze artifacts: market-source.json"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    "contents, error",
    [
        ("arbitrary text", "file contents do not match"),
        ('<svg xmlns="http://www.w3.org/2000/svg"/>', "differs from the sampled market"),
    ],
)
def test_research_rejects_unrelated_figure_contents(research_bundle, contents, error):
    directory, manifest, _ = research_bundle
    figure = directory / "positions-and-trades.svg"
    figure.write_text(contents, encoding="utf-8")
    manifest["files"][figure.name] = hashlib.sha256(figure.read_bytes()).hexdigest()
    evidence_path = directory / "interactive-validation.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["artifact_sha256"][figure.name] = manifest["files"][figure.name]
    manifest["files"][evidence_path.name] = _write_json(evidence_path, evidence)
    with pytest.raises(ValueError, match=error):
        _load_research(research_bundle)


def test_load_frozen_checks_png_against_the_sampled_executions(research_bundle):
    directory, manifest, _ = research_bundle
    files = manifest["files"]
    report_path = directory / "interactive-validation.json"
    report = json.loads(report_path.read_bytes())
    [original] = report["figures"]
    png = (directory / original).with_suffix(".png")
    (directory / original).rename(png)
    del files[original], report["artifact_sha256"][original]
    report["figure_windows"][png.name] = report["figure_windows"].pop(original)
    report["figures"] = [png.name]

    image = (Path(__file__).resolve().parents[1] / "docs/architecture/market-data.png").read_bytes()

    def save_png(contents):
        png.write_bytes(contents)
        files[png.name] = hashlib.sha256(contents).hexdigest()
        report["artifact_sha256"][png.name] = files[png.name]
        files[report_path.name] = _write_json(report_path, report)

    def render(trace):
        return render_figure(
            trace,
            label=report["figure_windows"][png.name]["scenario_id"],
            measurements=("positions", "trades"),
            opening_anchor=True,
            suffix=".png",
        )

    canonical = render(_MOCK_FIGURE_TRACE)
    # A handoff generated on macOS must regenerate byte-for-byte on the Linux CI runner.
    assert hashlib.sha256(canonical).hexdigest() == (
        "79e3826c18939da25d7286a150dcae394ac5511db15e48c6c89dc624cd25a80d"
    )
    save_png(canonical)
    _load_research(research_bundle)
    wrong_trace = HedgeTrace(
        160, 30000, 0.0, 10_000, (HedgeDay(500, 30, 0, 0), HedgeDay(501, 29, 0, 1))
    )
    save_png(render(wrong_trace))
    with pytest.raises(ValueError, match="differs from the sampled market"):
        _load_research(research_bundle)

    save_png(image)
    with pytest.raises(ValueError, match="differs from the sampled market"):
        _load_research(research_bundle)
    save_png(image[:16])
    with pytest.raises(ValueError, match="file contents do not match"):
        _load_research(research_bundle)
