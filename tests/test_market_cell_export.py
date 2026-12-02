"""Check decision evidence against a real Rust auction and the freeze cell verifier."""

# AI assistance: OpenAI Codex. The source of the decision is the Rust executable.

import json
import subprocess
import sys
from pathlib import Path

import pytest

from finmath import market_cell_export, market_handoff
from finmath.finance import Instrument
from finmath.hedge_diagnostics import read_hedge_trace
from finmath.market_cell_export import export_cell
from finmath.mlp_checkpoint import MlpCheckpoint

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates/market-sim/tests/fixtures"


@pytest.fixture
def rust_cell(tmp_path):
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    config = json.loads((FIXTURES / "integrated-scenario.json").read_bytes())
    config.update(seed=30000, burn_in_days=20, observed_days=42)
    config["call"]["size_shares"] = 3
    config_path = cell_dir / "config.json"
    config_path.write_bytes(market_handoff._bytes(config))
    checkpoint = tmp_path / "checkpoint.json"
    model = json.loads((FIXTURES / "checkpoint-order-parity.json").read_bytes())["cases"][1][
        "model"
    ]
    checkpoint.write_text(model)
    journal = cell_dir / "journal"
    subprocess.run(
        [
            "cargo",
            "run",
            "--locked",
            "--release",
            "-p",
            "market-sim",
            "--example",
            "run_scenario",
            "--",
            str(config_path),
            "neural",
            str(journal),
            "--checkpoint",
            str(checkpoint),
            "--hedge-orders",
        ],
        check=True,
        cwd=ROOT,
    )
    auction = json.loads((journal / "0000000001.json").read_bytes())
    first = auction["hedge_orders"][0]
    assert "target_fraction" in first, "original neural action missing from Rust decision"
    assert first["target_shares"] == first["target_fraction"] * 3
    assert first["target_shares"] != int(first["requested_lots"]) * 0.01
    assert "target_fraction" not in auction["hedge_orders"][1]  # Staggered, no call yet.

    cell = {
        "scenario_id": "validation-30000-dl-10bps",
        "seed": "30000",
        "policy": "dl",
        "cost_bps": 10,
        "effective_config_sha256": market_handoff._sha(config_path.read_bytes()),
        "requested": {
            "method": "neural",
            "one_way_commission": 0.001,
            "band_half_width": None,
            "checkpoint_sha256": market_handoff._sha(model.encode()),
        },
    }
    return config_path, journal, cell, model


def test_real_decision_survives_execution_and_export(rust_cell):
    config_path, journal, cell, model = rust_cell
    config = json.loads(config_path.read_bytes())
    source, run, actions = export_cell(config_path, journal, cell)
    samples = market_handoff._verify_run(run, source, cell, config)
    assert source["ledger_totals"]["complete_contracts_count"] == 46
    assert len(source["contract_outcomes"]) == 46
    # Reconcile a rolled contract directly from booked fills, fees, and option cash flows.
    contract = source["contract_outcomes"][0]
    issue, expiry = contract["issued_at"], contract["expires_at"]
    days = [json.loads((journal / f"{t:010d}.json").read_bytes()) for t in range(issue, expiry + 1)]
    issued = next(
        p
        for p in days[0]["postings"]
        if p["type"] == "call_issue" and p["contract"]["id"] == contract["id"]
    )
    agent = issued["contract"]["seller"]
    instrument = config["instrument"]
    inst = Instrument(
        instrument["cash_decimal_places"],
        instrument["tick_value_per_share"],
        instrument["lot_size_micros"],
    )

    def marked_stock(day):
        lots = next(o["closing_lots"] for o in day["hedge_orders"] if o["agent"] == agent)
        return inst.stock_value(day["close_ticks"], lots)

    pnl = issued["premium"]["units"] + marked_stock(days[-1]) - marked_stock(days[0])
    for day in days[1:]:
        for posting in day["postings"]:
            if posting["type"] == "fill" and agent in (posting["buyer"], posting["seller"]):
                pnl += posting["notional"]["units"] * (-1 if posting["buyer"] == agent else 1)
                pnl -= posting["fee_per_side"]["units"]
            if posting["type"] == "funding" and posting["agent"] == agent:
                pnl += posting["interest"]["units"]
            if posting["type"] == "call_settlement" and posting["contract"]["id"] == contract["id"]:
                pnl -= posting["payoff"]["units"]
    assert pnl == contract["net_pnl_cash_units"]

    assert actions and len(actions) == len(samples)
    for action in actions:
        step, agent = action["observation_step"], action["hedger_id"]
        execution = samples[step, agent]
        raw_day = json.loads((journal / f"{step + 1:010d}.json").read_bytes())
        order = next(row for row in raw_day["hedge_orders"] if row["agent"] == agent)
        assert action["features"] == order["features"]
        assert execution["target_shares"] == order["target_shares"]
        assert action["target_fraction"] == order["target_fraction"]
        (fraction,) = MlpCheckpoint.loads(model).target_fractions([action["features"]])
        assert fraction == pytest.approx(action["target_fraction"], abs=1e-12)
        market_handoff._execution_orders(action, execution, config)
    # An altered action smaller than a lot leaves the rounded order intact.
    execution = samples[actions[0]["observation_step"], actions[0]["hedger_id"]]
    auction_step = execution["observation_step"] + 1
    day_path = journal / f"{auction_step:010d}.json"
    day = json.loads(day_path.read_bytes())
    original = next(o for o in day["hedge_orders"] if o["agent"] == execution["hedger_id"])
    original["target_fraction"] += 1e-8
    original["target_shares"] = original["target_fraction"] * config["call"]["size_shares"]
    day_path.write_bytes(market_handoff._bytes(day))
    with pytest.raises(ValueError, match="checkpoint inference"):
        export_cell(config_path, journal, cell)


def test_export_retains_figure_windows_from_rust_journal(rust_cell, tmp_path, monkeypatch):
    config_path, journal, cell, _ = rust_cell
    config = json.loads(config_path.read_bytes())
    source, _, _ = export_cell(config_path, journal, cell)
    fill_samples = {
        (record["observation_step"], record["hedger_id"]): record
        for record in source["observations"]
    }
    output = tmp_path / "evidence"
    monkeypatch.setattr(
        market_cell_export,
        "_read_handoff",
        lambda *_: ({}, {market_handoff.PLAN_NAME: market_handoff._bytes({"cells": [cell]})}),
    )
    argv = [
        "market_cell_export",
        "--handoff",
        str(tmp_path / "handoff"),
        "--handoff-sha256",
        "0" * 64,
        "--scenario-id",
        cell["scenario_id"],
        "--cell-dir",
        str(config_path.parent),
        "--output",
        str(output),
    ]
    windows = [(160, 20, 40), (160, 38, 42), (161, 24, 42)]
    for agent, first, last in windows:
        argv.extend(("--figure-window", str(agent), str(first), str(last)))
    monkeypatch.setattr(sys, "argv", argv)
    market_cell_export.main()
    source = json.loads((output / "source.json").read_bytes())
    run = json.loads((output / "run.json").read_bytes())
    actions = json.loads((output / "actions.json").read_bytes())["records"]
    samples = market_handoff._verify_run(run, source, cell, config)
    figure_samples = {(step, 160) for step in range(20, 42)} | {
        (step, 161) for step in range(23, 42)
    }
    assert samples.keys() == fill_samples.keys() | figure_samples
    action_keys = {(action["observation_step"], action["hedger_id"]) for action in actions}
    assert action_keys == samples.keys()
    assert len(actions) == len(samples)
    assert {key: samples[key] for key in fill_samples} == fill_samples
    assert samples[21, 160]["fills"] == []

    for agent, first, last in windows:
        trace = read_hedge_trace(journal, agent=agent, start=first, end=last)
        for day in trace.days:
            if day.step == config["burn_in_days"]:
                assert samples[day.step, agent]["opening_lots"] == day.closing_lots
                continue
            record = samples[day.step - 1, agent]
            fills = record["fills"]
            assert record["closing_lots"] == day.closing_lots
            assert sum(fill["lots"] for fill in fills if fill["buyer"] == agent) == day.bought_lots
            assert sum(fill["lots"] for fill in fills if fill["seller"] == agent) == day.sold_lots
