# AI assistance: OpenAI ChatGPT. The journal entries contain synthetic fixture data.
import json
import math
from pathlib import Path

import pytest

from finmath.experiments.market_fixture import summarize_journal
from finmath.experiments.registry import Run
from finmath.metrics import RunMetricsRow
from finmath.statistics import analyze_protocol_matrix

CONFIG = {
    "seed": 1000,
    "burn_in_days": 1,
    "observed_days": 2,
    "trading_days_per_year": 252,
    "one_way_commission": 0.0005,
    "population": {"noise_traders": 1, "hedgers": 1},
    "limits": {},
    "call": {},
    "annual_funding_rate": 0.0,
    "instrument": {
        "initial_close_ticks": 10_000,
        "quote_currency": "USD",
        "lot_size_micros": 10_000,
        "cash_decimal_places": 8,
        "tick_value_per_share": 1_000_000,
    },
}


def cash(units: int) -> dict:
    return {"currency": "USD", "units": units}


def write_journal(directory: Path, *, traded_lots: int = 2, funding_rate: float = 0.0) -> None:
    fill = {"type": "fill", "lots": 2, "fee_per_side": cash(105_000)}
    opening = {**CONFIG, "cash_decimal_places": 8, "lot_size_micros": 10_000}
    opening["tick_value_per_share"] = cash(1_000_000)
    opening["annual_funding_rate"] = funding_rate
    for step, close in enumerate((10_000, 10_500, 10_500, 10_710)):
        day = {
            "schema_version": 1,
            "step": step,
            "included_in_metrics": step > 1,
            "close_ticks": close,
            "metadata": opening if step == 0 else None,
            "traded_lots": {1: 2, 3: traded_lots}.get(step, 0),
            "postings": [fill] if step in {1, 3} else [],
            "terminal": None,
        }
        if step == 3:
            day["terminal"] = {"observed_hedger_pnl": [{"agent": 1, "pnl": cash(-300_000_000)}]}
        (directory / f"{step:010d}.json").write_text(json.dumps(day))


def test_reads_actual_volume_fees_pnl_and_burn_in(tmp_path: Path) -> None:
    write_journal(tmp_path)
    metrics, days = summarize_journal(tmp_path, CONFIG)
    assert metrics == pytest.approx(
        {
            "annualized_realized_volatility": math.log(1.02) * math.sqrt(252 / 2),
            "executed_shares_per_day": 0.01,
            "net_pnl_observed": -3,
            "total_fees_observed": 0.0021,
            "no_trade_share": 0.5,
            "burn_in_close_ticks": 10_500,
        }
    )
    assert days == [
        {"step": 2, "close_ticks": 10_500, "traded_lots": 0, "fee_units": 0},
        {"step": 3, "close_ticks": 10_710, "traded_lots": 2, "fee_units": 210_000},
    ]


def test_chunked_journal_matches_daily_and_rejects_torn_last_record(tmp_path: Path) -> None:
    write_journal(tmp_path)
    expected = summarize_journal(tmp_path, CONFIG)
    chunk = tmp_path / "0000000000.jsonl"
    with chunk.open("wb") as stream:
        for path in sorted(tmp_path.glob("*.json")):
            stream.write(path.read_bytes() + b"\n")
            path.unlink()
    assert summarize_journal(tmp_path, CONFIG) == expected
    # Even a parseable record is uncommitted until its newline has been written.
    chunk.write_bytes(chunk.read_bytes().rstrip(b"\n"))
    with pytest.raises(ValueError, match="incomplete"):
        summarize_journal(tmp_path, CONFIG)


def test_opening_must_match_effective_shock_scales(tmp_path: Path) -> None:
    write_journal(tmp_path)
    scales = {
        "public_fundamental": 0.04,
        "fundamentalist_private": 0.008,
        "trend_private": 0.008,
        "noise_private": 0.012,
    }
    candidate = {**CONFIG, "shock_scales": scales}
    with pytest.raises(ValueError, match="shock_scales differs"):
        summarize_journal(tmp_path, candidate)
    opening = tmp_path / "0000000000.json"
    entry = json.loads(opening.read_bytes())
    entry["metadata"]["shock_scales"] = scales
    opening.write_text(json.dumps(entry))
    summarize_journal(tmp_path, candidate)
    with pytest.raises(ValueError, match="shock_scales differs"):
        summarize_journal(tmp_path, CONFIG)


@pytest.mark.parametrize("quiet_step", [1, 2, 3], ids=["burn-in", "first-observed", "later"])
def test_journal_rejects_a_one_tick_move_without_fills(tmp_path: Path, quiet_step: int) -> None:
    write_journal(tmp_path)
    path = tmp_path / f"{quiet_step:010d}.json"
    entry = json.loads(path.read_bytes())
    previous = json.loads((tmp_path / f"{quiet_step - 1:010d}.json").read_bytes())
    entry.update(close_ticks=previous["close_ticks"] + 1, traded_lots=0, postings=[])
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match=rf"no-trade step {quiet_step}"):
        summarize_journal(tmp_path, CONFIG)


def test_consecutive_quiet_days_keep_zero_returns(tmp_path: Path) -> None:
    write_journal(tmp_path)
    path = tmp_path / "0000000003.json"
    entry = json.loads(path.read_bytes())
    entry.update(close_ticks=10_500, traded_lots=0, postings=[])
    path.write_text(json.dumps(entry))
    metrics, daily = summarize_journal(tmp_path, CONFIG)
    assert [day["close_ticks"] for day in daily] == [10_500, 10_500]
    assert metrics["no_trade_share"] == 1
    assert metrics["annualized_realized_volatility"] == metrics["executed_shares_per_day"] == 0


def test_burn_in_price_change_needs_a_booked_fill(tmp_path: Path) -> None:
    write_journal(tmp_path)
    path = tmp_path / "0000000001.json"
    entry = json.loads(path.read_bytes())
    entry["postings"] = []
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="journal 1: traded lots differ"):
        summarize_journal(tmp_path, CONFIG)


def test_rejects_wrong_config_missing_steps_and_invalid_volume(tmp_path: Path) -> None:
    write_journal(tmp_path)
    with pytest.raises(ValueError, match="seed differs"):
        summarize_journal(tmp_path, {**CONFIG, "seed": 1001})
    (tmp_path / "0000000001.json").unlink()
    with pytest.raises(ValueError, match="journal missing 1 steps"):
        summarize_journal(tmp_path, CONFIG)
    write_journal(tmp_path, traded_lots=4)
    with pytest.raises(ValueError, match="traded lots differ"):
        summarize_journal(tmp_path, CONFIG)


@pytest.mark.parametrize(
    ("configured", "recorded"), [(0.0600000004, 0.06), (2.5e-9, 3e-9), (-2.5e-9, -3e-9)]
)
def test_funding_rate_matches_rust_at_ledger_precision(
    tmp_path: Path, configured: float, recorded: float
) -> None:
    write_journal(tmp_path, funding_rate=recorded)
    _, days = summarize_journal(tmp_path, {**CONFIG, "annual_funding_rate": configured})
    assert len(days) == 2


def test_rejects_a_different_funding_rate(tmp_path: Path) -> None:
    write_journal(tmp_path, funding_rate=0.060000001)
    with pytest.raises(ValueError, match="annual_funding_rate differs"):
        summarize_journal(tmp_path, {**CONFIG, "annual_funding_rate": 0.0600000004})


@pytest.mark.parametrize("hedge_orders", [False, True])
def test_protocol_row_uses_booked_fills_and_counts_actual_contracts(
    tmp_path: Path, synthetic_final_inputs, hedge_orders: bool
) -> None:
    config = {**CONFIG, "population": {"noise_traders": 2, "hedgers": 2}}
    run = Run(0, "bs", 5, config["seed"])
    write_journal(tmp_path)
    first = {"id": 1, "seller": 2, "size_shares": 2, "issued_at": 0, "expires_at": 2}
    second = {"id": 2, "seller": 3, "size_shares": 3, "issued_at": 1, "expires_at": 3}
    third = {"id": 3, "seller": 2, "size_shares": 2, "issued_at": 2, "expires_at": 4}

    def fill(buyer: int, seller: int, lots: int, price_ticks: int, fee: int) -> dict:
        return {
            "type": "fill",
            "lots": lots,
            "buyer": buyer,
            "seller": seller,
            "notional": cash(lots * price_ticks * 10_000),
            "fee_per_side": cash(fee),
        }

    def order(agent: int, opening: int, requested: int, submitted: int, filled: int) -> dict:
        return {
            "agent": agent,
            "opening_lots": opening,
            "closing_lots": opening + filled,
            "requested_lots": str(requested),
            "submitted_lots": str(submitted),
            "filled_lots": str(filled),
            "limit_hit": requested != submitted,
        }

    orders = {
        1: [order(2, 0, 20, 10, 10), order(3, 0, -20, -10, -10)],
        2: [order(2, 10, 4, 3, 2), order(3, -10, -3, -3, -2)],
        3: [order(2, 12, 3, 3, 3), order(3, -12, -8, 0, 0)],
    }
    for step in range(4):
        path = tmp_path / f"{step:010d}.json"
        entry = json.loads(path.read_bytes())
        if step == 0:
            entry["metadata"].update(population=config["population"], policy={"method": "bs"})
            entry["postings"] = [{"type": "call_issue", "contract": first}]
        elif step == 1:
            entry["traded_lots"] = 10
            entry["postings"] = [
                fill(2, 3, 10, 10_500, 4000),
                {"type": "call_issue", "contract": second},
            ]
        elif step == 2:
            entry.update(
                close_ticks=9_900,
                traded_lots=2,
                postings=[
                    fill(2, 3, 2, 9_900, 100),
                    {"type": "call_settlement", "contract": first},
                    {"type": "call_issue", "contract": third},
                ],
            )
        else:
            entry.update(
                traded_lots=4,
                postings=[
                    fill(2, 0, 3, 10_710, 70),
                    fill(0, 1, 1, 10_710, 0),
                    {"type": "call_settlement", "contract": second},
                ],
                terminal={
                    "observed_hedger_pnl": [
                        {"agent": 2, "pnl": cash(-70)},
                        {"agent": 3, "pnl": cash(20)},
                    ],
                    "lifetime_hedger_pnl": [
                        {"agent": 2, "pnl": cash(120)},
                        {"agent": 3, "pnl": cash(50)},
                    ],
                },
            )
        if hedge_orders and step:
            entry["hedge_orders"] = orders[step]
        path.write_text(json.dumps(entry))

    metrics, _ = summarize_journal(tmp_path, config, run=run)
    row = RunMetricsRow.from_dict(metrics)
    assert (row.policy, row.cost_bps, metrics["seed"], row.fixture_only) == ("bs", 5, "1000", True)
    assert row.executed_shares_per_day == pytest.approx(6 * 0.01 / 2)
    assert row.hedger_executed_shares_per_day == pytest.approx(7 * 0.01 / 2)
    assert row.total_commission_paid == pytest.approx(270 / 1e8)
    assert metrics["total_fees_observed"] == pytest.approx(340 / 1e8)
    assert row.net_pnl_observed == pytest.approx(-50 / 1e8)
    assert row.net_pnl_per_hedger == pytest.approx(-25 / 1e8)
    assert row.lifetime_net_pnl == pytest.approx(170 / 1e8)
    assert row.max_drawdown == pytest.approx(1 - 9_900 / 10_500)
    assert row.dollar_volume_per_day == pytest.approx((2 * 99 + 4 * 107.1) * 0.01 / 2)
    assert row.zero_booked_fee_share == pytest.approx(1 / 3)
    assert row.mean_open_calls_shares == pytest.approx((5 + 2) / 2)
    assert (row.complete_contracts_count, row.incomplete_contracts_excluded) == (1, 2)
    assert row.hedging_error_mean is row.hedging_error_rmse is row.hedging_error_tail_loss is None
    if hedge_orders:
        assert row.limit_hit_count == 2
        assert row.unfilled_hedge_demand_share == pytest.approx(2 / 9)
        path = tmp_path / "0000000002.json"
        original = path.read_text()
        entry = json.loads(original)
        entry["hedge_orders"][0].update(filled_lots="1", closing_lots=11)
        path.write_text(json.dumps(entry))
        with pytest.raises(ValueError, match="hedge order does not reconcile"):
            summarize_journal(tmp_path, config, run=run)
        del entry["hedge_orders"]
        path.write_text(json.dumps(entry))
        with pytest.raises(ValueError, match="inconsistent hedge order records"):
            summarize_journal(tmp_path, config, run=run)
        path.write_text(original)
    else:
        assert row.limit_hit_count is row.unfilled_hedge_demand_share is None
    assert (
        row.negative_equity_days is row.min_hedger_equity is None and row.equity_observed_days == 0
    )
    with pytest.raises(ValueError, match="fixture-only"):
        analyze_protocol_matrix([metrics], **synthetic_final_inputs)
    with pytest.raises(ValueError, match="fixture-only"):
        analyze_protocol_matrix([row], **synthetic_final_inputs)
    if not hedge_orders:
        with pytest.raises(ValueError, match="limit_hit_count"):
            RunMetricsRow.from_dict({**metrics, "fixture_only": False})
    with pytest.raises(ValueError, match="journal policy"):
        summarize_journal(tmp_path, config, run=Run(0, "dl", 5, 1000))
    opening = tmp_path / "0000000000.json"
    entry = json.loads(opening.read_bytes())
    entry["metadata"]["policy"] = {"method": "neural", "checkpoint_json": "one"}
    opening.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="journal checkpoint"):
        summarize_journal(tmp_path, config, run=Run(0, "dl", 5, 1000), model=b"two")
