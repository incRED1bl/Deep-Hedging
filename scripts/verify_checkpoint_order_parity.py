"""Generate or verify the shared Rust checkpoint oracle with CPython 3.12.

Run `uv run --locked python scripts/verify_checkpoint_order_parity.py` from the repository root.
Pass --write to regenerate the checked-in JSON.
"""

import argparse
import json
import sys
from copy import deepcopy
from math import isclose
from pathlib import Path

from finmath.finance import Instrument
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.replay import ReplayConfig, ReplayEpisode, replay_booked_episode

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "crates/market-sim/tests/fixtures/checkpoint-order-parity.json"
)


def checkpoint(weights, *, bias=0.0, direction_mean=0.0, direction_scale=1.0, output_weight=1.0):
    return {
        "schema_version": 2,
        "normalization": {
            "mean": [0, 0, 0, 0, direction_mean, 0],
            "scale": [1, 1, 1, 1, direction_scale, 1],
        },
        "layers": [
            {"weights": [weights], "bias": [bias]},
            {"weights": [[1]], "bias": [0]},
            {"weights": [[output_weight]], "bias": [0]},
        ],
    }


def raw_json(model):
    return json.dumps(model, allow_nan=False, separators=(",", ":"))


def row(volatility, held_lots=0, *, exposure=2, moneyness=1, remaining=1, fee=0):
    return {
        "moneyness": moneyness,
        "remaining": remaining,
        "volatility": volatility,
        "held_lots": held_lots,
        "exposure": exposure,
        "fee": fee,
    }


def record(model, lot_micros, observation, scenario):
    lot_size = lot_micros / 1_000_000
    terms = scenario["instrument"]
    close_ticks = terms["initial_close_ticks"]
    cash_scale = 10 ** terms["cash_decimal_places"]
    tick_size = terms["tick_value_per_share"] / cash_scale
    spot = close_ticks * tick_size
    strike = spot / observation["moneyness"]
    instrument = Instrument(
        lot_size_micros=lot_micros,
        tick_value_per_share=terms["tick_value_per_share"],
        cash_decimal_places=terms["cash_decimal_places"],
    )
    closes = observation["remaining"] + 1
    episode = ReplayEpisode((spot,) * closes, (observation["volatility"],) * closes, strike, 0)
    config = ReplayConfig(
        commission=observation["fee"],
        size_shares=observation["exposure"],
        days_per_year=scenario["trading_days_per_year"],
        max_order_shares=scenario["limits"]["max_order_lots"] * lot_size,
        max_position_shares=scenario["limits"]["max_abs_position_lots"] * lot_size,
    )
    fractions = []

    def policy(features):
        fraction = model.target_fractions([features])[0]
        fractions.append(fraction)
        return fraction

    account, _ = replay_booked_episode(
        episode,
        config,
        policy,
        instrument,
        opening_lots=observation["held_lots"],
        # Isolate the first submitted order through a full fill. Settlement
        # leaves the stock lots available for the position difference below.
        fill_fractions=(1.0,) + (0.0,) * (closes - 2),
    )
    order_lots = account.net_lots - observation["held_lots"]
    # With zero starting cash, premium and funding, only the first fill,
    # commission and terminal settlement can affect the booked cash.
    signed_notional = instrument.stock_value(close_ticks, order_lots)
    strike_ticks = round(strike / tick_size)
    payoff = (
        max(0, close_ticks - strike_ticks) * instrument.tick_value_per_share * config.size_shares
    )
    expected_cash = (
        -signed_notional - instrument.fee(abs(signed_notional), config.commission) - payoff
    )
    if account.cash_units != expected_cash:
        raise ValueError(f"Python replay did not book the order at close tick {close_ticks}")
    return {
        **observation,
        "expected_shares": config.size_shares * fractions[0],
        "expected_order_lots": order_lots,
    }


def generate():
    parse_boundary = checkpoint(
        [0, 0, 0, 0, 1, 0], direction_mean=0.9999999999999999, direction_scale=1e-6
    )
    bias_boundary = checkpoint([0, 0, -5, 0, 2.3, 0], bias=0.2)
    cancellation = checkpoint([0, 0, 2e16, 2, -1e16, 0], output_weight=4)
    invalid_normalization = deepcopy(bias_boundary)
    invalid_normalization["normalization"] = [[0] * 6, [1] * 6]
    invalid_layer = deepcopy(bias_boundary)
    layer = bias_boundary["layers"][0]
    invalid_layer["layers"][0] = [layer["weights"], layer["bias"]]
    return {
        "cases": [
            {
                "name": "round_trip_direction_mean",
                "model": raw_json(parse_boundary),
                "lot_micros": 1_000_000,
                "rows": [row(0.5)],
            },
            {
                "name": "bias_after_products",
                "model": raw_json(bias_boundary),
                "lot_micros": 1_000_000,
                "rows": [
                    row(0.5),
                    row(0.25, moneyness=2, remaining=2, fee=0.001),
                    row(0.75, 2),
                    row(0.25, 1),
                ],
            },
            {
                "name": "compensated_products",
                "model": raw_json(cancellation),
                "lot_micros": 500_000,
                "rows": [row(0.5, 4, exposure=4)],
            },
        ],
        "invalid_models": [
            {"name": "positional_normalization", "model": raw_json(invalid_normalization)},
            {"name": "positional_dense_layer", "model": raw_json(invalid_layer)},
        ],
    }


def evaluate(fixture):
    scenario = json.loads(FIXTURE.with_name("simulation-config.json").read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        model = MlpCheckpoint.loads(case["model"].encode())
        case["rows"] = [record(model, case["lot_micros"], item, scenario) for item in case["rows"]]
    for case in fixture["invalid_models"]:
        try:
            MlpCheckpoint.loads(case["model"].encode())
        except ValueError:
            continue
        raise ValueError(f"Python unexpectedly accepted {case['name']}")
    return fixture


def verify(fixture):
    inputs = deepcopy(fixture)
    for case in inputs["cases"]:
        for item in case["rows"]:
            del item["expected_shares"]
            del item["expected_order_lots"]
    if inputs != generate():
        raise SystemExit(
            "Checked-in cases, observations or checkpoint bytes differ from the generator."
        )

    actual = evaluate(deepcopy(fixture))
    for expected_case, actual_case in zip(fixture["cases"], actual["cases"], strict=True):
        rows = zip(expected_case["rows"], actual_case["rows"], strict=True)
        for row_index, (expected, observed) in enumerate(rows):
            # Allow small platform libm differences in tanh. Order lots must match exactly.
            if (
                not isclose(
                    observed["expected_shares"],
                    expected["expected_shares"],
                    rel_tol=0,
                    abs_tol=1e-14,
                )
                or observed["expected_order_lots"] != expected["expected_order_lots"]
            ):
                raise SystemExit(
                    f"Python result differs for {expected_case['name']} row {row_index}: "
                    f"expected {expected['expected_shares']!r} shares and "
                    f"{expected['expected_order_lots']} lots, "
                    f"got {observed['expected_shares']!r} shares and "
                    f"{observed['expected_order_lots']} lots."
                )


def main():
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use CPython 3.12 to match the checkpoint runtime.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the checked-in fixture")
    args = parser.parse_args()
    if args.write:
        fixture = evaluate(generate())
        FIXTURE.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    else:
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        verify(fixture)
    for case in fixture["cases"]:
        for item in case["rows"]:
            print(
                f"{case['name']}: {item['expected_shares']!r} shares, "
                f"{item['expected_order_lots']:+d} lots"
            )
    for case in fixture["invalid_models"]:
        print(f"{case['name']}: rejected")


if __name__ == "__main__":
    main()
