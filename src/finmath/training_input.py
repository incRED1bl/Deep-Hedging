"""Preflight a pinned, read-only Kaggle mount for training on fixed paths.

AI assistance: OpenAI ChatGPT. Verified with staged synthetic releases.
"""

import argparse
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TypedDict

from finmath.data_release import ReplayPaths, _verify_release, parse_finite_json
from finmath.research_protocol import PROTOCOL

# Research verification always uses the packaged protocol, independently of the packager input.
REPLAY_SEED_RANGES = {
    split: tuple(PROTOCOL["seed_ranges_inclusive"][split]) for split in ("train", "validation")
}
_RATE_SCALE = 1_000_000_000


class ReplayConfigFields(TypedDict):
    commission: float
    size_shares: int
    days_per_year: int
    annual_funding_rate: float
    max_order_shares: float
    max_position_shares: float


class InstrumentFields(TypedDict):
    cash_decimal_places: int
    tick_value_per_share: int
    lot_size_micros: int


@dataclass(frozen=True)
class TrainingRelease:
    train: ReplayPaths
    validation: ReplayPaths
    replay_config: ReplayConfigFields
    instrument: InstrumentFields


def _integer(field: str, value: object, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{field} must be an integer in [{lower}, {upper}]")
    return value


def _round_half_away_from_zero(value: float) -> int:
    numerator, denominator = value.as_integer_ratio()
    quotient, remainder = divmod(abs(numerator), denominator)
    return (quotient + (2 * remainder >= denominator)) * (-1 if numerator < 0 else 1)


def _rate(field: str, value: object) -> tuple[float, int]:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} must be a finite rate in the supported range")
    scaled = float(value) * _RATE_SCALE
    if not isfinite(scaled):
        raise ValueError(f"{field} must be a finite rate in the supported range")
    units = _round_half_away_from_zero(scaled)
    if not -(2**63) <= units < 2**63:
        raise ValueError(f"{field} must be a finite rate in the supported range")
    return float(value), units


def load_training_release(
    directory: Path, pin: Path, *, allow_fixture: bool = True
) -> TrainingRelease:
    """Verify before exposing arrays, then map the Rust v1 config to replay units."""
    paths = _verify_release(directory, pin, load_replay=True, allow_fixture=allow_fixture)
    for split, (lower, upper) in REPLAY_SEED_RANGES.items():
        seeds = paths[split].episode_seed
        if ((seeds < lower) | (seeds > upper)).any():
            raise ValueError(f"{split}: seed outside protocol range [{lower}, {upper}]")
    train, validation = paths["train"], paths["validation"]
    config_path = directory / "simulation-config.json"
    config = parse_finite_json(config_path.read_bytes(), source=config_path.name)
    if not isinstance(config, dict):
        raise ValueError("simulation-config.json must contain a JSON object")
    _integer("schema_version", config["schema_version"], 1, 1)
    call = config["call"]
    limits = config["limits"]
    instrument = config["instrument"]
    u32_max = 2**32 - 1
    horizon = _integer("call.maturity_days", call["maturity_days"], 1, u32_max)
    if horizon != train.horizon:
        raise ValueError("call.maturity_days differs from the replay path horizon")
    size_shares = _integer("call.size_shares", call["size_shares"], 1, u32_max)
    days_per_year = _integer("trading_days_per_year", config["trading_days_per_year"], 1, u32_max)
    commission, _ = _rate("one_way_commission", config["one_way_commission"])
    funding, funding_units = _rate("annual_funding_rate", config["annual_funding_rate"])
    if commission < 0 or _RATE_SCALE * days_per_year + funding_units <= 0:
        raise ValueError("commission must be nonnegative and the daily funding factor positive")

    lot_size = _integer("instrument.lot_size_micros", instrument["lot_size_micros"], 1, u32_max)
    decimal_places = _integer(
        "instrument.cash_decimal_places", instrument["cash_decimal_places"], 0, 9
    )
    tick_value = _integer(
        "instrument.tick_value_per_share", instrument["tick_value_per_share"], 1, 2**63 - 1
    )
    tick_size = tick_value / 10**decimal_places
    _verify_tick_grid("train", train, tick_size)
    _verify_tick_grid("validation", validation, tick_size)
    max_order = _integer("limits.max_order_lots", limits["max_order_lots"], 1, 2**64 - 1)
    max_position = _integer(
        "limits.max_abs_position_lots", limits["max_abs_position_lots"], 1, 2**63 - 1
    )
    return TrainingRelease(
        train=train,
        validation=validation,
        replay_config={
            "commission": commission,
            "size_shares": size_shares,
            "days_per_year": days_per_year,
            "annual_funding_rate": funding,
            "max_order_shares": max_order * lot_size / 1_000_000,
            "max_position_shares": max_position * lot_size / 1_000_000,
        },
        instrument={
            "cash_decimal_places": decimal_places,
            "tick_value_per_share": tick_value,
            "lot_size_micros": lot_size,
        },
    )


def _verify_tick_grid(split: str, paths: ReplayPaths, tick_size: float) -> None:
    import numpy as np

    # Match replay._grid_units so a successful preflight can feed booked replay.
    eps = np.finfo(np.float64).eps
    for name, values in (("spot", paths.spot), ("strike", paths.strike)):
        with np.errstate(over="ignore", invalid="ignore"):
            ticks = values / tick_size
            nearest = np.rint(ticks)
            on_grid = np.zeros(values.shape, dtype=bool)
            for offset in (-1.0, 0.0, 1.0):
                candidate = nearest + offset
                reconstructed = candidate * tick_size
                tolerance = np.minimum(
                    0.25 * tick_size,
                    np.maximum(
                        1e-7 * tick_size,
                        4.0 * eps * np.maximum(np.abs(values), np.abs(reconstructed)),
                    ),
                )
                on_grid |= (
                    np.isfinite(ticks)
                    & np.isfinite(reconstructed)
                    & (candidate > 0)
                    & (np.abs(values - reconstructed) <= tolerance)
                )
        if not on_grid.all():
            raise ValueError(f"{split}-paths.npz: {name} must be on the configured tick grid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("pin", type=Path)
    args = parser.parse_args()
    try:
        release = load_training_release(args.directory, args.pin)
    except (KeyError, AttributeError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Training preflight failed: {error}\n")
    print(
        f"Verified replay inputs: train={len(release.train.episode_seed)}, "
        f"validation={len(release.validation.episode_seed)}, horizon={release.train.horizon}"
    )


if __name__ == "__main__":
    main()
