"""Verify the production training contract without importing Torch."""

# AI assistance: OpenAI Codex. Checked on staged protocol-sized synthetic inputs.

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from finmath.data_release import ReplayPaths, parse_finite_json
from finmath.finance import funded_european_call
from finmath.research_protocol import (
    BATCH_SIZE,
    CHECKPOINT_EPOCHS,
    CHECKPOINT_INTERVAL,
    DAYS_PER_YEAR,
    LEARNING_RATES,
    MAX_EPOCHS,
    REPLAY_HORIZON,
    TRAINING_SEED,
    WIDTHS,
    seed_range,
)
from finmath.training_input import TrainingRelease, load_training_release

from .replay import COMMISSION_GRID, RISK_AVERSION, ReplayConfig, ReplayEpisode

SEED = TRAINING_SEED
TRAIN_SEEDS = frozenset(seed_range("train"))
VALIDATION_SEEDS = frozenset(seed_range("validation"))


class DatasetPin(TypedDict):
    dataset: str
    dataset_version: int
    release_id: str
    manifest_sha256: str
    generator_commit: str


@dataclass(frozen=True)
class VerifiedTrainingRelease:
    data: TrainingRelease
    pin: DatasetPin
    terms: ReplayConfig
    train_premiums: tuple[float, ...]
    validation_premiums: tuple[float, ...]

    def validation_episodes(self) -> dict[tuple[int, str], ReplayEpisode]:
        paths = self.data.validation
        return {
            (int(seed), "0"): ReplayEpisode(
                tuple(map(float, spot)), tuple(map(float, vol)), float(strike), premium
            )
            for seed, spot, vol, strike, premium in zip(
                paths.episode_seed,
                paths.spot,
                paths.vol_observed,
                paths.strike,
                self.validation_premiums,
                strict=True,
            )
        }


def validate_training_config(
    *,
    seed: int,
    width: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    risk_aversion: float,
    commissions: Sequence[float],
) -> None:
    """Check one candidate against protocol §7.2."""
    if type(seed) is not int or seed != SEED:
        raise ValueError(f"training seed must be {SEED}")
    if type(width) is not int or width not in WIDTHS:
        raise ValueError(f"width must be one of {WIDTHS}")
    if type(learning_rate) not in (int, float) or learning_rate not in LEARNING_RATES:
        raise ValueError(f"learning rate must be one of {LEARNING_RATES}")
    if type(epochs) is not int or epochs not in CHECKPOINT_EPOCHS:
        raise ValueError(
            f"epochs must be a multiple of {CHECKPOINT_INTERVAL} "
            f"in [{CHECKPOINT_INTERVAL}, {MAX_EPOCHS}]"
        )
    if type(batch_size) is not int or batch_size != BATCH_SIZE:
        raise ValueError(f"batch_size must be {BATCH_SIZE} episodes per commission")
    if type(risk_aversion) not in (int, float) or risk_aversion != RISK_AVERSION:
        raise ValueError(f"risk_aversion must be {RISK_AVERSION:g}")
    if (
        not isinstance(commissions, (tuple, list))
        or any(type(fee) not in (int, float) for fee in commissions)
        or tuple(commissions) != COMMISSION_GRID
    ):
        raise ValueError(f"commissions must be the protocol grid {COMMISSION_GRID}")


def validate_recorded_training_config(config: dict, seed: int) -> None:
    """Check the trainer's recorded settings against the protocol v1 submission recipe."""
    validate_training_config(
        seed=seed,
        width=config.get("width"),
        learning_rate=config.get("learning_rate"),
        epochs=config.get("epochs"),
        batch_size=config.get("batch_episodes_per_commission"),
        risk_aversion=config.get("risk_aversion"),
        commissions=config.get("commissions"),
    )
    for field, expected in {
        "horizon": REPLAY_HORIZON,
        "shuffle_seed": seed,
        "normalization_split": "train",
        "optimizer": "Adam",
        "fill_model": "continuous_lot_full_fill_next_close",
    }.items():
        value = config.get(field)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"{field} differs from the training recipe")

    adam = config.get("adam_defaults")
    if (
        not isinstance(adam, dict)
        or adam.get("lr") != config["learning_rate"]
        or adam.get("betas") != [0.9, 0.999]
        or adam.get("eps") != 1e-8
        or type(adam.get("weight_decay")) not in (int, float)
        or adam["weight_decay"] != 0
        or adam.get("decoupled_weight_decay", False) is not False
        or adam.get("foreach") is not None
        or adam.get("fused") is not None
        or any(
            adam.get(flag) is not False
            for flag in ("amsgrad", "maximize", "capturable", "differentiable")
        )
    ):
        raise ValueError("Adam defaults differ from the training recipe")


def validate_dataset_pin(value: object) -> DatasetPin:
    """Read the Kaggle dataset identity independently of machine-local pin fields."""
    if not isinstance(value, dict):
        raise ValueError("dataset pin must be a JSON object")
    dataset = value.get("dataset")
    version = value.get("dataset_version")
    release_id = value.get("release_id")
    manifest = value.get("manifest_sha256")
    commit = value.get("generator_commit")
    if not isinstance(dataset, str) or not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", dataset):
        raise ValueError("dataset pin requires a Kaggle owner/slug")
    if type(version) is not int or version < 1:
        raise ValueError("dataset pin requires a positive integer dataset_version")
    if not isinstance(release_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", release_id
    ):
        raise ValueError("dataset pin requires a valid release_id")
    if not isinstance(manifest, str) or not re.fullmatch(r"[a-f0-9]{64}", manifest):
        raise ValueError("dataset pin requires a lowercase manifest SHA256")
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("dataset pin requires a full generator commit SHA")
    return {
        "dataset": dataset,
        "dataset_version": version,
        "release_id": release_id,
        "manifest_sha256": manifest,
        "generator_commit": commit,
    }


def _issue_premiums(paths: ReplayPaths, terms: ReplayConfig) -> tuple[float, ...]:
    return tuple(
        funded_european_call(
            float(spot),
            float(strike),
            paths.horizon,
            float(vol),
            terms.annual_funding_rate,
            terms.days_per_year,
        ).price
        for spot, strike, vol in zip(
            paths.spot[:, 0], paths.strike, paths.vol_observed[:, 0], strict=True
        )
    )


def _validate_replay_features(split: str, paths: ReplayPaths, terms: ReplayConfig) -> None:
    import numpy as np

    opening_spot = paths.spot[:, 0]
    mismatches = np.flatnonzero(paths.strike != opening_spot)
    if mismatches.size:
        row = mismatches[0]
        raise ValueError(
            f"{split}: seed {paths.episode_seed[row]}: strike {paths.strike[row]} "
            f"must equal opening spot {opening_spot[row]}"
        )

    # These are the derived quantities the policy and normalized P&L use.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        moneyness = np.log(paths.spot[:, :-1] / paths.strike[:, None])
        issue_notional = opening_spot * terms.size_shares
    if not (
        np.isfinite(moneyness).all()
        and np.isfinite(issue_notional).all()
        and (issue_notional > 0).all()
    ):
        raise ValueError(f"{split}: replay moneyness or issuance notional exceeds float64 range")


def preflight_training_release(
    release: Path,
    pin: Path,
    *,
    expected_dataset: str | None = None,
    expected_version: int | None = None,
) -> VerifiedTrainingRelease:
    """Verify the #21 release and issue premiums before constructing model state."""
    if pin.resolve().is_relative_to(release.resolve()):
        raise ValueError("dataset pin must be separate from the release directory")
    pin_bytes = pin.read_bytes()
    dataset_pin = validate_dataset_pin(parse_finite_json(pin_bytes, source=pin.name))
    if expected_dataset is not None and dataset_pin["dataset"] != expected_dataset:
        raise ValueError("dataset pin owner/slug differs from the configured dataset")
    if expected_version is not None and dataset_pin["dataset_version"] != expected_version:
        raise ValueError("dataset pin version differs from the configured dataset version")

    try:
        data = load_training_release(release, pin, allow_fixture=False)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"invalid training release structure: {error}") from error
    if pin.read_bytes() != pin_bytes:
        raise ValueError("dataset pin changed during verification")
    terms = ReplayConfig(**data.replay_config)
    if data.train.horizon != REPLAY_HORIZON or terms.days_per_year != DAYS_PER_YEAR:
        raise ValueError(
            f"protocol requires a {REPLAY_HORIZON}-day episode and {DAYS_PER_YEAR} days/year"
        )
    if terms.annual_funding_rate != 0:
        raise ValueError(
            f"protocol requires annual_funding_rate to be zero, got {terms.annual_funding_rate}"
        )
    splits = (("train", data.train), ("validation", data.validation))
    for split, paths in splits:
        expected = seed_range(split)
        if set(map(int, paths.episode_seed)) != set(expected):
            raise ValueError(
                f"{split} must contain all {len(expected)} seeds "
                f"in [{expected.start}, {expected.stop - 1}]"
            )
    for split, paths in splits:
        _validate_replay_features(split, paths, terms)
    return VerifiedTrainingRelease(
        data,
        dataset_pin,
        terms,
        _issue_premiums(data.train, terms),
        _issue_premiums(data.validation, terms),
    )


def validate_runtime_pins(
    *,
    python: str | None,
    pytorch: str | None,
    numpy: str | None,
    cuda: str | None,
    require_cuda: bool,
) -> None:
    """Check the format of exact runtime pins during preparation and startup."""
    for name, value, pattern in (
        ("Python", python, r"3\.(?:12|13)\.[0-9]+"),
        ("PyTorch", pytorch, r"[0-9]+\.[0-9]+\.[0-9]+(?:\+[a-zA-Z0-9._-]+)?"),
        ("NumPy", numpy, r"[0-9]+\.[0-9]+\.[0-9]+"),
        ("CUDA", cuda, r"[0-9]+\.[0-9]+"),
    ):
        if (value is not None or require_cuda) and (
            not isinstance(value, str) or not re.fullmatch(pattern, value)
        ):
            raise ValueError(f"{name} requires an exact runtime version pin")
