"""Pinned synthetic paths shared by the trainer artifact and registry tests."""

import json
from functools import cache
from pathlib import Path

import pytest

from finmath.data_release import sha256_file
from finmath.finance import funded_european_call
from finmath.kaggle_package import stage_release
from finmath.training.preflight import TRAIN_SEEDS, VALIDATION_SEEDS
from finmath.training.replay import ReplayConfig, ReplayEpisode, replay_episode

ROOT = Path(__file__).resolve().parents[1]
TERMS = ReplayConfig(
    commission=0.001,
    size_shares=10,
    annual_funding_rate=0.02,
    max_order_shares=0.3,
    max_position_shares=0.5,
)


def fixture_spots(seed):
    return (100.0, 103.0) + (105.0 + seed % 2,) * 19


@cache
def constant_policy_pnl(terms, spots, fraction):
    premium = funded_european_call(
        spots[0], 100.0, 20, 0.2, terms.annual_funding_rate, terms.days_per_year
    ).price
    episode = ReplayEpisode(spots, (0.2,) * 21, 100.0, premium)
    return replay_episode(episode, terms, lambda _: fraction).normalized_pnl


def write_synthetic_calibration(scenario: Path) -> None:
    config_sha256 = sha256_file(scenario)
    candidate = {"candidate": "base", "config_sha256": config_sha256}
    reference_sha256 = "a" * 64
    evidence = {
        "selection": {
            "selected": candidate["candidate"],
            "selected_config_sha256": config_sha256,
            "reference_sha256": reference_sha256,
            "scores": [candidate],
        },
        "holdout": candidate | {"reference_sha256": reference_sha256},
    }
    scenario.with_name("calibration.json").write_text(json.dumps(evidence), encoding="utf-8")


def _synthetic_release(tmp_path, *, terms=TERMS, fixture=False):
    np = pytest.importorskip("numpy")
    source = tmp_path / "release-inputs"
    source.mkdir()
    (source / "DATA_CARD.md").write_text("# Synthetic fixture\n", encoding="utf-8")
    config_path = ROOT / "crates/market-sim/tests/fixtures/simulation-config.json"
    config = json.loads(config_path.read_bytes())
    config["call"]["size_shares"] = terms.size_shares
    config["annual_funding_rate"] = terms.annual_funding_rate
    config["instrument"]["lot_size_micros"] = 100_000
    config["limits"] = {"max_order_lots": 3, "max_abs_position_lots": 5}
    scenario = source / "simulation-config.json"
    scenario.write_text(json.dumps(config), encoding="utf-8")
    if fixture:
        (source / "calibration.json").write_text(
            '{"status":"uncalibrated_fixture"}', encoding="utf-8"
        )
    else:
        write_synthetic_calibration(scenario)
    for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
        ordered = tuple(sorted(seeds, reverse=name == "validation"))
        (source / f"{name}-seeds.json").write_text(json.dumps(list(map(str, ordered))))
        np.savez(
            source / f"{name}-paths.npz",
            episode_seed=np.asarray(ordered, dtype=np.uint64),
            spot=np.array([fixture_spots(seed) for seed in ordered]),
            vol_observed=np.full((len(seeds), 21), 0.2, dtype=np.float64),
            strike=np.full(len(seeds), 100.0, dtype=np.float64),
        )
    release = tmp_path / "release"
    pin = stage_release(
        source,
        release,
        dataset="example-owner/example-release",
        title="Synthetic fixture",
        mode="exogenous_pretrain",
        fixture=fixture,
        created_at="2026-11-27T21:00:00Z",
        commit="a" * 40,
        lockfile=ROOT / "uv.lock",
        protocol=ROOT / "research/protocol-v1.json",
    )
    (release / "dataset-metadata.json").unlink()
    pin_path = tmp_path / "artifact-pin.json"
    pin_path.write_text(json.dumps(pin | {"dataset_version": 3}), encoding="utf-8")
    return release, pin_path, config["instrument"]
