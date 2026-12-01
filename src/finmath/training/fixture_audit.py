"""Reproduce the fixture checkpoint's train normalization and validation replay after export."""

import argparse
import json
import math
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from finmath.data_release import sha256_file
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.validation_selection import FEES_BPS, ReplayResult, select_fixture

from .mlp_fixture import (
    BATCH_SIZE,
    EPOCHS,
    HORIZON,
    LEARNING_RATE,
    SEED,
    TERMS,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    WIDTH,
    _episode,
)
from .replay import COMMISSION_GRID, RISK_AVERSION, features, replay_episode


def audit_fixture(directory: Path) -> dict:
    run = json.loads((directory / "run.json").read_bytes())
    path = directory / "checkpoint.json"
    digest = sha256_file(path)
    config = run["config"]
    candidate = (config["width"], config["learning_rate"], config["epochs"])
    if (
        run["purpose"] != "synthetic_fixture"
        or run["seed"] != SEED
        or candidate != (WIDTH, LEARNING_RATE, EPOCHS)
        or config["horizon"] != HORIZON
        or config["optimizer"] != "Adam"
        or config["adam_defaults"]["lr"] != LEARNING_RATE
        or config["batch_episodes_per_commission"] != BATCH_SIZE
        or config["replay_terms"] != asdict(TERMS)
        or config["risk_aversion"] != RISK_AVERSION
        or len(run["metrics"]) != EPOCHS
        or not all(
            math.isfinite(epoch[key])
            for epoch in run["metrics"]
            for key in ("train_risk", "validation_risk")
        )
        or tuple(config["commissions"]) != COMMISSION_GRID
        or run["train_seeds"] != list(map(str, TRAIN_SEEDS))
        or run["validation_seeds"] != list(map(str, VALIDATION_SEEDS))
        or run["checkpoint_sha256"] != digest
    ):
        raise ValueError("fixture identity, splits, configuration or checkpoint digest mismatch")
    model = MlpCheckpoint.load(path)
    if model.width != WIDTH:
        raise ValueError("exported checkpoint width differs from the fixture configuration")

    # The endogenous position and hedge direction retain their raw scales in the trainer.
    train_rows = []
    for seed in TRAIN_SEEDS:
        episode = _episode(seed)
        for day in range(HORIZON):
            for fee in COMMISSION_GRID:
                row = features(
                    episode.spot[day],
                    episode.strike,
                    HORIZON - day,
                    TERMS.days_per_year,
                    episode.vol_observed[day],
                    0,
                    TERMS.size_shares,
                    fee,
                )
                train_rows.append((*row[:3], 0.0, 0.0, fee))
    for column, mean, scale in zip(
        zip(*train_rows, strict=True), model.mean, model.scale, strict=True
    ):
        if not math.isclose(
            mean, statistics.fmean(column), rel_tol=0.0, abs_tol=1e-14
        ) or not math.isclose(scale, statistics.pstdev(column) or 1.0, rel_tol=0.0, abs_tol=1e-14):
            raise ValueError("exported normalization differs from train-only fixture statistics")

    episodes = {(seed, "0"): _episode(seed) for seed in VALIDATION_SEEDS}
    pnls = {}
    for fee, commission in zip(FEES_BPS, COMMISSION_GRID, strict=True):
        terms = replace(TERMS, commission=commission)
        pnls[fee] = {}
        for key, episode in episodes.items():
            result = replay_episode(episode, terms, lambda row: model.target_fractions([row])[0])
            if any(
                not 0 <= step.target_shares <= min(terms.size_shares, terms.max_position_shares)
                or abs(step.filled_shares) > terms.max_order_shares
                or abs(step.position_shares) > terms.max_position_shares
                for step in result.steps
            ):
                raise ValueError("exported policy exceeded fixture execution limits")
            pnls[fee][key] = result.normalized_pnl
    report = select_fixture(
        episodes=set(episodes),
        checkpoints={candidate: ReplayResult(pnls, checkpoint_sha256=digest)},
        bands={},
    )
    if not math.isclose(
        report["model"]["risk"], run["metrics"][-1]["validation_risk"], rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("reloaded checkpoint does not reproduce the in-training validation risk")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_fixture(args.directory), allow_nan=False, indent=2))
