"""Fit and verify a portable hedge checkpoint on synthetic fixture paths."""

# AI assistance: OpenAI ChatGPT, 2026-11-28 (MLP and fixture smoke implementation).

import argparse
import json
import math
import os
import platform
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

from finmath.data_release import sha256_file
from finmath.mlp_checkpoint import MlpCheckpoint

from . import core
from .core import (
    HedgePolicy,
    ReplayBatch,
    fit_batch,
    normalized_pnl,
    training_risk,
    write_json,
)
from .replay import (
    COMMISSION_GRID,
    RISK_AVERSION,
    ReplayConfig,
    ReplayEpisode,
    entropic_risk,
    replay_episode,
)

# Keep the fixture helpers importable for existing callers.
FixturePolicy = HedgePolicy
mean_commission_risk = core.mean_commission_risk
risk_by_commission = core.risk_by_commission
_risk = training_risk
_write_json = write_json

SEED = 40_000
TRAIN_SEEDS = tuple(range(1000, 1064))
VALIDATION_SEEDS = tuple(range(1100, 1116))
HORIZON = 20
WIDTH = 32
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.001
TERMS = ReplayConfig(commission=0, size_shares=10, max_order_shares=3, max_position_shares=10)


def _episode(seed: int) -> ReplayEpisode:
    rng = random.Random(seed)
    spot = [100.0]
    returns = [rng.gauss(0, 0.2 / math.sqrt(252)) for _ in range(20)]
    observed = [statistics.stdev(returns) * math.sqrt(252)]
    for _ in range(HORIZON):
        change = rng.gauss(-(0.2**2) / (2 * 252), 0.2 / math.sqrt(252))
        spot.append(spot[-1] * math.exp(change))
        returns.append(change)
        observed.append(statistics.stdev(returns[-20:]) * math.sqrt(252))
    # ATM Black–Scholes call, r=q=0, using only issue-time information.
    total_vol = observed[0] * math.sqrt(HORIZON / 252)
    premium = spot[0] * math.erf(total_vol / (2 * math.sqrt(2)))
    return ReplayEpisode(tuple(spot), tuple(observed), spot[0], premium)


def _verify(
    model: HedgePolicy,
    checkpoint: MlpCheckpoint,
    episodes: Sequence[ReplayEpisode],
    commissions: Tensor,
) -> dict:
    # Exercise no fill, partial fills, funding, opening position and both limits.
    terms = ReplayConfig(
        commission=0,
        size_shares=10,
        max_order_shares=1,
        max_position_shares=5,
        annual_funding_rate=0.02,
    )
    fractions = tuple((0.0, 0.5, 1.0)[day % 3] for day in range(HORIZON))
    rows: list[tuple[float, ...]] = []

    def policy(row: tuple[float, ...]) -> float:
        rows.append(row)
        return checkpoint.target_fractions([row])[0]

    scalar = {
        commission: [
            replay_episode(
                episode,
                ReplayConfig(**(asdict(terms) | {"commission": commission})),
                policy,
                opening_cash=-20,
                opening_position=2,
                fill_fractions=fractions,
            ).normalized_pnl
            for episode in episodes
        ]
        for commission in COMMISSION_GRID
    }
    tensor = normalized_pnl(
        model,
        ReplayBatch.from_episodes(episodes, device=commissions.device),
        terms,
        commissions,
        opening_cash=-20,
        opening_position=2,
        fill_fractions=commissions.new_tensor(fractions),
    )
    expected_pnl = commissions.new_tensor(list(scalar.values()))
    torch.testing.assert_close(tensor, expected_pnl, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        training_risk(tensor),
        commissions.new_tensor(entropic_risk(scalar)),
        atol=1e-12,
        rtol=0,
    )
    targets = checkpoint.target_fractions(rows)
    torch.testing.assert_close(
        model(commissions.new_tensor(rows)),
        commissions.new_tensor(targets),
        atol=1e-12,
        rtol=0,
    )
    if not all(0 <= target <= 1 for target in targets):
        raise ValueError("checkpoint target outside [0, 1]")
    return {
        "max_pnl_difference": float((tensor - expected_pnl).abs().max()),
        "control": {
            "commission": COMMISSION_GRID[2],
            "opening_shares": 2,
            "first_fill_fraction": fractions[0],
            "first_requested_shares": 10 * targets[2 * len(episodes) * HORIZON],
            "first_filled_shares": 0,
            "normalized_pnl": scalar[COMMISSION_GRID[2]][0],
        },
    }


def run_fixture(output: Path, *, device: str = "cpu") -> None:
    if device not in ("cpu", "cuda"):
        raise ValueError("fixture device must be cpu or cuda")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise ValueError("CUDA fixture requested but no CUDA device is available")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = ReplayBatch.from_episodes([_episode(seed) for seed in TRAIN_SEEDS], device=device)
    validation_episodes = [_episode(seed) for seed in VALIDATION_SEEDS]
    validation = ReplayBatch.from_episodes(validation_episodes, device=device)
    commissions = torch.tensor(COMMISSION_GRID, dtype=torch.float64, device=device)
    model = HedgePolicy(train, TERMS, commissions, width=WIDTH).to(device)
    initial = tuple(parameter.detach().clone() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    epoch_metrics = []
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(TRAIN_SEEDS)).split(BATCH_SIZE):
            fit_batch(model, optimizer, train.select(indices.to(device)), TERMS, commissions)
        with torch.no_grad():
            epoch_metrics.append(
                {
                    "train_risk": float(
                        training_risk(normalized_pnl(model, train, TERMS, commissions))
                    ),
                    "validation_risk": float(
                        training_risk(normalized_pnl(model, validation, TERMS, commissions))
                    ),
                }
            )
    if all(
        torch.equal(before, after)
        for before, after in zip(initial, model.parameters(), strict=True)
    ):
        raise ValueError("Adam failed to update model weights")

    payload = model.checkpoint()
    checkpoint = MlpCheckpoint.loads(json.dumps(payload, allow_nan=False))
    with torch.no_grad():
        checks = _verify(model, checkpoint, validation_episodes, commissions)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / "checkpoint.json"
    write_json(checkpoint_path, payload)
    if MlpCheckpoint.load(checkpoint_path) != checkpoint:
        raise ValueError("reloaded checkpoint differs from exported weights")
    write_json(
        output / "run.json",
        {
            "purpose": "synthetic_fixture",
            "seed": SEED,
            "train_seeds": list(map(str, TRAIN_SEEDS)),
            "validation_seeds": list(map(str, VALIDATION_SEEDS)),
            "config": {
                "horizon": HORIZON,
                "width": WIDTH,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "batch_episodes_per_commission": BATCH_SIZE,
                "commissions": COMMISSION_GRID,
                "risk_aversion": RISK_AVERSION,
                "replay_terms": asdict(TERMS),
                "optimizer": "Adam",
                "adam_defaults": optimizer.defaults,
            },
            "runtime": {
                "python": platform.python_version(),
                "pytorch": torch.__version__,
                "cuda": torch.version.cuda if device == "cuda" else None,
                "device": str(next(model.parameters()).device),
            },
            "metrics": epoch_metrics,
            "checks": checks,
            "checkpoint_sha256": sha256_file(checkpoint_path),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for checkpoint.json and run.json")
    run_fixture(parser.parse_args().output)
