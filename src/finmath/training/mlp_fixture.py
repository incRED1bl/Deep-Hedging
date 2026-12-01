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
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from finmath.data_release import sha256_file
from finmath.mlp_checkpoint import FEATURES, MlpCheckpoint

from .replay import (
    COMMISSION_GRID,
    FEATURE_NAMES,
    RISK_AVERSION,
    ReplayConfig,
    ReplayEpisode,
    entropic_risk,
    replay_episode,
)

SEED = 40_000
TRAIN_SEEDS = tuple(range(1000, 1064))
VALIDATION_SEEDS = tuple(range(1100, 1116))
HORIZON = 20
WIDTH = 32
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.001
TERMS = ReplayConfig(commission=0, size_shares=10, max_order_shares=3, max_position_shares=10)


@dataclass(frozen=True)
class ReplayBatch:
    spot: Tensor
    vol: Tensor
    strike: Tensor
    premium: Tensor

    @classmethod
    def from_episodes(
        cls, episodes: Sequence[ReplayEpisode], *, device: str | torch.device = "cpu"
    ) -> "ReplayBatch":
        return cls(
            torch.tensor(
                [episode.spot for episode in episodes], dtype=torch.float64, device=device
            ),
            torch.tensor(
                [episode.vol_observed for episode in episodes], dtype=torch.float64, device=device
            ),
            torch.tensor(
                [episode.strike for episode in episodes], dtype=torch.float64, device=device
            ),
            torch.tensor(
                [episode.premium_per_share for episode in episodes],
                dtype=torch.float64,
                device=device,
            ),
        )

    def select(self, indices: Tensor) -> "ReplayBatch":
        return ReplayBatch(
            self.spot[indices],
            self.vol[indices],
            self.strike[indices],
            self.premium[indices],
        )

    def feature_inputs(self, days_per_year: int, commissions: Tensor) -> tuple[Tensor, ...]:
        episodes, closes = self.spot.shape
        costs = len(commissions)
        shape = (costs, episodes, closes - 1)
        days = torch.arange(closes - 1, 0, -1, dtype=self.spot.dtype, device=self.spot.device)
        return (
            (self.spot[:, :-1] / self.strike[:, None]).log().expand(shape),
            (days / days_per_year).expand(shape),
            self.vol[:, :-1].expand(shape),
            commissions[:, None, None].expand(shape),
        )


class FixturePolicy(nn.Module):
    def __init__(
        self, train: ReplayBatch, terms: ReplayConfig, commissions: Tensor, *, width: int = WIDTH
    ) -> None:
        super().__init__()
        if FEATURES != FEATURE_NAMES:
            raise ValueError("checkpoint feature order differs from scalar replay")
        moneyness, years, vol, cost = train.feature_inputs(terms.days_per_year, commissions)
        # Position is endogenous. Keep its raw dimensionless scale and the sign convention.
        rows = torch.stack(
            (moneyness, years, vol, torch.zeros_like(vol), torch.zeros_like(vol), cost),
            dim=-1,
        ).reshape(-1, len(FEATURES))
        mean = rows.mean(dim=0)
        scale = rows.std(dim=0, correction=0)
        if not (mean.isfinite().all() and scale.isfinite().all()):
            raise ValueError("non-finite train normalization")
        self.register_buffer("mean", mean)
        self.register_buffer("scale", torch.where(scale == 0, 1, scale))
        self.layers = nn.ModuleList(
            (
                nn.Linear(len(FEATURES), width, dtype=torch.float64),
                nn.Linear(width, width, dtype=torch.float64),
                nn.Linear(width, 1, dtype=torch.float64),
            )
        )

    def forward(self, rows: Tensor) -> Tensor:
        normalized = (rows - self.mean) / self.scale
        hidden = self.layers[0](normalized).tanh()
        hidden = self.layers[1](hidden).tanh()
        return self.layers[2](hidden).squeeze(-1).sigmoid()

    def checkpoint(self) -> dict:
        return {
            "schema_version": 2,
            "normalization": {"mean": self.mean.cpu().tolist(), "scale": self.scale.cpu().tolist()},
            "layers": [
                {
                    "weights": layer.weight.detach().cpu().tolist(),
                    "bias": layer.bias.detach().cpu().tolist(),
                }
                for layer in self.layers
            ],
        }


def normalized_pnl(
    model: FixturePolicy,
    batch: ReplayBatch,
    terms: ReplayConfig,
    commissions: Tensor,
    *,
    fill_fractions: Tensor | None = None,
    opening_cash: float = 0.0,
    opening_position: float = 0.0,
) -> Tensor:
    """Differentiable short-call replay, one batched forward pass per decision."""
    moneyness, years, vol, cost = batch.feature_inputs(terms.days_per_year, commissions)
    costs, episodes, horizon = cost.shape
    position = batch.spot.new_full((costs, episodes), opening_position)
    cash = (opening_cash + batch.premium * terms.size_shares).expand_as(position)
    opening_equity = opening_cash + opening_position * batch.spot[:, 0]
    direction = torch.ones_like(position)
    for day in range(horizon):
        rows = torch.stack(
            (
                moneyness[..., day],
                years[..., day],
                vol[..., day],
                position / terms.size_shares,
                direction,
                cost[..., day],
            ),
            dim=-1,
        )
        target = (terms.size_shares * model(rows)).clamp(max=terms.max_position_shares)
        filled = (target - position).clamp(-terms.max_order_shares, terms.max_order_shares)
        if fill_fractions is not None:
            filled = filled * fill_fractions[..., day]
        notional = filled * batch.spot[:, day + 1]
        cash = cash - notional - notional.abs() * cost[..., day] + cash * terms.daily_funding_rate
        position = position + filled
    terminal = batch.spot[:, -1]
    payoff = (terminal - batch.strike).clamp_min(0) * terms.size_shares
    pnl = cash - payoff + position * terminal - opening_equity
    return pnl / (batch.spot[:, 0] * terms.size_shares)


def risk_by_commission(pnl: Tensor) -> Tensor:
    # A detached centering offset preserves the softmax gradient, including ties.
    worst = pnl.amin(dim=1, keepdim=True).detach()
    scaled_losses = -RISK_AVERSION * (pnl - worst)
    return (
        -worst.squeeze(1)
        + (torch.logsumexp(scaled_losses, dim=1) - math.log(pnl.shape[1])) / RISK_AVERSION
    )


def mean_commission_risk(risks: Tensor) -> Tensor:
    # Keep every term in [-1, 1] so reduction order cannot overflow the mean.
    # Detach the scale to preserve a uniform gradient, including ties.
    scale = risks.detach().abs().amax().clamp_min(1.0)
    return (risks / scale).mean() * scale


def _risk(pnl: Tensor) -> Tensor:
    return mean_commission_risk(risk_by_commission(pnl))


def fit_batch(
    model: FixturePolicy,
    optimizer: torch.optim.Optimizer,
    batch: ReplayBatch,
    terms: ReplayConfig,
    commissions: Tensor,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = _risk(normalized_pnl(model, batch, terms, commissions))
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    loss.backward()
    if any(
        parameter.grad is None or not parameter.grad.isfinite().all()
        for parameter in model.parameters()
    ):
        raise ValueError("missing or non-finite training gradient")
    optimizer.step()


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
    model: FixturePolicy,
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
        _risk(tensor),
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


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")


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
    model = FixturePolicy(train, TERMS, commissions).to(device)
    initial = tuple(parameter.detach().clone() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    epoch_metrics = []
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(TRAIN_SEEDS)).split(BATCH_SIZE):
            fit_batch(model, optimizer, train.select(indices.to(device)), TERMS, commissions)
        with torch.no_grad():
            epoch_metrics.append(
                {
                    "train_risk": float(_risk(normalized_pnl(model, train, TERMS, commissions))),
                    "validation_risk": float(
                        _risk(normalized_pnl(model, validation, TERMS, commissions))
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
    _write_json(checkpoint_path, payload)
    if MlpCheckpoint.load(checkpoint_path) != checkpoint:
        raise ValueError("reloaded checkpoint differs from exported weights")
    _write_json(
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
