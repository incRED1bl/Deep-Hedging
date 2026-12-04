"""Train and serialize the commission-conditional hedge on batched replay paths."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from finmath.mlp_checkpoint import FEATURES
from finmath.research_protocol import RISK_AVERSION, WIDTHS

from .replay import FEATURE_NAMES, ReplayConfig, ReplayEpisode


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


class HedgePolicy(nn.Module):
    def __init__(
        self,
        train: ReplayBatch,
        terms: ReplayConfig,
        commissions: Tensor,
        *,
        width: int = WIDTHS[0],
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
    model: HedgePolicy,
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


def training_risk(pnl: Tensor) -> Tensor:
    return mean_commission_risk(risk_by_commission(pnl))


def fit_batch(
    model: HedgePolicy,
    optimizer: torch.optim.Optimizer,
    batch: ReplayBatch,
    terms: ReplayConfig,
    commissions: Tensor,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = training_risk(normalized_pnl(model, batch, terms, commissions))
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    loss.backward()
    if any(
        parameter.grad is None or not parameter.grad.isfinite().all()
        for parameter in model.parameters()
    ):
        raise ValueError("missing or non-finite training gradient")
    optimizer.step()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
