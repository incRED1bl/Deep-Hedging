"""Отбор по результатам replay по §7.2 черновика исследовательского протокола.

AI assistance: OpenAI ChatGPT, 2026-11-28. Правила сверены с §7.2, формулы
и диагностика проверяются синтетическими тестами.
"""

import re
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from itertools import product
from math import exp, fsum, isfinite, log
from typing import Literal

from finmath.research_protocol import (
    BAND_WIDTHS,
    CHECKPOINTS,
    CRITERION,
    FEES_BPS,
    RISK_AVERSION,
    TIE_TOLERANCE,
    TRAINING_SEED,
    seed_range,
)

type Checkpoint = tuple[int, float, int]  # ширина, learning rate, эпоха
type Episode = tuple[int, str]  # market seed, ID эпизода в этом seed


@dataclass(frozen=True)
class ReplayResult:
    """Нормированный net P&L полного эпизода или зарегистрированная причина сбоя."""

    pnl_by_fee_bps: Mapping[int, Mapping[Episode, float]] = field(default_factory=dict)
    failure: str | None = None
    checkpoint_sha256: str | None = None


def _evaluate(
    result: ReplayResult | None,
    fees: tuple[int, ...],
    episodes: Set[Episode],
) -> dict:
    if result is None:
        return {"status": "unreported", "reason": "candidate result missing"}
    if result.failure:
        return {"status": "failed", "reason": result.failure}
    missing_fees = sorted(set(fees) - result.pnl_by_fee_bps.keys())
    unexpected_fees = sorted(result.pnl_by_fee_bps.keys() - set(fees))
    if missing_fees or unexpected_fees:
        return {
            "status": "failed",
            "reason": "commission grid mismatch",
            "missing_fee_bps": missing_fees,
            "unexpected_fee_bps": unexpected_fees,
        }

    risk_by_fee = {}
    errors_by_fee = {}
    for fee in fees:
        pnl = result.pnl_by_fee_bps[fee]
        missing = sorted(episodes - pnl.keys())
        unexpected = sorted(pnl.keys() - episodes)
        nonfinite = sorted(episode for episode, value in pnl.items() if not isfinite(value))
        if missing or unexpected or nonfinite:
            errors_by_fee[str(fee)] = {
                "missing_episodes": missing,
                "unexpected_episodes": unexpected,
                "nonfinite_episodes": nonfinite,
            }
            continue

        # Logsumexp со сдвигом в единицах P&L, до умножения на lambda.
        worst = min(pnl.values())
        scaled = fsum(exp(-RISK_AVERSION * (value - worst)) for value in pnl.values())
        risk_by_fee[str(fee)] = -worst + log(scaled / len(pnl)) / RISK_AVERSION

    if errors_by_fee:
        return {
            "status": "failed",
            "reason": "incomplete or nonfinite paired episodes",
            "errors_by_fee_bps": errors_by_fee,
        }
    return {
        "status": "eligible",
        "risk": fsum(value / len(fees) for value in risk_by_fee.values()),
        "risk_by_fee_bps": risk_by_fee,
    }


def _select(rows: list[dict]) -> dict | None:
    eligible = [row for row in rows if row["status"] == "eligible"]
    if not eligible:
        return None
    minimum = min(row["risk"] for row in eligible)
    # Порядок строк фиксирует приоритеты tie-break. Сравниваем с глобальным минимумом.
    winner = next(row for row in eligible if row["risk"] - minimum <= TIE_TOLERANCE)
    for row in eligible:
        if row is winner:
            row["decision"] = "selected"
        elif row["risk"] - minimum <= TIE_TOLERANCE:
            row["decision"] = "lost tie-break"
        else:
            row["decision"] = "higher risk"
    return winner


def select_replay(
    *,
    split: Literal["fixture", "validation"],
    episodes: Set[Episode],
    checkpoints: Mapping[Checkpoint, ReplayResult],
    bands: Mapping[tuple[int, float], ReplayResult],
) -> dict:
    """Возвращает аудит replay-отбора для указанного набора эпизодов."""

    seeds = {seed for seed, _ in episodes}
    if split == "fixture":
        bounds = seed_range("fixtures")
        if not seeds or not seeds.issubset(bounds):
            raise ValueError(
                f"expected nonempty fixture episodes with seeds {bounds.start}–{bounds.stop - 1}"
            )
    elif split == "validation":
        expected = set(seed_range("validation"))
        if seeds != expected:
            raise ValueError(
                f"validation seed mismatch: missing={sorted(expected - seeds)}, "
                f"unexpected={sorted(seeds - expected)}"
            )
    else:
        raise ValueError(f"unsupported replay split: {split}")
    unexpected_checkpoints = checkpoints.keys() - set(CHECKPOINTS)
    unexpected_bands = bands.keys() - set(product(FEES_BPS, BAND_WIDTHS))
    if unexpected_checkpoints or unexpected_bands:
        raise ValueError("candidate outside preregistered search grid")

    model_rows = []
    for width, rate, epoch in CHECKPOINTS:
        result = checkpoints.get((width, rate, epoch))
        checkpoint_sha256 = result.checkpoint_sha256 if result else None
        evaluation = _evaluate(result, FEES_BPS, episodes)
        if (
            split == "validation"
            and evaluation["status"] == "eligible"
            and (
                not isinstance(checkpoint_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256)
            )
        ):
            evaluation = {"status": "failed", "reason": "invalid or missing checkpoint SHA256"}
        model_rows.append(
            {
                "width": width,
                "learning_rate": rate,
                "epoch": epoch,
                "training_seed": TRAINING_SEED,
                "checkpoint_sha256": checkpoint_sha256,
                **evaluation,
            }
        )
    model = _select(model_rows)
    model_fields = (
        "width",
        "learning_rate",
        "epoch",
        "training_seed",
        "checkpoint_sha256",
        "risk",
    )

    band_rows = {}
    band_width_by_fee_bps = {}
    for fee in FEES_BPS:
        rows = [
            {"width": width, **_evaluate(bands.get((fee, width)), (fee,), episodes)}
            for width in BAND_WIDTHS
        ]
        band_rows[str(fee)] = rows
        winner = _select(rows)
        if winner is not None:
            band_width_by_fee_bps[str(fee)] = winner["width"]

    blockers = []
    if model is None:
        blockers.append("no eligible MLP checkpoint")
    if len(band_width_by_fee_bps) != len(FEES_BPS):
        blockers.append("no eligible band width for at least one fee")
    if any(
        row["status"] == "unreported" for rows in (model_rows, *band_rows.values()) for row in rows
    ):
        blockers.append("unreported candidates")
    return {
        "schema_version": 1,
        "split": split,
        "status": "blocked" if blockers else "selected",
        "criterion": CRITERION,
        "episode_count": len(episodes),
        f"{split}_seeds": sorted(seeds),
        "blockers": blockers,
        "model": {key: model[key] for key in model_fields} if model is not None else None,
        "band_width_by_fee_bps": band_width_by_fee_bps,
        "model_candidates": model_rows,
        "band_candidates_by_fee_bps": band_rows,
    }


def select_fixture(
    *,
    episodes: Set[Episode],
    checkpoints: Mapping[Checkpoint, ReplayResult],
    bands: Mapping[tuple[int, float], ReplayResult],
) -> dict:
    """Возвращает аудит отбора по синтетическим эпизодам."""

    return select_replay(split="fixture", episodes=episodes, checkpoints=checkpoints, bands=bands)
