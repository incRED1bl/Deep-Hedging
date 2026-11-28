# Adapted from DL_HW's WandBWriter and writer config (Timur Toktamysov).
# Source: https://github.com/incRED1bl/DL_HW/tree/33a4966e646aad67fc3dc934a0f18a7424d83f11
# AI assistance: OpenAI Codex, 2026-11-28 (offline hedging adaptation).
"""Opt-in local W&B tracking for the hedging trainer."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol


class _Run(Protocol):
    def log(self, data: dict[str, int | float | str]) -> None: ...


class OfflineTracker:
    """Record aggregate epoch metrics and checkpoint identifiers."""

    def __init__(self, run: _Run | None = None) -> None:
        self._run = run
        self.run_file: Path | None = None

    def log_epoch(
        self,
        *,
        epoch: int,
        train_loss: float,
        validation_risk_by_fee_bps: Mapping[int, float],
    ) -> None:
        if self._run is None:
            return
        metrics: dict[str, int | float | str] = {"epoch": epoch, "train/loss": train_loss}
        for fee, risk in sorted(validation_risk_by_fee_bps.items()):
            metrics[f"validation/risk_{fee}bps"] = risk
        self._run.log(metrics)

    def log_checkpoint(self, *, sha256: str, epoch: int) -> None:
        if self._run is None:
            return
        if re.fullmatch(r"[a-f0-9]{64}", sha256) is None:
            raise ValueError("checkpoint SHA-256 must be 64 lowercase hexadecimal digits")
        self._run.log({"epoch": epoch, "checkpoint/sha256": sha256})


@contextmanager
def offline_tracking(
    output_dir: Path,
    *,
    enabled: bool = False,
    seed: int,
    epochs: int,
    learning_rate: float,
    fee_bps: Sequence[int],
) -> Iterator[OfflineTracker]:
    """Open an offline-only run under an existing training output directory."""
    if not enabled:
        yield OfflineTracker()
        return

    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        raise RuntimeError("offline W&B tracking requires the 'tracking' dependency group") from exc

    with wandb.init(
        project="finmath-abm",
        job_type="hedging-training",
        mode="offline",
        dir=output_dir,
        save_code=False,
        config={
            "seed": seed,
            "epochs": epochs,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "fee_bps": list(fee_bps),
        },
        settings=wandb.Settings(
            console="off",
            disable_code=True,
            disable_git=True,
            disable_job_creation=True,
            host="finmath-offline",
            x_disable_machine_info=True,
            x_disable_meta=True,
            x_disable_stats=True,
            x_save_requirements=False,
        ),
    ) as run:
        run.define_metric("epoch")
        run.define_metric("train/loss", step_metric="epoch")
        run.define_metric("validation/*", step_metric="epoch")
        tracker = OfflineTracker(run)
        yield tracker

    run_file = Path(run.settings.sync_file)
    if not run_file.is_file() or run_file.stat().st_size == 0:
        raise RuntimeError("W&B did not create the offline run file")
    tracker.run_file = run_file
