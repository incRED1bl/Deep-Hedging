"""Train the conditional hedge on a pinned train/validation release."""

# AI assistance: OpenAI Codex. Checked against protocol §7.2 and scalar replay.

import argparse
import json
import math
import os
import platform
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from finmath.data_release import ReplayPaths, sha256_file
from finmath.finance import european_call, funding_to_continuous_rate
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training_input import load_training_release

from .mlp_fixture import (
    SEED,
    FixturePolicy,
    ReplayBatch,
    _write_json,
    fit_batch,
    normalized_pnl,
    risk_by_commission,
    run_fixture,
)
from .replay import COMMISSION_GRID, RISK_AVERSION, ReplayConfig
from .tracking import offline_tracking

BATCH_SIZE = 256
FEES_BPS = tuple(round(rate * 10_000) for rate in COMMISSION_GRID)
WIDTHS = (32, 64)
LEARNING_RATES = (0.0003, 0.001)
CHECKPOINT_EPOCHS = tuple(range(5, 101, 5))
REPLAY_HORIZON = 20
VALIDATION_SEEDS = frozenset(range(30_000, 30_050))


def _batch(paths: ReplayPaths, terms: ReplayConfig, device: torch.device) -> ReplayBatch:
    rate = funding_to_continuous_rate(terms.annual_funding_rate, terms.days_per_year)
    years = paths.horizon / terms.days_per_year
    premiums = [
        european_call(float(spot), float(strike), years, float(vol), rate).price
        for spot, strike, vol in zip(
            paths.spot[:, 0], paths.strike, paths.vol_observed[:, 0], strict=True
        )
    ]
    return ReplayBatch(
        torch.tensor(paths.spot.astype(np.float64, copy=False), device=device),
        torch.tensor(paths.vol_observed.astype(np.float64, copy=False), device=device),
        torch.tensor(paths.strike.astype(np.float64, copy=False), device=device),
        torch.tensor(premiums, dtype=torch.float64, device=device),
    )


@torch.no_grad()
def _evaluate(
    model: FixturePolicy, batch: ReplayBatch, terms: ReplayConfig, commissions: torch.Tensor
) -> torch.Tensor:
    indices = torch.arange(len(batch.spot), device=batch.spot.device)
    pnl = torch.cat(
        [
            normalized_pnl(model, batch.select(chunk), terms, commissions)
            for chunk in indices.split(BATCH_SIZE)
        ],
        dim=1,
    )
    if not pnl.isfinite().all():
        raise ValueError("non-finite evaluation P&L")
    return pnl


def run_training(
    release: Path,
    pin: Path,
    output: Path,
    *,
    source_commit: str,
    kernel: str,
    kernel_version: int | None = None,
    run_id: str | None = None,
    width: int = 32,
    learning_rate: float = 0.001,
    epochs: int = 100,
    device: str = "auto",
    tracking: bool = False,
) -> None:
    if type(width) is not int or width not in WIDTHS or learning_rate not in LEARNING_RATES:
        raise ValueError("width and learning rate must be in the checkpoint grid")
    if type(epochs) is not int or epochs not in CHECKPOINT_EPOCHS:
        raise ValueError("epochs must be a multiple of 5 in [5, 100]")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source commit must be a full Git SHA")
    if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", kernel):
        raise ValueError("kernel must be a Kaggle owner/slug")
    if kernel_version is not None and (type(kernel_version) is not int or kernel_version <= 0):
        raise ValueError("kernel version must be a positive integer")
    if run_id is not None and not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run ID must be a UUID hex string")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")

    data = load_training_release(release, pin)
    if data.train.horizon != REPLAY_HORIZON:
        raise ValueError("protocol §7.2 requires a 20-day hedge episode")
    if any(not 20_000 <= int(seed) < 30_000 for seed in data.train.episode_seed):
        raise ValueError("train seeds must be in [20000, 29999]")
    if set(map(int, data.validation.episode_seed)) != VALIDATION_SEEDS:
        raise ValueError("validation must contain all 50 seeds in [30000, 30049]")
    dataset_pin = json.loads(pin.read_bytes()) if tracking else {}
    if device != "cpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        cuda_available = torch.cuda.is_available()
        if device == "cuda" and not cuda_available:
            raise ValueError("CUDA was requested but is unavailable")
        if device == "auto":
            device = "cuda" if cuda_available else "cpu"
    target_device = torch.device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    shuffle = torch.Generator(device="cpu").manual_seed(SEED)

    terms = ReplayConfig(**data.replay_config)
    train = _batch(data.train, terms, target_device)
    validation = _batch(data.validation, terms, target_device)
    commissions = torch.tensor(COMMISSION_GRID, dtype=torch.float64, device=target_device)
    model = FixturePolicy(train, terms, commissions, width=width).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    metadata = {
        "purpose": "train_validation",
        "source_commit": source_commit,
        "kaggle": {"kernel": kernel, "kernel_version": kernel_version},
        "run_id": run_id,
        "dataset_manifest_sha256": sha256_file(release / "manifest.json"),
        "seed": SEED,
        "train_seeds": [str(seed) for seed in data.train.episode_seed],
        "validation_seeds": [str(seed) for seed in data.validation.episode_seed],
        "config": {
            "horizon": data.train.horizon,
            "width": width,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_episodes_per_commission": BATCH_SIZE,
            "shuffle_seed": SEED,
            "commissions": COMMISSION_GRID,
            "risk_aversion": RISK_AVERSION,
            "replay_terms": asdict(terms),
            "normalization_split": "train",
            "optimizer": "Adam",
            "adam_defaults": optimizer.defaults,
        },
        "runtime": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda if target_device.type == "cuda" else None,
            "device": str(target_device),
            "device_name": (
                torch.cuda.get_device_name(target_device)
                if target_device.type == "cuda"
                else platform.machine()
            ),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    metrics = []
    checkpoints = []
    with offline_tracking(
        output,
        enabled=tracking,
        width=width,
        dataset=dataset_pin.get("dataset"),
        release_id=dataset_pin.get("release_id"),
        release_version=dataset_pin.get("dataset_version"),
        dataset_manifest_sha256=metadata["dataset_manifest_sha256"],
        source_commit=source_commit,
        staged_run_id=run_id,
        seed=SEED,
        epochs=epochs,
        learning_rate=learning_rate,
        fee_bps=FEES_BPS,
    ) as tracker:
        for epoch in range(1, epochs + 1):
            for indices in torch.randperm(len(train.spot), generator=shuffle).split(BATCH_SIZE):
                fit_batch(
                    model, optimizer, train.select(indices.to(target_device)), terms, commissions
                )
            train_risk = float(
                risk_by_commission(_evaluate(model, train, terms, commissions)).mean()
            )
            validation_pnl = _evaluate(model, validation, terms, commissions)
            validation_by_fee = risk_by_commission(validation_pnl)
            if not math.isfinite(train_risk) or not validation_by_fee.isfinite().all():
                raise ValueError("non-finite evaluation risk")
            validation_risk = dict(zip(FEES_BPS, validation_by_fee.cpu().tolist(), strict=True))
            metrics.append(
                {
                    "epoch": epoch,
                    "train_risk": train_risk,
                    "validation_risk": float(validation_by_fee.mean()),
                    "validation_risk_by_fee_bps": validation_risk,
                }
            )
            tracker.log_epoch(
                epoch=epoch, train_loss=train_risk, validation_risk_by_fee_bps=validation_risk
            )
            if epoch in CHECKPOINT_EPOCHS:
                directory = output / f"epoch-{epoch:03d}"
                directory.mkdir()
                checkpoint_path = directory / "checkpoint.json"
                _write_json(checkpoint_path, model.checkpoint())
                MlpCheckpoint.load(checkpoint_path)
                checkpoint_sha256 = sha256_file(checkpoint_path)
                _write_json(
                    directory / "run.json",
                    metadata
                    | {
                        "checkpoint_epoch": epoch,
                        "checkpoint_sha256": checkpoint_sha256,
                        "metrics": metrics,
                    },
                )
                _write_json(
                    directory / "validation-pnl.json",
                    {
                        "schema_version": 1,
                        "split": "validation",
                        "checkpoint_sha256": checkpoint_sha256,
                        "episodes": [
                            {
                                "seed": seed,
                                "episode_id": "0",
                                "normalized_pnl_by_fee_bps": dict(
                                    zip(FEES_BPS, values, strict=True)
                                ),
                            }
                            for seed, values in zip(
                                metadata["validation_seeds"],
                                validation_pnl.T.cpu().tolist(),
                                strict=True,
                            )
                        ],
                    },
                )
                checkpoints.append(
                    {"epoch": epoch, "path": directory.name, "sha256": checkpoint_sha256}
                )
                tracker.log_checkpoint(sha256=checkpoint_sha256, epoch=epoch)
    _write_json(
        output / "training-summary.json",
        metadata
        | {
            "checkpoints": checkpoints,
            "metrics": metrics,
            "wandb_run": str(tracker.run_file.resolve().relative_to(output.resolve()))
            if tracker.run_file
            else None,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="run the synthetic CPU smoke")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--pin", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--kernel")
    parser.add_argument("--kernel-version", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--learning-rate", type=float, choices=LEARNING_RATES)
    parser.add_argument("--epochs", type=int, choices=CHECKPOINT_EPOCHS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        if args.wandb_offline or any(
            value is not None
            for name, value in vars(args).items()
            if name not in ("fixture", "output", "wandb_offline")
        ):
            parser.error("--fixture accepts only --output")
        run_fixture(args.output)
        return
    if not all((args.release, args.pin, args.source_commit, args.kernel)):
        parser.error("training requires --release, --pin, --source-commit and --kernel")
    run_training(
        args.release,
        args.pin,
        args.output,
        source_commit=args.source_commit,
        kernel=args.kernel,
        kernel_version=args.kernel_version,
        run_id=args.run_id,
        width=args.width or 32,
        learning_rate=args.learning_rate or 0.001,
        epochs=args.epochs or 100,
        device=args.device or "auto",
        tracking=args.wandb_offline,
    )


if __name__ == "__main__":
    main()
