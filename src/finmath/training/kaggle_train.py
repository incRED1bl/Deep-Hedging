"""Train the conditional hedge on a pinned train/validation release."""

# AI assistance: OpenAI Codex. Checked against protocol §7.2 and scalar replay.

import argparse
import json
import math
import os
import platform
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from finmath.data_release import ReplayPaths, sha256_file
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.research_protocol import FEES_BPS, MAX_EPOCHS

from .core import (
    HedgePolicy,
    ReplayBatch,
    fit_batch,
    mean_commission_risk,
    normalized_pnl,
    risk_by_commission,
    write_json,
)
from .preflight import (
    BATCH_SIZE,
    CHECKPOINT_EPOCHS,
    LEARNING_RATES,
    SEED,
    WIDTHS,
    preflight_training_release,
    validate_runtime_pins,
    validate_training_config,
)
from .replay import COMMISSION_GRID, RISK_AVERSION, ReplayConfig
from .tracking import offline_tracking

DEVICES = ("auto", "cpu", "cuda")


def _batch(paths: ReplayPaths, premiums: tuple[float, ...], device: torch.device) -> ReplayBatch:
    return ReplayBatch(
        torch.tensor(paths.spot.astype(np.float64, copy=False), device=device),
        torch.tensor(paths.vol_observed.astype(np.float64, copy=False), device=device),
        torch.tensor(paths.strike.astype(np.float64, copy=False), device=device),
        torch.tensor(premiums, dtype=torch.float64, device=device),
    )


def _runtime(
    device: str,
    *,
    expected_python: str | None,
    expected_torch: str | None,
    expected_numpy: str | None,
    expected_cuda: str | None,
) -> tuple[torch.device, dict]:
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    if device != "cpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        cuda_available = torch.cuda.is_available()
        if device == "cuda" and not cuda_available:
            raise ValueError("CUDA was requested but is unavailable in this PyTorch runtime")
        if device == "auto":
            device = "cuda" if cuda_available else "cpu"
    target = torch.device(device)
    validate_runtime_pins(
        python=expected_python,
        pytorch=expected_torch,
        numpy=expected_numpy,
        cuda=expected_cuda,
        require_cuda=device == "cuda",
    )
    if device == "cpu" and expected_cuda is not None:
        raise ValueError("a CUDA runtime pin requires a CUDA device")
    actual = {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "numpy": str(np.__version__),
        "cuda": torch.version.cuda if device == "cuda" else None,
    }
    expected = {
        "python": expected_python,
        "pytorch": expected_torch,
        "numpy": expected_numpy,
        "cuda": expected_cuda,
    }
    for key, version in expected.items():
        if version is not None and actual[key] != version:
            raise ValueError(f"runtime {key} mismatch: expected {version}, found {actual[key]}")
    return target, actual | {
        "device": str(target),
        "device_name": torch.cuda.get_device_name(target)
        if device == "cuda"
        else platform.machine(),
        "expected": expected,
    }


@torch.no_grad()
def _evaluate(
    model: HedgePolicy, batch: ReplayBatch, terms: ReplayConfig, commissions: torch.Tensor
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
    run_id: str | None = None,
    width: int = WIDTHS[0],
    learning_rate: float = LEARNING_RATES[-1],
    epochs: int = MAX_EPOCHS,
    device: str = "auto",
    tracking: bool = False,
    seed: int = SEED,
    batch_size: int = BATCH_SIZE,
    risk_aversion: float = RISK_AVERSION,
    commissions: Sequence[float] = COMMISSION_GRID,
    expected_dataset: str | None = None,
    expected_version: int | None = None,
    expected_python: str | None = None,
    expected_torch: str | None = None,
    expected_numpy: str | None = None,
    expected_cuda: str | None = None,
) -> None:
    validate_training_config(
        seed=seed,
        width=width,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        risk_aversion=risk_aversion,
        commissions=commissions,
    )
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source commit must be a full Git SHA")
    if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", kernel):
        raise ValueError("kernel must be a Kaggle owner/slug")
    if run_id is not None and not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run ID must be a UUID hex string")
    if output.exists():
        raise FileExistsError(f"training output already exists: {output}")

    target_device, runtime = _runtime(
        device,
        expected_python=expected_python,
        expected_torch=expected_torch,
        expected_numpy=expected_numpy,
        expected_cuda=expected_cuda,
    )
    verified = preflight_training_release(
        release, pin, expected_dataset=expected_dataset, expected_version=expected_version
    )
    data, dataset_pin, terms = verified.data, verified.pin, verified.terms
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    shuffle = torch.Generator(device="cpu").manual_seed(seed)

    train = _batch(data.train, verified.train_premiums, target_device)
    validation = _batch(data.validation, verified.validation_premiums, target_device)
    commission_tensor = torch.tensor(commissions, dtype=torch.float64, device=target_device)
    model = HedgePolicy(train, terms, commission_tensor, width=width).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    metadata = {
        "purpose": "train_validation",
        "source_commit": source_commit,
        "kaggle": {"kernel": kernel, "kernel_version": None},
        "run_id": run_id,
        "dataset_manifest_sha256": dataset_pin["manifest_sha256"],
        "dataset_pin": dataset_pin,
        "seed": seed,
        "train_seeds": [str(seed) for seed in data.train.episode_seed],
        "validation_seeds": [str(seed) for seed in data.validation.episode_seed],
        "config": {
            "horizon": data.train.horizon,
            "width": width,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_episodes_per_commission": batch_size,
            "shuffle_seed": seed,
            "commissions": commissions,
            "risk_aversion": risk_aversion,
            "replay_terms": asdict(terms),
            "replay_instrument": data.instrument,
            "fill_model": "continuous_lot_full_fill_next_close",
            "normalization_split": "train",
            "optimizer": "Adam",
            "adam_defaults": optimizer.defaults,
        },
        "runtime": runtime,
    }
    output.mkdir(parents=True, exist_ok=False)
    metrics = []
    checkpoints = []
    with (
        offline_tracking(
            output,
            enabled=tracking,
            width=width,
            dataset=dataset_pin["dataset"],
            release_id=dataset_pin["release_id"],
            release_version=dataset_pin["dataset_version"],
            dataset_manifest_sha256=metadata["dataset_manifest_sha256"],
            source_commit=source_commit,
            staged_run_id=run_id,
            seed=seed,
            epochs=epochs,
            learning_rate=learning_rate,
            fee_bps=FEES_BPS,
        ) as tracker,
        (output / "epochs.jsonl").open("x", encoding="utf-8") as epoch_log,
    ):
        for epoch in range(1, epochs + 1):
            for indices in torch.randperm(len(train.spot), generator=shuffle).split(batch_size):
                fit_batch(
                    model,
                    optimizer,
                    train.select(indices.to(target_device)),
                    terms,
                    commission_tensor,
                )
            train_risk = float(
                mean_commission_risk(
                    risk_by_commission(_evaluate(model, train, terms, commission_tensor))
                )
            )
            validation_pnl = _evaluate(model, validation, terms, commission_tensor)
            validation_by_fee = risk_by_commission(validation_pnl)
            if not math.isfinite(train_risk) or not validation_by_fee.isfinite().all():
                raise ValueError("non-finite evaluation risk")
            validation_risk = dict(zip(FEES_BPS, validation_by_fee.cpu().tolist(), strict=True))
            mean_validation_risk = float(mean_commission_risk(validation_by_fee))
            print(
                f"Epoch {epoch}/{epochs} | train risk {train_risk:.8g} | "
                f"validation risk {mean_validation_risk:.8g}",
                flush=True,
            )
            metric = {
                "epoch": epoch,
                "train_risk": train_risk,
                "validation_risk": mean_validation_risk,
                "validation_risk_by_fee_bps": validation_risk,
            }
            metrics.append(metric)
            epoch_log.write(json.dumps(metric, sort_keys=True, allow_nan=False) + "\n")
            epoch_log.flush()
            tracker.log_epoch(
                epoch=epoch, train_loss=train_risk, validation_risk_by_fee_bps=validation_risk
            )
            if epoch in CHECKPOINT_EPOCHS:
                directory = output / f"epoch-{epoch:03d}"
                directory.mkdir()
                checkpoint_path = directory / "checkpoint.json"
                write_json(checkpoint_path, model.checkpoint())
                MlpCheckpoint.load(checkpoint_path)
                checkpoint_sha256 = sha256_file(checkpoint_path)
                write_json(
                    directory / "run.json",
                    metadata
                    | {
                        "checkpoint_epoch": epoch,
                        "checkpoint_sha256": checkpoint_sha256,
                        "metrics": metrics,
                    },
                )
                write_json(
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
    write_json(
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
    parser.add_argument("--run-id")
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--learning-rate", type=float, choices=LEARNING_RATES)
    parser.add_argument("--epochs", type=int, choices=CHECKPOINT_EPOCHS)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--risk-aversion", type=float)
    parser.add_argument("--commissions", type=float, nargs=len(COMMISSION_GRID))
    parser.add_argument("--expected-dataset")
    parser.add_argument("--expected-version", type=int)
    parser.add_argument("--expected-python")
    parser.add_argument("--expected-torch")
    parser.add_argument("--expected-numpy")
    parser.add_argument("--expected-cuda")
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        if args.wandb_offline or any(
            value is not None
            for name, value in vars(args).items()
            if name not in ("fixture", "output", "wandb_offline")
        ):
            parser.error("--fixture accepts only --output")
        from .mlp_fixture import run_fixture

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
        run_id=args.run_id,
        width=args.width or WIDTHS[0],
        learning_rate=args.learning_rate or LEARNING_RATES[-1],
        epochs=args.epochs or MAX_EPOCHS,
        device=args.device or "auto",
        tracking=args.wandb_offline,
        seed=SEED if args.seed is None else args.seed,
        batch_size=BATCH_SIZE if args.batch_size is None else args.batch_size,
        risk_aversion=RISK_AVERSION if args.risk_aversion is None else args.risk_aversion,
        commissions=COMMISSION_GRID if args.commissions is None else args.commissions,
        expected_dataset=args.expected_dataset,
        expected_version=args.expected_version,
        expected_python=args.expected_python,
        expected_torch=args.expected_torch,
        expected_numpy=args.expected_numpy,
        expected_cuda=args.expected_cuda,
    )


if __name__ == "__main__":
    main()
