"""Verify a versioned Kaggle result and prepare the validation-selected export.

AI assistance: OpenAI ChatGPT. See the static artifact and inference tests.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from finmath.data_release import parse_finite_json
from finmath.freeze_fixture import (
    FEE_KEYS,
    FEES_BPS,
    SHA256,
    VALIDATION_SEEDS,
    normalization_sha256,
    verify_validation_selection,
)
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.preflight import (
    CHECKPOINT_EPOCHS,
    DAYS_PER_YEAR,
    REPLAY_HORIZON,
    TRAIN_SEEDS,
)
from finmath.validation_selection import ReplayResult, _evaluate

PROVENANCE_NAME = "provenance.json"
RECEIPT_NAME = "submission.json"
SUMMARY_NAME = "training-summary.json"
EPOCH_LOG_NAME = "epochs.jsonl"
RISK_TOLERANCE = 1e-10
TRAIN_SEED_STRINGS = frozenset(map(str, TRAIN_SEEDS))


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _object(data: bytes, source: str) -> dict:
    value = parse_finite_json(data, source=source)
    if not isinstance(value, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _risk_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=RISK_TOLERANCE, abs_tol=RISK_TOLERANCE)


@dataclass(frozen=True)
class VerifiedCheckpoint:
    """A portable checkpoint and its evaluation from a confirmed training result."""

    checkpoint: bytes
    run: dict
    validation: bytes
    validation_risks: dict

    @property
    def sha256(self) -> str:
        return self.run["checkpoint_sha256"]


@dataclass(frozen=True)
class VerifiedTrainingResult:
    """Metadata validated against the original external submission receipt."""

    receipt: dict
    provenance: bytes
    checkpoints: dict[int, VerifiedCheckpoint]

    @property
    def epochs(self) -> tuple[int, ...]:
        return tuple(self.checkpoints)


def _verify_inventory(directory: Path, expected_files: set[str]) -> None:
    parents = {
        parent.as_posix()
        for name in expected_files
        for parent in PurePosixPath(name).parents
        if parent != PurePosixPath(".")
    }
    names = set()
    for path in directory.rglob("*"):
        name = path.relative_to(directory).as_posix()
        if path.is_symlink() or (path.is_dir() and name not in parents):
            raise ValueError(f"unexpected result entry: {name}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"expected a regular result file: {name}")
        names.add(name)
    if names != expected_files:
        raise ValueError("the result directory differs from the verified file inventory")


def _runtime_matches(runtime: dict, expected: dict) -> bool:
    expected = {("pytorch" if key == "torch" else key): value for key, value in expected.items()}
    return (
        runtime.get("device") == "cuda"
        and isinstance(runtime.get("device_name"), str)
        and bool(runtime["device_name"].strip())
        and runtime.get("expected") == expected
        and all(runtime.get(key) == value for key, value in expected.items())
    )


def _verify_metadata(metadata: dict, identity: dict) -> None:
    config = metadata["config"]
    release = identity["release"]
    expected_config = {
        **{key: identity[key] for key in ("width", "epochs", "learning_rate")},
        "horizon": REPLAY_HORIZON,
        "batch_episodes_per_commission": identity["batch_size"],
        "shuffle_seed": identity["seed"],
        "commissions": identity["commissions"],
        "risk_aversion": identity["risk_aversion"],
        "normalization_split": "train",
        "optimizer": "Adam",
        "fill_model": "continuous_lot_full_fill_next_close",
    }
    if (
        metadata.get("purpose") != "train_validation"
        or metadata.get("source_commit") != identity["source_commit"]
        or metadata.get("run_id") != identity["run_id"]
        or metadata.get("kaggle") != {"kernel": identity["kernel"], "kernel_version": None}
        or metadata.get("dataset_manifest_sha256") != release["manifest_sha256"]
        or metadata.get("dataset_pin") != release
        or metadata.get("seed") != identity["seed"]
        or any(config.get(key) != value for key, value in expected_config.items())
        or not _runtime_matches(metadata["runtime"], identity["runtime"])
    ):
        raise ValueError("training metadata differs from the confirmed submission and protocol")

    train = metadata["train_seeds"]
    validation = metadata["validation_seeds"]
    if (
        not isinstance(train, list)
        or len(train) != len(TRAIN_SEED_STRINGS)
        or set(train) != TRAIN_SEED_STRINGS
        or not isinstance(validation, list)
        or len(validation) != len(VALIDATION_SEEDS)
        or set(validation) != set(map(str, VALIDATION_SEEDS))
    ):
        raise ValueError("training metadata must cover every protocol train and validation seed")

    terms = config["replay_terms"]
    instrument = config["replay_instrument"]
    adam = config["adam_defaults"]
    if (
        any(
            type(terms.get(key)) is not int or terms[key] <= 0
            for key in ("size_shares", "days_per_year")
        )
        or terms["days_per_year"] != DAYS_PER_YEAR
        or not all(
            _finite(terms.get(key))
            for key in (
                "commission",
                "annual_funding_rate",
                "max_order_shares",
                "max_position_shares",
            )
        )
        or terms["commission"] < 0
        or terms["annual_funding_rate"] <= -terms["days_per_year"]
        or min(terms["max_order_shares"], terms["max_position_shares"]) <= 0
        or any(
            type(instrument.get(key)) is not int or not low <= instrument[key] <= high
            for key, low, high in (
                ("cash_decimal_places", 0, 9),
                ("tick_value_per_share", 1, 2**63 - 1),
                ("lot_size_micros", 1, 2**32 - 1),
            )
        )
        or adam.get("lr") != identity["learning_rate"]
        or adam.get("betas") != [0.9, 0.999]
        or adam.get("eps") != 1e-8
        or adam.get("weight_decay") != 0
        or any(
            adam.get(flag) is not False
            for flag in ("amsgrad", "maximize", "capturable", "differentiable")
        )
    ):
        raise ValueError("missing or invalid replay terms, instrument or Adam metadata")


def _verify_metrics(metrics: list, epochs: int) -> None:
    if not isinstance(metrics, list) or len(metrics) != epochs:
        raise ValueError("training summary is missing per-epoch metrics")
    for epoch, metric in enumerate(metrics, start=1):
        risks = metric.get("validation_risk_by_fee_bps")
        if (
            type(metric.get("epoch")) is not int
            or metric["epoch"] != epoch
            or not _finite(metric.get("train_risk"))
            or not _finite(metric.get("validation_risk"))
            or not isinstance(risks, dict)
            or risks.keys() != set(FEE_KEYS)
            or not all(map(_finite, risks.values()))
            or not _risk_close(
                metric["validation_risk"],
                math.fsum(risks[fee] / len(FEES_BPS) for fee in FEE_KEYS),
            )
        ):
            raise ValueError(f"invalid or incomplete metrics for epoch {epoch}")


def _validation_risks(payload: dict, run: dict) -> dict:
    episodes = payload.get("episodes")
    seeds = run["validation_seeds"]
    if (
        type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
        or payload.get("split") != "validation"
        or payload.get("checkpoint_sha256") != run["checkpoint_sha256"]
        or not isinstance(episodes, list)
        or len(episodes) != len(seeds)
    ):
        raise ValueError("validation P&L must identify the checkpoint and all validation episodes")
    pnl: dict[int, dict[tuple[int, str], float]] = {fee: {} for fee in FEES_BPS}
    for episode, seed in zip(episodes, seeds, strict=True):
        risks = episode.get("normalized_pnl_by_fee_bps")
        if (
            episode.get("seed") != seed
            or episode.get("episode_id") != "0"
            or not isinstance(risks, dict)
            or risks.keys() != set(FEE_KEYS)
            or not all(map(_finite, risks.values()))
        ):
            raise ValueError("validation P&L must cover the pinned episodes and five commissions")
        for fee in FEES_BPS:
            pnl[fee][int(seed), "0"] = risks[str(fee)]
    evaluation = _evaluate(ReplayResult(pnl), FEES_BPS, pnl[FEES_BPS[0]].keys())
    return evaluation["risk_by_fee_bps"]


def _compare_risks(reported: dict, actual: dict) -> bool:
    return reported.keys() == actual.keys() and all(
        _risk_close(reported[fee], risk) for fee, risk in actual.items()
    )


def _read_payload(directory: Path, name: str, hashes: dict) -> bytes:
    path = directory / name
    entry = hashes[name]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{name}: expected a regular result file")
    with path.open("rb") as file:
        data = file.read(entry["size"] + 1)
    if len(data) != entry["size"] or _sha256(data) != entry["sha256"]:
        raise ValueError(f"{name}: wrong file size or SHA256")
    return data


def _verify_candidate(
    directory: Path,
    epoch: int,
    entry: dict,
    metadata: dict,
    metrics: list,
    hashes: dict,
) -> VerifiedCheckpoint:
    folder = f"epoch-{epoch:03d}"
    checkpoint_name = f"{folder}/checkpoint.json"
    checkpoint = _read_payload(directory, checkpoint_name, hashes)
    checkpoint_sha256 = hashes[checkpoint_name]["sha256"]
    run_name = f"{folder}/run.json"
    run = _object(_read_payload(directory, run_name, hashes), run_name)
    expected = {"epoch": epoch, "path": folder, "sha256": checkpoint_sha256}
    if entry != expected or run != metadata | {
        "checkpoint_epoch": epoch,
        "checkpoint_sha256": checkpoint_sha256,
        "metrics": metrics[:epoch],
    }:
        raise ValueError(f"{folder}: checkpoint identity and run metadata differ from the summary")
    model = MlpCheckpoint.loads(checkpoint)
    if model.width != metadata["config"]["width"]:
        raise ValueError(f"{folder}: portable checkpoint width differs from the run metadata")
    model.target_fractions(
        [0.0, REPLAY_HORIZON / DAYS_PER_YEAR, 0.2, 0.0, 1.0, commission]
        for commission in metadata["config"]["commissions"]
    )
    validation_name = f"{folder}/validation-pnl.json"
    validation = _read_payload(directory, validation_name, hashes)
    risks = _validation_risks(_object(validation, validation_name), run)
    if not _compare_risks(metrics[epoch - 1]["validation_risk_by_fee_bps"], risks):
        raise ValueError(f"{folder}: validation P&L does not reproduce the reported risk")
    return VerifiedCheckpoint(checkpoint, run, validation, risks)


def verify_results(directory: Path, receipt_path: Path) -> VerifiedTrainingResult:
    """Authenticate the result and recompute its risks from the recorded episode P&L.

    The candidate registry independently replays the exports on the pinned local release.
    """
    from finmath.kaggle_kernel import (
        RESULT_LIMIT,
        SERVER_IMAGE,
        _positive,
        _read,
        _result_paths,
        _verify_file,
        _verify_identity,
        read_receipt,
        verify_server_image,
    )

    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected a regular training result directory")
    receipt = read_receipt(receipt_path)
    if _json_bytes(_read(directory / RECEIPT_NAME)) != _json_bytes(receipt):
        raise ValueError("downloaded submission receipt differs from the original receipt")

    provenance_path = directory / PROVENANCE_NAME
    if (
        provenance_path.is_symlink()
        or not provenance_path.is_file()
        or provenance_path.stat().st_size > 1 << 20
    ):
        raise ValueError("expected a regular provenance manifest up to 1 MiB")
    provenance = provenance_path.read_bytes()
    manifest = _object(provenance, PROVENANCE_NAME)
    identity = _verify_identity(manifest, receipt)
    if identity["release"] is None:
        raise ValueError("expected a versioned train/validation result")
    hashes = manifest["files"]
    names = set(hashes)
    if _result_paths(identity, names) != names:
        raise ValueError("provenance manifest differs from the expected training inventory")
    verify_server_image(directory, receipt, provenance)
    _verify_inventory(directory, names | {PROVENANCE_NAME, RECEIPT_NAME, SERVER_IMAGE})
    for name in sorted(names):
        entry = hashes[name]
        _positive(entry["size"], "result file size")
        if not isinstance(entry["sha256"], str) or not SHA256.fullmatch(entry["sha256"]):
            raise ValueError(f"invalid result SHA256: {name}")
    if sum(entry["size"] for entry in hashes.values()) > RESULT_LIMIT:
        raise ValueError("training result exceeds the size limit")
    metadata = _object(_read_payload(directory, SUMMARY_NAME, hashes), SUMMARY_NAME)
    epochs = [epoch for epoch in CHECKPOINT_EPOCHS if epoch <= identity["epochs"]]
    index = metadata.pop("checkpoints")
    metrics = metadata.pop("metrics")
    tracking = metadata.pop("wandb_run")
    tracked_files = {name for name in names if name.startswith("wandb/")}
    if (
        not isinstance(index, list)
        or len(index) != len(epochs)
        or tracked_files != ({tracking} if tracking is not None else set())
    ):
        raise ValueError("training summary differs from the expected checkpoints or tracking file")
    for name in tracked_files:
        _verify_file(directory / name, hashes[name])
    _verify_metadata(metadata, identity)
    _verify_metrics(metrics, identity["epochs"])
    log = _read_payload(directory, EPOCH_LOG_NAME, hashes)
    if (
        not log.endswith(b"\n")
        or [
            _object(row, f"{EPOCH_LOG_NAME}:{line}")
            for line, row in enumerate(log.splitlines(), start=1)
        ]
        != metrics
    ):
        raise ValueError(f"{EPOCH_LOG_NAME}: epoch records differ from the training summary")
    return VerifiedTrainingResult(
        receipt,
        provenance,
        {
            epoch: _verify_candidate(directory, epoch, entry, metadata, metrics, hashes)
            for epoch, entry in zip(epochs, index, strict=True)
        },
    )


def verify_runtime_probe(directory: Path, receipt_path: Path) -> dict:
    """Verify the pinned GPU probe without consulting Kaggle again."""
    from finmath.kaggle_kernel import (
        SERVER_IMAGE,
        _positive,
        _read,
        _verify_file,
        _verify_identity,
        read_receipt,
        verify_server_image,
    )

    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected a regular probe result directory")
    receipt = read_receipt(receipt_path)
    if receipt["release"] is not None or receipt["runtime"] is None:
        raise ValueError("expected a runtime probe submission receipt")
    if _json_bytes(_read(directory / RECEIPT_NAME)) != _json_bytes(receipt):
        raise ValueError("downloaded submission receipt differs from the original receipt")
    name = "run.json"
    _verify_inventory(directory, {PROVENANCE_NAME, RECEIPT_NAME, SERVER_IMAGE, name})
    provenance_path = directory / PROVENANCE_NAME
    if provenance_path.stat().st_size > 1 << 20:
        raise ValueError("expected a provenance manifest up to 1 MiB")
    provenance = provenance_path.read_bytes()
    manifest = _object(provenance, PROVENANCE_NAME)
    identity = _verify_identity(manifest, receipt)
    evidence = verify_server_image(directory, receipt, provenance)
    hashes = manifest["files"]
    if hashes.keys() != {name}:
        raise ValueError("provenance manifest differs from the expected probe inventory")
    entry = hashes[name]
    if _positive(entry["size"], "result file size") > 1 << 20:
        raise ValueError("expected runtime probe result up to 1 MiB")
    _verify_file(directory / name, entry)
    result = _read(directory / name)
    runtime = result.get("runtime")
    if (
        result.get("purpose") != "runtime_probe"
        or not isinstance(runtime, dict)
        or not _runtime_matches(runtime, identity["runtime"])
    ):
        raise ValueError("probe runtime differs from the requested runtime")
    return {"receipt": receipt, "server_image": evidence, "runtime": runtime}


def _check_destination(directory: Path, output: Path) -> None:
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("derived files must be outside the raw training result directory")
    if output.exists() or output.is_symlink():
        raise ValueError(f"destination already exists: {output}")


def _versioned_run(result: VerifiedTrainingResult, candidate: VerifiedCheckpoint) -> dict:
    return candidate.run | {
        "kaggle": {
            "kernel": result.receipt["kernel"],
            "kernel_version": result.receipt["kernel_version"],
        }
    }


def derive_run(directory: Path, output: Path, *, epoch: int, receipt_path: Path) -> dict:
    """Write versioned metadata for one verified epoch without changing the download."""
    from finmath.kaggle_kernel import _write_once

    _check_destination(directory, output)
    result = verify_results(directory, receipt_path)
    if epoch not in result.checkpoints:
        raise ValueError("expected an epoch present in the verified result")
    run = _versioned_run(result, result.checkpoints[epoch])
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_once(output, run)
    return {"output": str(output), **run["kaggle"]}


def prepare_freeze(
    directory: Path,
    output: Path,
    *,
    receipt_path: Path,
    selection_path: Path,
    selection_sha256: str,
) -> dict:
    """Copy the checkpoint identified by the independently pinned validation selection."""
    _check_destination(directory, output)
    if selection_path.is_symlink() or not selection_path.is_file():
        raise ValueError("expected a regular validation selection file")
    selection_bytes = selection_path.read_bytes()
    if _sha256(selection_bytes) != selection_sha256:
        raise ValueError("validation selection SHA256 differs from its external pin")
    selection = _object(selection_bytes, "selection.json")
    selected = selection.get("model")
    if not isinstance(selected, dict) or type(selected.get("epoch")) is not int:
        raise ValueError("selection must identify a validation checkpoint")

    result = verify_results(directory, receipt_path)
    candidate = result.checkpoints.get(selected["epoch"])
    if candidate is None:
        raise ValueError("selected checkpoint epoch is absent from the verified result")
    run = _versioned_run(result, candidate)
    winner = verify_validation_selection(selection, run)
    if selection["episode_count"] != len(run["validation_seeds"]) or not _compare_risks(
        winner["risk_by_fee_bps"], candidate.validation_risks
    ):
        raise ValueError("validation selection risk differs from the verified checkpoint replay")

    copies = {
        "checkpoint.json": candidate.checkpoint,
        "run.json": _json_bytes(run),
        "validation-pnl.json": candidate.validation,
        "dataset-pin.json": _json_bytes(result.receipt["release"]),
        "selection.json": selection_bytes,
        PROVENANCE_NAME: result.provenance,
        RECEIPT_NAME: _json_bytes(result.receipt),
    }
    normalization = json.loads(candidate.checkpoint)["normalization"]
    preparation = _json_bytes(
        {
            "schema_version": 1,
            "purpose": "validation_selected_candidate",
            "final_test_included": False,
            "source_commit": run["source_commit"],
            "kaggle": run["kaggle"],
            "checkpoint_epoch": run["checkpoint_epoch"],
            "normalization_sha256": normalization_sha256(normalization),
            "files": {name: _sha256(data) for name, data in copies.items()},
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        prepared = Path(temp) / "candidate"
        prepared.mkdir()
        for name, data in copies.items():
            (prepared / name).write_bytes(data)
        (prepared / "preparation.json").write_bytes(preparation)
        _check_destination(directory, output)
        prepared.rename(output)
    return {
        "output": str(output),
        "preparation_sha256": _sha256(preparation),
        "checkpoint_sha256": candidate.sha256,
        "checkpoint_epoch": run["checkpoint_epoch"],
        **run["kaggle"],
    }
