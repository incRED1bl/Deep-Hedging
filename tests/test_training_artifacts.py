"""Artifact verification uses static weights, synthetic P&L, and a mock receipt."""

import hashlib
import json
from dataclasses import asdict, replace
from math import tanh
from zipfile import ZipFile

import pytest
from validation_fixtures import TERMS, constant_policy_pnl, fixture_spots

from finmath import kaggle_job, kaggle_kernel
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.replay import ReplayConfig
from finmath.training_artifacts import derive_run, prepare_freeze, verify_results
from finmath.validation_selection import (
    BAND_WIDTHS,
    CHECKPOINTS,
    FEES_BPS,
    ReplayResult,
    _evaluate,
    select_replay,
)


def _write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, sort_keys=True), encoding="utf-8")
    return _sha(path.read_bytes())


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _checkpoint(width, bias, normalization):
    return {
        "schema_version": 2,
        "normalization": normalization,
        "layers": [
            {"weights": [[0.0] * 6] * width, "bias": [0.0] * width},
            {"weights": [[0.0] * width] * width, "bias": [0.0] * width},
            {"weights": [[1.0] * width], "bias": [bias]},
        ],
    }


def _manifest(directory, identity):
    files = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.name not in {
            "provenance.json",
            "submission.json",
            kaggle_kernel.SERVER_IMAGE,
        }:
            files[path.relative_to(directory).as_posix()] = {
                "size": path.stat().st_size,
                "sha256": _sha(path.read_bytes()),
            }
    provenance_sha256 = _write(
        directory / "provenance.json", {"identity": identity, "files": files}
    )
    receipt = _read(directory / "submission.json")
    _write(
        directory / kaggle_kernel.SERVER_IMAGE,
        {
            "kernel": kaggle_kernel._versioned_kernel(receipt),
            "docker_image": receipt["docker_image"],
            "provenance_sha256": provenance_sha256,
        },
    )


@pytest.fixture
def result_files(tmp_path):
    directory = tmp_path / "raw"
    receipt = tmp_path / "receipt.json"
    release = {
        "dataset": "example-owner/example-release",
        "dataset_version": 3,
        "release_id": "example-release",
        "manifest_sha256": "a" * 64,
        "generator_commit": "a" * 40,
    }
    runtime = {"python": "3.12.14", "torch": "2.15.0+cu128", "cuda": "12.8", "numpy": "2.5.5"}
    identity = {
        "schema_version": 2,
        "source_commit": "b" * 40,
        "source_lock_sha256": "b" * 64,
        "run_id": "c" * 32,
        "kernel": "example-owner/example-job",
        "title": "Example Job",
        "release": release,
        "epochs": 10,
        "width": 32,
        "learning_rate": 0.0003,
        "mount": "/kaggle/input/example-owner/example-release",
        "tracking": False,
        "seed": 40_000,
        "batch_size": 256,
        "risk_aversion": 50.0,
        "commissions": [fee / 10_000 for fee in FEES_BPS],
        "runtime": runtime,
        "accelerator": "NvidiaTeslaT4",
        "docker_image": "gcr.io/kaggle-gpu-images/python@sha256:" + "d" * 64,
        "run_timeout_seconds": 21_600,
    }
    episodes, evaluations = write_static_result(directory, receipt, identity)
    selection = tmp_path / "accepted-selection.json"
    report = select_replay(
        split="validation",
        episodes=episodes,
        checkpoints=evaluations,
        bands={
            (fee, width): ReplayResult({fee: dict.fromkeys(episodes, -width)})
            for fee in FEES_BPS
            for width in BAND_WIDTHS
        },
    )
    _write(selection, report)
    return directory, receipt, selection, identity


def write_static_result(
    directory,
    receipt,
    identity,
    *,
    replay_terms=None,
    replay_instrument=None,
    validation_seeds=None,
    normalization=None,
    checkpoint_bias=None,
    kernel_version=7,
):
    """Write static portable weights, validation P&L, and versioned metadata."""
    directory.mkdir()
    release = identity["release"]
    runtime_values = {
        ("pytorch" if key == "torch" else key): value for key, value in identity["runtime"].items()
    }
    if validation_seeds is None:
        validation_seeds = reversed(range(30_000, 30_050))
    if normalization is None:
        normalization = {"mean": [0.0] * 6, "scale": [1.0] * 6}
    recorded = identity | {
        "script_sha256": "e" * 64,
        "metadata_sha256": "f" * 64,
        "kernel_version": kernel_version,
    }
    _write(receipt, recorded)
    _write(directory / "submission.json", recorded)
    metadata = {
        "purpose": "train_validation",
        "source_commit": identity["source_commit"],
        "kaggle": {"kernel": identity["kernel"], "kernel_version": None},
        "run_id": identity["run_id"],
        "dataset_manifest_sha256": release["manifest_sha256"],
        "dataset_pin": release,
        "seed": identity["seed"],
        "train_seeds": list(map(str, range(20_000, 30_000))),
        "validation_seeds": list(map(str, validation_seeds)),
        "config": {
            "horizon": 20,
            "width": identity["width"],
            "epochs": identity["epochs"],
            "learning_rate": identity["learning_rate"],
            "batch_episodes_per_commission": identity["batch_size"],
            "shuffle_seed": identity["seed"],
            "commissions": identity["commissions"],
            "risk_aversion": identity["risk_aversion"],
            "normalization_split": "train",
            "optimizer": "Adam",
            "fill_model": "continuous_lot_full_fill_next_close",
            "replay_terms": replay_terms or asdict(TERMS),
            "replay_instrument": replay_instrument
            or {
                "cash_decimal_places": 2,
                "tick_value_per_share": 1,
                "lot_size_micros": 1,
            },
            "adam_defaults": {
                "lr": identity["learning_rate"],
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0,
                "amsgrad": False,
                "maximize": False,
                "capturable": False,
                "differentiable": False,
                "decoupled_weight_decay": False,
                "foreach": None,
                "fused": None,
            },
        },
        "runtime": runtime_values
        | {
            "device": "cuda",
            "device_name": "Mock GPU device",
            "expected": runtime_values,
        },
    }
    metrics = []
    checkpoints = []
    evaluations = dict.fromkeys(CHECKPOINTS, ReplayResult(failure="synthetic control"))
    episodes = {(int(seed), "0") for seed in metadata["validation_seeds"]}
    terms = ReplayConfig(**metadata["config"]["replay_terms"])
    terms_by_fee = {fee: replace(terms, commission=fee / 10_000) for fee in FEES_BPS}
    paths = {key: fixture_spots(key[0]) for key in episodes}
    for epoch in range(1, identity["epochs"] + 1):
        bias = (
            checkpoint_bias(identity["width"], identity["learning_rate"], epoch)
            if checkpoint_bias
            else -4.0 - epoch / 1000
        )
        fraction = 0.5 + 0.5 * tanh(bias / 2)
        pnl = {
            fee: {key: constant_policy_pnl(terms, spots, fraction) for key, spots in paths.items()}
            for fee, terms in terms_by_fee.items()
        }
        risks = _evaluate(ReplayResult(pnl), FEES_BPS, episodes)["risk_by_fee_bps"]
        metrics.append(
            {
                "epoch": epoch,
                "train_risk": 0.02,
                "validation_risk": sum(risks.values()) / len(FEES_BPS),
                "validation_risk_by_fee_bps": risks,
            }
        )
        if epoch not in kaggle_kernel.CHECKPOINT_EPOCHS:
            continue
        folder = directory / f"epoch-{epoch:03d}"
        folder.mkdir()
        sha = _write(
            folder / "checkpoint.json", _checkpoint(identity["width"], bias, normalization)
        )
        checkpoints.append({"epoch": epoch, "sha256": sha, "path": folder.name})
        _write(
            folder / "run.json",
            metadata | {"metrics": metrics, "checkpoint_epoch": epoch, "checkpoint_sha256": sha},
        )
        _write(
            folder / "validation-pnl.json",
            {
                "schema_version": 1,
                "split": "validation",
                "checkpoint_sha256": sha,
                "episodes": [
                    {
                        "seed": seed,
                        "episode_id": "0",
                        "normalized_pnl_by_fee_bps": {
                            fee: pnl[fee][int(seed), "0"] for fee in FEES_BPS
                        },
                    }
                    for seed in metadata["validation_seeds"]
                ],
            },
        )
        evaluations[identity["width"], identity["learning_rate"], epoch] = ReplayResult(
            pnl,
            checkpoint_sha256=sha,
        )
    _write(
        directory / "training-summary.json",
        metadata | {"checkpoints": checkpoints, "metrics": metrics, "wandb_run": None},
    )
    (directory / "epochs.jsonl").write_text(
        "".join(json.dumps(metric, allow_nan=False) + "\n" for metric in metrics), encoding="utf-8"
    )
    _manifest(directory, identity)
    return episodes, evaluations


def _snapshot(directory):
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_prepares_selected_checkpoint_without_changing_original_result(result_files, tmp_path):
    directory, receipt, selection, _ = result_files
    before = _snapshot(directory)
    verified = verify_results(directory, receipt)
    assert verified.epochs == (5, 10)
    assert verified.receipt["kernel_version"] == 7

    derived_path = tmp_path / "derived.json"
    derive_run(directory, derived_path, epoch=10, receipt_path=receipt)
    assert _read(derived_path)["kaggle"]["kernel_version"] == 7
    assert _read(derived_path)["checkpoint_epoch"] == 10

    output = tmp_path / "candidate"
    prepared = prepare_freeze(
        directory,
        output,
        receipt_path=receipt,
        selection_path=selection,
        selection_sha256=_sha(selection.read_bytes()),
    )
    manifest = _read(output / "preparation.json")
    assert manifest["purpose"] == "validation_selected_candidate"
    assert manifest["final_test_included"] is False
    assert manifest["checkpoint_epoch"] == 5
    normalization = _read(output / "checkpoint.json")["normalization"]
    assert manifest["normalization_sha256"] == _sha(
        json.dumps(normalization, sort_keys=True, separators=(",", ":")).encode()
    )
    assert prepared["preparation_sha256"] == _sha((output / "preparation.json").read_bytes())
    for name, sha in manifest["files"].items():
        assert _sha((output / name).read_bytes()) == sha
    assert prepared["checkpoint_sha256"] == verified.checkpoints[5].sha256
    assert (output / "checkpoint.json").read_bytes() == verified.checkpoints[5].checkpoint
    [target] = MlpCheckpoint.load(output / "checkpoint.json").target_fractions([[0.0] * 6])
    assert 0 < target < 0.05
    assert _snapshot(directory) == before
    assert not (output / "manifest.json").exists()


def test_verify_and_prepare_freeze_through_job_cli(result_files, tmp_path, capsys):
    directory, receipt, selection, identity = result_files
    config_path = tmp_path / "job.json"
    freeze = tmp_path / "freeze"
    owner, slug = identity["kernel"].split("/")
    _write(
        config_path,
        {
            "source_commit": identity["source_commit"],
            "kernel": {
                "owner": owner,
                "slug": slug,
                **{
                    key: identity[key]
                    for key in ("title", "accelerator", "docker_image", "run_timeout_seconds")
                },
            },
            "dataset": identity["release"] | {"local_path": "release", "mount": identity["mount"]},
            "training": {key: identity[key] for key in kaggle_kernel.TRAINING_FIELDS}
            | kaggle_kernel.RECIPE,
            "runtime": identity["runtime"],
            "tracking": False,
            "paths": {
                "stage": "stage",
                "receipt": receipt.name,
                "results": directory.name,
                "freeze": freeze.name,
            },
            "wait_seconds": 600,
        },
    )
    command = ["--config", str(config_path)]
    kaggle_job.main([*command, "verify"])
    verified = json.loads(capsys.readouterr().out)
    assert verified["epochs"] == [5, 10]
    assert verified["receipt"]["kernel_version"] == 7

    kaggle_job.main(
        [
            *command,
            "prepare-freeze",
            "--selection",
            str(selection),
            "--selection-sha256",
            _sha(selection.read_bytes()),
        ]
    )
    preparation = json.loads(capsys.readouterr().out)
    assert preparation["checkpoint_epoch"] == 5
    assert _sha((freeze / "preparation.json").read_bytes()) == preparation["preparation_sha256"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("other_receipt", "differs from the original receipt"),
        ("version_missing", "positive integer"),
        ("unrelated_identity", "identity differs"),
        ("missing_epoch", "expected training inventory"),
        ("truncated_metrics", "missing per-epoch metrics"),
        ("missing_epoch_log", "expected training inventory"),
        ("altered_epoch_log", "epoch records differ"),
        ("altered_file", "SHA256"),
        ("missing_validation_episode", "all validation episodes"),
        ("pnl_changed", "does not reproduce the reported risk"),
        ("incomplete_metadata", "cover every protocol"),
        ("wrong_device", "differs from the confirmed submission"),
        ("symlink", "unexpected result entry"),
    ],
)
def test_rejects_unverified_artifacts(result_files, change, error):
    directory, receipt, _, identity = result_files
    path = directory / "epoch-005" / "validation-pnl.json"
    summary_path = directory / "training-summary.json"
    if change == "other_receipt":
        _write(receipt, _read(receipt) | {"kernel_version": 8})
    elif change == "version_missing":
        record = _read(receipt)
        record.pop("kernel_version")
        _write(receipt, record)
    elif change == "unrelated_identity":
        _manifest(directory, identity | {"run_id": "d" * 32})
    elif change == "missing_epoch":
        path.unlink()
        _manifest(directory, identity)
    elif change == "truncated_metrics":
        summary = _read(summary_path)
        summary["metrics"].pop()
        _write(summary_path, summary)
        _manifest(directory, identity)
    elif change == "missing_epoch_log":
        (directory / "epochs.jsonl").unlink()
        _manifest(directory, identity)
    elif change == "altered_epoch_log":
        log = directory / "epochs.jsonl"
        rows = log.read_text(encoding="utf-8").splitlines(keepends=True)
        record = json.loads(rows[-1])
        record["train_risk"] += 1
        rows[-1] = json.dumps(record) + "\n"
        log.write_text("".join(rows), encoding="utf-8")
        _manifest(directory, identity)
    elif change == "altered_file":
        path.write_text("{}", encoding="utf-8")
    elif change == "missing_validation_episode":
        payload = _read(path)
        payload["episodes"].pop()
        _write(path, payload)
        _manifest(directory, identity)
    elif change == "pnl_changed":
        payload = _read(path)
        payload["episodes"][0]["normalized_pnl_by_fee_bps"]["0"] = -0.5
        _write(path, payload)
        _manifest(directory, identity)
    elif change == "incomplete_metadata":
        summary = _read(summary_path)
        summary["train_seeds"][-1] = "40000"
        _write(summary_path, summary)
        _manifest(directory, identity)
    elif change == "wrong_device":
        summary = _read(summary_path)
        summary["runtime"]["device"] = "cpu"
        _write(summary_path, summary)
        _manifest(directory, identity)
    else:
        (directory / "external").symlink_to(receipt)
    with pytest.raises(ValueError, match=error):
        verify_results(directory, receipt)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("external_hash", "selection SHA256"),
        ("selection_split", "selection must match"),
        ("checkpoint_sha", "selection must match"),
        ("risk", "differs from the verified checkpoint replay"),
    ],
)
def test_freeze_requires_pinned_evidence_for_the_same_checkpoint(
    result_files, tmp_path, change, error
):
    directory, receipt, selection, _ = result_files
    report = _read(selection)
    winning_row = next(
        row for row in report["model_candidates"] if row.get("decision") == "selected"
    )
    if change == "selection_split":
        report["split"] = "fixture"
    elif change == "checkpoint_sha":
        report["model"]["checkpoint_sha256"] = winning_row["checkpoint_sha256"] = "d" * 64
    elif change == "risk":
        report["model"]["risk"] = winning_row["risk"] = 0.001
        winning_row["risk_by_fee_bps"] = dict.fromkeys(map(str, FEES_BPS), 0.001)
    sha = _write(selection, report)
    if change == "external_hash":
        sha = "0" * 64
    output = tmp_path / "derived"
    with pytest.raises(ValueError, match=error):
        prepare_freeze(
            directory, output, receipt_path=receipt, selection_path=selection, selection_sha256=sha
        )
    assert not output.exists()


def test_refuses_to_write_derived_run_inside_download(result_files):
    directory, receipt, _, _ = result_files
    target = directory / "derived.json"
    with pytest.raises(ValueError, match="outside the raw training result"):
        derive_run(directory, target, epoch=5, receipt_path=receipt)
    assert not target.exists()


@pytest.mark.parametrize("valid", [True, False])
def test_pull_verifies_semantics_before_publishing(result_files, tmp_path, monkeypatch, valid):
    directory, receipt, _, identity = result_files
    if not valid:
        path = directory / "epoch-010" / "validation-pnl.json"
        payload = _read(path)
        payload["episodes"].pop()
        _write(path, payload)
        _manifest(directory, identity)
    archive_path = tmp_path / kaggle_kernel.RESULT
    with ZipFile(archive_path, "w") as archive:
        for name in _snapshot(directory):
            if name.name not in {"submission.json", kaggle_kernel.SERVER_IMAGE}:
                archive.write(directory / name, name)
    waited = []
    downloaded = []

    def download(handle, _):
        downloaded.append(handle)
        return archive_path

    monkeypatch.setattr(kaggle_kernel, "_wait_for_run", lambda handle, _: waited.append(handle))
    monkeypatch.setattr(kaggle_kernel, "_download_result", download)
    monkeypatch.setattr(
        kaggle_kernel,
        "_remote_version",
        lambda receipt: (
            kaggle_kernel._metadata(receipt) | {"enable_tpu": False},
            kaggle_kernel.CODE,
        ),
    )
    output = tmp_path / "downloaded"
    if valid:
        kaggle_kernel.pull(receipt, output)
        for name, payload in _snapshot(directory).items():
            if name.name not in {"submission.json", kaggle_kernel.SERVER_IMAGE}:
                assert (output / name).read_bytes() == payload
        assert _read(output / "submission.json") == _read(receipt)
        assert _read(output / kaggle_kernel.SERVER_IMAGE) == _read(
            directory / kaggle_kernel.SERVER_IMAGE
        )
    else:
        with pytest.raises(ValueError, match="all validation episodes"):
            kaggle_kernel.pull(receipt, output)
        assert not output.exists()
    assert waited == downloaded == ["example-owner/example-job/7"]


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        (None, "server-image.json"),
        ({"docker_image": None}, "lacks a recognizable docker_image digest"),
        ({"docker_image": "sha256:" + "1" * 64}, "differs for docker_image"),
        ({"provenance_sha256": "1" * 64}, "differs from the submission or result provenance"),
        (
            {"kernel": "example-owner/example-job/8"},
            "differs from the submission or result provenance",
        ),
    ],
)
def test_offline_research_verification_requires_independent_image_evidence(
    result_files, changes, error
):
    directory, receipt, _, _ = result_files
    evidence = directory / kaggle_kernel.SERVER_IMAGE
    receipt_before = receipt.read_bytes()
    if changes is None:
        evidence.unlink()
    else:
        _write(evidence, _read(evidence) | changes)
    with pytest.raises(ValueError, match=error):
        verify_results(directory, receipt)
    assert receipt.read_bytes() == receipt_before
