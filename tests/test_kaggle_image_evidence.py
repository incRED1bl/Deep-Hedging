"""Kaggle's requested and observed GPU image and runtime have distinct sources."""

import json
from pathlib import Path

import pytest

from finmath import kaggle_kernel as kernel
from finmath.training_artifacts import verify_runtime_probe

IMAGE = "gcr.io/kaggle-gpu-images/python@sha256:" + "a" * 64
HANDLE = "example/gpu-probe"
RUNTIME = {"python": "3.12.14", "torch": "2.15.0+cu128", "cuda": "12.8", "numpy": "2.5.5"}


def _receipt(tmp_path, runtime):
    source = b"example staged source"
    identity = {
        "schema_version": 2,
        "run_id": "b" * 32,
        "source_commit": "b" * 40,
        "source_lock_sha256": "e" * 64,
        "kernel": HANDLE,
        "title": "GPU Probe",
        "release": None,
        "mount": None,
        "tracking": False,
        "accelerator": kernel.FIXTURE_GPU_ACCELERATOR,
        "docker_image": IMAGE,
        "runtime": runtime,
        "run_timeout_seconds": 600,
        **dict.fromkeys(kernel.TRAINING_FIELDS),
    }
    receipt = identity | {
        "script_sha256": kernel.sha256(source).hexdigest(),
        "metadata_sha256": "f" * 64,
        "kernel_version": 7,
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path, receipt, source


def test_reads_legacy_fixture_receipt_without_rewriting(tmp_path):
    path, receipt, _ = _receipt(tmp_path, None)
    original = path.read_bytes()
    assert kernel.read_receipt(path) == receipt
    assert path.read_bytes() == original
    assert receipt["docker_image"] == IMAGE


@pytest.mark.parametrize(
    ("image", "device", "error"),
    [
        (None, "cuda", "lacks a recognizable docker_image digest"),
        (
            "gcr.io/kaggle-gpu-images/python:latest",
            "cuda",
            "lacks a recognizable docker_image digest",
        ),
        ("not a reference@sha256:" + "a" * 64, "cuda", "lacks a recognizable docker_image digest"),
        ("sha256:" + "c" * 64, "cuda", "differs for docker_image"),
        ("server.io/other/image@sha256:" + "a" * 64, "cpu", "probe runtime differs"),
        ("server.io/other/image@sha256:" + "a" * 64, "cuda", None),
    ],
)
def test_probe_pull_checks_server_digest_and_artifact_runtime(
    tmp_path, monkeypatch, image, device, error
):
    receipt_path, receipt, source = _receipt(tmp_path, RUNTIME)
    runtime = {("pytorch" if key == "torch" else key): value for key, value in RUNTIME.items()}
    observed = runtime | {"device": device, "device_name": "T4", "expected": runtime}
    files = tmp_path / "files"
    files.mkdir()
    kernel._write(files / "run.json", {"purpose": "runtime_probe", "runtime": observed})
    archive = tmp_path / kernel.RESULT
    kernel._pack_result(files, archive, kernel._identity(receipt))
    calls = []

    def kaggle(command, handle, flag, path, metadata_flag):
        calls.append((command, handle, flag, metadata_flag))
        root = Path(path)
        (root / "gpu-probe.py").write_bytes(source)
        metadata = kernel._metadata(receipt) | {"code_file": "gpu-probe.py", "enable_tpu": False}
        if image is None:
            metadata.pop("docker_image")
        else:
            metadata["docker_image"] = image
        kernel._write(root / kernel.METADATA, metadata)

    def download(handle, _):
        assert handle == f"{HANDLE}/7"
        return archive

    monkeypatch.setattr(kernel, "_kaggle", kaggle)
    monkeypatch.setattr(kernel, "_wait_for_run", lambda *_: None)
    monkeypatch.setattr(kernel, "_download_result", download)
    original = receipt_path.read_bytes()
    output = tmp_path / "result"
    if error is not None:
        with pytest.raises(ValueError, match=error):
            kernel.pull(receipt_path, output)
        assert not output.exists()
    else:
        assert kernel.pull(receipt_path, output) == receipt
        result = verify_runtime_probe(output, receipt_path)
        assert result["receipt"]["docker_image"] == IMAGE
        assert result["server_image"]["docker_image"] == image
        assert result["runtime"] == observed
    assert calls == [("pull", f"{HANDLE}/7", "-p", "--metadata")]
    assert receipt_path.read_bytes() == original
