"""Offline Kaggle workflow tests. AI assistance: OpenAI ChatGPT."""

import ast
import base64
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from finmath import kaggle_kernel as k

KERNEL = "example/replay-fixture"
TITLE = "Replay fixture"
PUSH_SUCCESS = (
    "Kernel version 3 successfully pushed.  Please check progress at "
    f"https://www.kaggle.com/code/{KERNEL}\n"
)


@pytest.fixture
def committed_sources(tmp_path, monkeypatch):
    """Build a throwaway commit of just the Python source under test."""
    repository = tmp_path / "snapshot"
    repository.mkdir()
    monkeypatch.chdir(repository)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    source = Path(k.__file__).parent
    for name in (*k.COMMON, *k.RELEASE):
        destination = repository / "src/finmath" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    (repository / "private-input.json").write_text("outside the allowlist")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "fixture",
    )
    return repository, git("rev-parse", "HEAD")


@pytest.fixture
def staged(tmp_path, committed_sources):
    repository, commit = committed_sources
    (repository / "src/finmath/training/mlp_fixture.py").write_text("uncommitted mutation")
    path = tmp_path / "stage"
    identity = k.stage(path, commit=commit, kernel=KERNEL, title=TITLE)
    return path, identity


def test_stage_from_commit_and_no_other_input(staged):
    path, record = staged
    assert {entry.name for entry in path.iterdir()} == {k.CODE, k.METADATA, k.STAGE}
    metadata = json.loads((path / k.METADATA).read_bytes())
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == []
    script = ast.parse((path / k.CODE).read_bytes())
    assignments = {
        statement.targets[0].id: ast.literal_eval(statement.value)
        for statement in script.body
        if isinstance(statement, ast.Assign)
    }
    assert assignments["IDENTITY"]["run_id"] == record["run_id"]
    with ZipFile(io.BytesIO(base64.b64decode(assignments["SOURCE"]))) as archive:
        assert set(archive.namelist()) == {f"finmath/{name}" for name in k.COMMON}
        assert b"uncommitted mutation" not in archive.read("finmath/training/mlp_fixture.py")


def test_release_stage_pins_candidate_without_local_path(tmp_path, committed_sources):
    _, commit = committed_sources
    pin = tmp_path / "artifact-pin.json"
    release = {
        "dataset": "example/exogenous-release",
        "dataset_version": 17,
        "release_id": "exogenous-release",
        "generator_commit": "c" * 40,
        "manifest_sha256": "e" * 64,
    }
    pin.write_text(json.dumps(release | {"local_path": "/local-only"}))
    stage = tmp_path / "release"
    record = k.stage(
        stage,
        commit=commit,
        kernel=KERNEL,
        title=TITLE,
        pin=pin,
        mount=Path("/kaggle/input/exogenous-release"),
        epochs=10,
        width=64,
        learning_rate=0.0003,
        tracking=True,
    )
    assert record["release"] == release
    assert record["width"] == 64 and record["learning_rate"] == 0.0003
    assert record["epochs"] == 10
    assert record["tracking"] is True
    metadata = json.loads((stage / k.METADATA).read_bytes())
    assert metadata["enable_gpu"] is True
    assert metadata["dataset_sources"] == [release["dataset"]]
    assert "local-only" not in (stage / k.CODE).read_text()
    with pytest.raises(ValueError, match="multiple of 5"):
        k.stage(
            tmp_path / "bad-grid",
            commit=commit,
            kernel=KERNEL,
            title=TITLE,
            pin=pin,
            mount=Path("/kaggle/input/exogenous-release"),
            epochs=4,
        )


@pytest.mark.parametrize(
    "response",
    ["Kernel version successfully pushed.", PUSH_SUCCESS.replace("example/", "other/")],
)
def test_push_without_confirmed_identity_does_not_write_receipt(
    staged, tmp_path, monkeypatch, response
):
    path, _ = staged
    attempted = []

    def submit(*args, **kwargs):
        attempted.append(args)
        return response

    monkeypatch.setattr(k, "_kaggle", submit)
    receipt = tmp_path / "submission.json"
    with pytest.raises(ValueError, match="unconfirmed"):
        k.push(path, receipt)
    assert len(attempted) == 1
    assert not receipt.exists()


@pytest.mark.parametrize("tamper", [k.CODE, k.METADATA])
def test_push_rejects_modified_stage(staged, tmp_path, monkeypatch, tamper):
    path, _ = staged
    (path / tamper).write_text("{}")
    monkeypatch.setattr(k, "_kaggle", lambda *args: pytest.fail("unexpected Kaggle call"))
    with pytest.raises(ValueError):
        k.push(path, tmp_path / "submission.json")


def test_push_and_pull_exact_version(staged, tmp_path, monkeypatch):
    path, record = staged
    identity = {key: value for key, value in record.items() if key != "script_sha256"}
    trainer = tmp_path / "trainer"
    trainer.mkdir()
    files = {"run.json": b'{"purpose":"synthetic_fixture"}', "checkpoint.json": b'{"weights":[]}'}
    for name, content in files.items():
        (trainer / name).write_bytes(content)
    result = tmp_path / k.RESULT
    k._pack_result(trainer, result, identity)
    calls = []
    statuses = iter(("QUEUED", "RUNNING", "COMPLETE"))

    def kaggle(command, *args, **kwargs):
        calls.append((command, *args))
        if command == "push":
            assert args[0] == "-p"
            assert k._read_stage(Path(args[1])) == record
            return PUSH_SUCCESS
        assert args[0] == KERNEL + "/3"
        if command == "status":
            return f'{args[0]} has status "KernelWorkerStatus.{next(statuses)}"'
        assert command == "output" and args[1] == "-p"
        assert args[3] == "--file-pattern"
        shutil.copyfile(result, Path(args[2]) / k.RESULT)
        (Path(args[2]) / "replay-fixture.log").write_text("discarded log")
        return ""

    monkeypatch.setattr(k, "_kaggle", kaggle)
    delays = []
    monkeypatch.setattr(k.time, "sleep", delays.append)
    receipt_path = tmp_path / "receipt.json"
    receipt = k.push(path, receipt_path)
    assert receipt == record | {"kernel_version": 3}
    verified = tmp_path / "verified"
    assert k.pull(receipt_path, verified) == receipt
    assert {path.name for path in verified.iterdir()} == {
        *files,
        k.PROVENANCE,
        "submission.json",
    }
    assert all((verified / name).read_bytes() == content for name, content in files.items())
    assert [call[0] for call in calls] == ["push", "status", "status", "status", "output"]
    assert delays == [5, 10]


def test_recover_only_identical_remote_source(staged, tmp_path, monkeypatch):
    directory, record = staged
    source = (directory / k.CODE).read_bytes()
    remote = iter((b"other script", source))

    def kaggle(*args):
        assert args[:3] == ("pull", KERNEL + "/3", "-p")
        (Path(args[3]) / "replay-fixture.py").write_bytes(next(remote))
        return ""

    monkeypatch.setattr(k, "_kaggle", kaggle)
    receipt = tmp_path / "submission.json"
    with pytest.raises(ValueError, match="remote version source differs"):
        k.recover(directory, receipt, version=3)
    assert not receipt.exists()
    assert k.recover(directory, receipt, version=3) == record | {"kernel_version": 3}


@pytest.mark.parametrize("tamper", ["traversal", "hash", "identity", "incomplete"])
def test_invalid_archive_is_not_published(staged, tmp_path, monkeypatch, tamper):
    _, record = staged
    receipt = tmp_path / "receipt.json"
    k._write(receipt, record | {"kernel_version": 3})
    identity = {key: value for key, value in record.items() if key != "script_sha256"}
    payloads = {"run.json": b"run", "checkpoint.json": b"checkpoint"}
    if tamper == "traversal":
        payloads["../unexpected"] = b"bad"
    if tamper == "incomplete":
        del payloads["checkpoint.json"]
    if tamper == "identity":
        identity["run_id"] = "f" * 32

    def kaggle(command, *args, **kwargs):
        if command == "status":
            return f'{KERNEL}/3 has status "KernelWorkerStatus.COMPLETE"'
        root = Path(args[2])
        entries = {}
        for name, content in payloads.items():
            file = tmp_path / Path(name).name
            file.write_bytes(content)
            entries[name] = {"size": len(content), "sha256": k.sha256_file(file)}
        if tamper == "hash":
            entries["run.json"]["sha256"] = "0" * 64
        with ZipFile(root / k.RESULT, "w") as archive:
            archive.writestr(k.PROVENANCE, json.dumps({"identity": identity, "files": entries}))
            for name, content in payloads.items():
                archive.writestr(name, content)
        return ""

    monkeypatch.setattr(k, "_kaggle", kaggle)
    output = tmp_path / "verified"
    with pytest.raises(ValueError, match="inventory|SHA256|identity"):
        k.pull(receipt, output)
    assert not output.exists()


def test_staged_fixture_runs_when_torch_is_available(staged, tmp_path):
    pytest.importorskip("torch")
    directory, record = staged
    output = tmp_path / "working"
    # Ignore local PYTHONPATH to exercise imports from the staged script alone.
    subprocess.run(
        [sys.executable, "-I", str(directory / k.CODE), "--output", str(output)],
        check=True,
        timeout=90,
    )
    with ZipFile(output / k.RESULT) as archive:
        assert set(archive.namelist()) == {k.PROVENANCE, "checkpoint.json", "run.json"}
        provenance = json.loads(archive.read(k.PROVENANCE))
        assert provenance["identity"]["run_id"] == record["run_id"]
        assert json.loads(archive.read("run.json"))["purpose"] == "synthetic_fixture"


def test_derives_kernel_version_without_changing_original(tmp_path):
    verified = tmp_path / "verified"
    candidate = verified / "epoch-005"
    candidate.mkdir(parents=True)
    checkpoint = candidate / "checkpoint.json"
    checkpoint.write_text('{"weights":[]}')
    digest = k.sha256_file(checkpoint)
    release = {
        "dataset": "example/exogenous-release",
        "release_id": "exogenous-release",
        "dataset_version": 17,
        "manifest_sha256": "a" * 64,
        "generator_commit": "b" * 40,
    }
    identity = {
        "schema_version": 1,
        "kernel": KERNEL,
        "mount": "/kaggle/input/exogenous-release",
        "run_id": "a" * 32,
        "source_commit": "a" * 40,
        "epochs": 5,
        "width": 64,
        "learning_rate": 0.0003,
        "tracking": False,
        "release": release,
    }
    raw = {
        "purpose": "train_validation",
        "source_commit": identity["source_commit"],
        "run_id": identity["run_id"],
        "kaggle": {"kernel": KERNEL, "kernel_version": None},
        "config": {key: identity[key] for key in ("epochs", "width", "learning_rate")},
        "dataset_manifest_sha256": release["manifest_sha256"],
        "checkpoint_epoch": 5,
        "checkpoint_sha256": digest,
    }
    run = candidate / "run.json"
    k._write(run, raw)
    raw_hash = k.sha256_file(run)
    validation = candidate / "validation-pnl.json"
    k._write(validation, {"split": "validation", "checkpoint_sha256": digest})
    k._write(
        verified / k.PROVENANCE,
        {
            "identity": identity,
            "files": {
                path.relative_to(verified).as_posix(): {
                    "size": path.stat().st_size,
                    "sha256": k.sha256_file(path),
                }
                for path in (checkpoint, run, validation)
            },
        },
    )
    k._write(
        verified / "submission.json",
        identity | {"script_sha256": "e" * 64, "kernel_version": 3},
    )
    derived = tmp_path / "downstream-run.json"
    assert k.derive_run(verified, derived, epoch=5)["kernel_version"] == 3
    assert json.loads(derived.read_bytes()) == raw | {
        "kaggle": {"kernel": KERNEL, "kernel_version": 3},
    }
    assert k.sha256_file(run) == raw_hash

    checkpoint.write_text('{"weights":[1]}')
    with pytest.raises(ValueError, match="SHA256"):
        k.derive_run(verified, tmp_path / "invalid.json", epoch=5)
