"""Offline Kaggle workflow tests. AI assistance: OpenAI ChatGPT."""

import ast
import base64
import builtins
import hashlib
import io
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from finmath import kaggle_job as workflow
from finmath import kaggle_kernel as k

KERNEL = "example/replay-fixture"
TITLE = "Replay fixture"
PUSH_SUCCESS = (
    "Kernel version 3 successfully pushed.  Please check progress at "
    f"https://www.kaggle.com/code/{KERNEL}\n"
)


MANIFEST = b'{"published":"test"}'
RELEASE = {
    "dataset": "example/exogenous-release",
    "dataset_version": 17,
    "release_id": "exogenous-release",
    "generator_commit": "c" * 40,
    "manifest_sha256": k.sha256(MANIFEST).hexdigest(),
}
TRAINING = dict(
    epochs=10,
    width=64,
    learning_rate=0.0003,
    seed=40000,
    batch_size=256,
    risk_aversion=50,
    commissions=[0.0, 0.0005, 0.001, 0.002, 0.004],
)
RUNTIME = dict(python="3.12.13", torch="2.10.0+cu128", cuda="12.8", numpy="2.0.2")
IMAGE = f"gcr.io/kaggle-gpu-images/python@sha256:{'5' * 64}"
MOUNT = "/kaggle/input/exogenous-release"


@pytest.fixture(autouse=True)
def offline_tools(monkeypatch):
    run_cli = k._run_cli

    def unexpected_call(*args, **kwargs):
        pytest.fail("unexpected Kaggle CLI or dependency check")

    monkeypatch.setattr(k, "_run_cli", unexpected_call)
    monkeypatch.setattr(k, "_require_cli", unexpected_call)
    return run_cli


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
        if (source / name).is_symlink():
            destination.symlink_to((source / name).readlink())
        else:
            shutil.copyfile(source / name, destination)
    (repository / "private-input.json").write_text("outside the allowlist")
    (repository / "uv.lock").write_text("version = 1\n")
    protocol = repository / "research/protocol-v1.json"
    protocol.parent.mkdir()
    shutil.copyfile(source.parents[1] / "research/protocol-v1.json", protocol)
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


def test_source_zip_preserves_legacy_layout_with_packaged_protocol(committed_sources):
    repository, _ = committed_sources
    for name in ("research_protocol.py", "training/core.py"):
        (repository / "src/finmath" / name).unlink()
    k._git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qam",
        "Keep only the packaged protocol in the legacy layout",
    )
    commit = k._git("rev-parse", "HEAD").decode().strip()
    snapshot = k._source_zip(commit, release=False, verify_protocol=False)
    with ZipFile(io.BytesIO(base64.b64decode(snapshot))) as archive:
        assert archive.namelist() == [f"finmath/{name}" for name in k.LEGACY_COMMON]


@pytest.mark.parametrize(
    ("section", "key", "changed"),
    [
        (None, "schema_version", 2),
        (None, "protocol_version", "2.0"),
        (None, "funding_rate", 0.02),
        ("dl_selection", "batch_episodes_per_cost", 128),
        ("seed_ranges_inclusive", "validation", [30_001, 30_050]),
    ],
)
def test_stage_rejects_protocol_drift(committed_sources, tmp_path, section, key, changed):
    repository, _ = committed_sources
    protocol = repository / "research/protocol-v1.json"
    rules = json.loads(protocol.read_bytes())
    (rules if section is None else rules[section])[key] = changed
    protocol.write_text(json.dumps(rules))
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qam",
            "change the pinned research protocol",
        ],
        cwd=repository,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    with pytest.raises(ValueError, match="protocol"):
        k.stage(
            tmp_path / "stage",
            commit=commit,
            kernel=KERNEL,
            title=TITLE,
            pin=RELEASE,
            mount=Path(MOUNT),
            training=TRAINING,
            runtime=RUNTIME,
            accelerator="NvidiaL4",
            docker_image=IMAGE,
        )
    assert not (tmp_path / "stage").exists()


@pytest.fixture
def staged(tmp_path, committed_sources):
    repository, commit = committed_sources
    (repository / "src/finmath/training/mlp_fixture.py").write_text("uncommitted mutation")
    path = tmp_path / "stage"
    identity = k.stage(path, commit=commit, kernel=KERNEL, title=TITLE)
    return path, identity


def _script_assignments(directory):
    script = ast.parse((directory / k.CODE).read_bytes())
    return {
        statement.targets[0].id: ast.literal_eval(statement.value)
        for statement in script.body
        if isinstance(statement, ast.Assign)
    }


def test_stage_from_commit_and_no_other_input(staged):
    path, record = staged
    assert {entry.name for entry in path.iterdir()} == {k.CODE, k.METADATA, k.STAGE}
    metadata = json.loads((path / k.METADATA).read_bytes())
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == []
    assignments = _script_assignments(path)
    assert assignments["IDENTITY"]["run_id"] == record["run_id"]
    with ZipFile(io.BytesIO(base64.b64decode(assignments["SOURCE"]))) as archive:
        assert set(archive.namelist()) == {f"finmath/{name}" for name in k.COMMON}
        assert b"uncommitted mutation" not in archive.read("finmath/training/mlp_fixture.py")


@pytest.mark.parametrize("release", [False, True], ids=["fixture", "release"])
def test_snapshot_imports_from_committed_archive(committed_sources, tmp_path, release):
    repository, commit = committed_sources
    options = dict(
        pin=RELEASE,
        mount=Path(MOUNT),
        training=TRAINING,
        runtime=RUNTIME,
        accelerator="NvidiaL4",
        docker_image=IMAGE,
    )
    directory = tmp_path / "stage"
    k.stage(directory, commit=commit, kernel=KERNEL, title=TITLE, **(options if release else {}))
    assignments = _script_assignments(directory)
    assert assignments["IDENTITY"]["source_commit"] == commit
    archive_path = tmp_path / "source.zip"
    archive_path.write_bytes(base64.b64decode(assignments["SOURCE"]))
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            path = (
                "research/protocol-v1.json" if name == "finmath/protocol-v1.json" else f"src/{name}"
            )
            committed = subprocess.check_output(
                ["git", "--no-replace-objects", "show", f"{commit}:{path}"],
                cwd=repository,
            )
            assert archive.read(name) == committed

    isolated = tmp_path / "isolated"
    isolated.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import sys
from importlib import import_module
from importlib.util import find_spec
from math import erf, isclose, sqrt
from zipimport import zipimporter

archive, mode = sys.argv[1:]
sys.path.insert(0, archive)
modules = [
    "finmath.kaggle_kernel",
    "finmath.research_protocol",
    "finmath.mlp_checkpoint",
    "finmath.training.replay",
]
entrypoints = ["finmath.training.mlp_fixture", "finmath.training.core"]
if mode == "release":
    modules += ["finmath.training.preflight", "finmath.training.tracking"]
    entrypoints += ["finmath.training.kaggle_train"]
for name in modules:
    import_module(name)
# The standard CI environment does not install Torch.
for name in entrypoints:
    spec = find_spec(name)
    assert spec is not None, name
    assert isinstance(spec.loader, zipimporter) and spec.loader.archive == archive, name

from finmath.finance import european_call

# A tiny spot sends the public pricing method through its extended implementation.
call = european_call(1e-200, 1e-200, 1.0, 0.2)
assert isclose(call.price, 1e-200 * erf(0.2 / (2 * sqrt(2))), rel_tol=1e-12)
assert call.gamma > 0
for name, module in sys.modules.items():
    if name == "finmath" or name.startswith("finmath."):
        loader = module.__spec__.loader
        assert isinstance(loader, zipimporter) and loader.archive == archive, name
""",
            str(archive_path),
            "release" if release else "fixture",
        ],
        cwd=isolated,
        check=True,
        timeout=30,
    )


def test_runtime_probe_runs_research_gate_from_committed_zip(committed_sources, tmp_path):
    import platform
    import sysconfig

    torch = pytest.importorskip("torch")
    numpy = pytest.importorskip("numpy")
    _, commit = committed_sources
    stage = tmp_path / "probe"
    runtime = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(numpy.__version__),
        "cuda": "13.0",
    }
    receipt = k.stage(
        stage,
        commit=commit,
        kernel=KERNEL,
        title=TITLE,
        runtime=runtime,
        accelerator="NvidiaTeslaT4",
        docker_image=IMAGE,
        run_timeout_seconds=600,
    )
    isolated = tmp_path / "empty-cwd"
    isolated.mkdir()
    output = tmp_path / "working"
    # Inject only CUDA availability on a CPU worker. Ignore checkout paths and editable installs.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import runpy
import sys
from pathlib import Path
from zipimport import zipimporter

script, output, packages = sys.argv[1:]
sys.path.append(packages)
import torch

torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda _: "simulated GPU"
torch.version.cuda = "13.0"
def no_optimizer(*args, **kwargs):
    raise AssertionError("runtime-only probe constructed an optimizer")
torch.optim.Adam = no_optimizer

sys.argv = [script, "--output", output]
runpy.run_path(script, run_name="__main__")
assert "finmath.training.kaggle_train" in sys.modules
for name, module in sys.modules.items():
    if name == "finmath" or name.startswith("finmath."):
        loader = module.__spec__.loader
        assert isinstance(loader, zipimporter) and Path(loader.archive).name == "source.zip", name
""",
            str(stage / k.CODE),
            str(output),
            sysconfig.get_path("purelib"),
        ],
        cwd=isolated,
        check=True,
        timeout=60,
    )
    with ZipFile(output / k.RESULT) as result:
        assert set(result.namelist()) == {k.PROVENANCE, "run.json"}
        assert json.loads(result.read(k.PROVENANCE))["identity"] == k._identity(receipt)
        observed = json.loads(result.read("run.json"))
    assert observed["purpose"] == "runtime_probe"
    assert observed["runtime"]["expected"] == {
        "python": runtime["python"],
        "pytorch": runtime["torch"],
        "cuda": runtime["cuda"],
        "numpy": runtime["numpy"],
    }
    assert observed["runtime"]["device_name"] == "simulated GPU"


@pytest.mark.parametrize("image", [None, IMAGE], ids=["default-image", "pinned-image"])
def test_gpu_fixture_submits_with_remote_limit_and_dispatches_cuda(
    committed_sources, tmp_path, monkeypatch, image
):
    _, commit = committed_sources
    directory = tmp_path / "stage"
    record = k.stage(
        directory,
        commit=commit,
        kernel=KERNEL,
        title=TITLE,
        accelerator="NvidiaTeslaT4",
        docker_image=image,
        run_timeout_seconds=900,
    )
    metadata = json.loads((directory / k.METADATA).read_bytes())
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["enable_gpu"] is True
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["dataset_sources"] == []
    assert metadata.get("docker_image") == image
    assert metadata.get("docker_image_pinning_type") == ("original" if image else None)

    def push_cli(command, path_flag, path, *settings):
        assert (command, path_flag) == ("push", "-p")
        assert settings == ("--timeout", "900", "--accelerator", "NvidiaTeslaT4")
        assert k._read_stage(Path(path)) == record
        return PUSH_SUCCESS

    monkeypatch.setattr(k, "_kaggle", push_cli)
    monkeypatch.setattr(k, "_require_cli", lambda: None)
    receipt = k.push(directory, tmp_path / "receipt.json")
    assert receipt == record | {"kernel_version": 3}

    def run_fixture(output, *, device):
        assert device == "cuda"
        output.mkdir()
        (output / "checkpoint.json").write_bytes(b"{}")
        (output / "run.json").write_bytes(b'{"purpose":"synthetic_fixture"}')

    monkeypatch.setitem(
        sys.modules, "finmath.training.mlp_fixture", SimpleNamespace(run_fixture=run_fixture)
    )
    output = tmp_path / "working"
    monkeypatch.setattr(sys, "argv", [str(directory / k.CODE), "--output", str(output)])
    k.run_staged(k._identity(record))
    with ZipFile(output / k.RESULT) as archive:
        assert json.loads(archive.read(k.PROVENANCE))["identity"] == k._identity(record)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"run_timeout_seconds": 901}, "timeout must be at most 900s"),
        ({"accelerator": "NvidiaL4"}, "requires NvidiaTeslaT4"),
        ({"docker_image": "some-image:latest"}, "requires an exact Kaggle Docker image digest"),
        ({"accelerator": None, "docker_image": IMAGE}, "image pin requires a GPU accelerator"),
        ({"runtime": RUNTIME}, "invalid fixture run settings"),
    ],
)
def test_gpu_fixture_rejects_invalid_settings(committed_sources, tmp_path, overrides, error):
    _, commit = committed_sources
    options = dict(accelerator="NvidiaTeslaT4", run_timeout_seconds=900) | overrides
    directory = tmp_path / "stage"
    with pytest.raises(ValueError, match=error):
        k.stage(directory, commit=commit, kernel=KERNEL, title=TITLE, **options)
    assert not directory.exists()


@pytest.fixture
def release_job(tmp_path, committed_sources):
    _, commit = committed_sources
    config = tmp_path / "training-job.json"
    job = {
        "source_commit": commit,
        "kernel": {
            "owner": "example",
            "slug": "replay-fixture",
            "title": TITLE,
            "accelerator": "NvidiaL4",
            "docker_image": IMAGE,
            "run_timeout_seconds": 21600,
        },
        "dataset": RELEASE | {"local_path": "local-only", "mount": MOUNT},
        "training": TRAINING | k.RECIPE,
        "runtime": RUNTIME,
        "tracking": False,
        "paths": {
            "stage": "release-stage",
            "receipt": "receipt.json",
            "results": "verified",
            "freeze": "freeze",
        },
        "wait_seconds": 21600,
    }
    config.write_text(json.dumps(job))
    return config, job


def test_default_prepares_and_validates_without_kaggle_or_trainer(
    release_job,
    tmp_path,
    monkeypatch,
    capsys,
):
    config, _ = release_job
    calls = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] == "torch" or name.split(".")[-1] == "kaggle_train":
            pytest.fail(f"unexpected training import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(SystemExit) as help_exit:
        workflow.main(["--help"])
    assert help_exit.value.code == 0
    assert "prepare (stage)" in capsys.readouterr().out

    def validate_release(directory, release):
        calls.append((directory, release))

    monkeypatch.setattr(k, "validate_release", validate_release)
    workflow.main(["--config", str(config)])
    record = json.loads(capsys.readouterr().out)
    path = tmp_path / "release-stage"
    assert record["release"] == RELEASE
    assert {key: record[key] for key in k.TRAINING_FIELDS} == TRAINING
    assert record["runtime"] == RUNTIME
    metadata = json.loads((path / k.METADATA).read_bytes())
    assert metadata["enable_gpu"] is True
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["dataset_sources"] == [RELEASE["dataset"] + "/17"]
    assert metadata["docker_image"] == IMAGE
    assert metadata["docker_image_pinning_type"] == "original"
    assert "local-only" not in (path / k.CODE).read_text()
    workflow.main(["--config", str(config), "validate"])
    assert json.loads(capsys.readouterr().out) == record
    assert calls == [(tmp_path / "local-only", RELEASE)] * 2


def test_training_metadata_example_matches_prepared_job(committed_sources, tmp_path, monkeypatch):
    _, commit = committed_sources
    templates = Path(__file__).resolve().parents[1] / "kaggle/templates"
    job = json.loads((templates / "training-job.json.example").read_bytes())
    job["source_commit"] = commit
    job["kernel"]["owner"] = "example"
    job["dataset"].update(RELEASE, local_path="release", mount=MOUNT)
    config = tmp_path / "training-job.json"
    config.write_text(json.dumps(job))

    # Use the real preparation path without requiring the full research dataset.
    monkeypatch.setattr(k, "validate_release", lambda directory, release: None)
    workflow.main(["--config", str(config), "prepare"])
    staged_metadata = json.loads((tmp_path / job["paths"]["stage"] / k.METADATA).read_bytes())

    example = (templates / "kernel-metadata.json.example").read_text()
    substitutions = {
        "REPLACE_WITH_TIM_KAGGLE_USERNAME": job["kernel"]["owner"],
        "REPLACE_WITH_KERNEL_SLUG": job["kernel"]["slug"],
        "REPLACE_WITH_KERNEL_TITLE_MATCHING_SLUG": job["kernel"]["title"],
        "REPLACE_WITH_DATASET_OWNER": RELEASE["dataset"].split("/")[0],
        "REPLACE_WITH_FROZEN_TRAIN_VALIDATION_SLUG": RELEASE["release_id"],
        "REPLACE_WITH_DATASET_VERSION": str(RELEASE["dataset_version"]),
    }
    for placeholder, value in substitutions.items():
        example = example.replace(placeholder, value)
    assert json.loads(example) == staged_metadata


def test_prepare_rejects_bad_config_before_local_or_remote_work(release_job, tmp_path):
    config, job = release_job
    job["training"]["epochs"] = 4
    config.write_text(json.dumps(job))
    with pytest.raises(ValueError, match="multiple of 5"):
        workflow.read_job(config)
    assert not (tmp_path / "release-stage").exists()


@pytest.mark.parametrize("error", ["local", "remote", None])
def test_release_submit_checks_local_and_published_exact_version(
    release_job,
    tmp_path,
    monkeypatch,
    error,
):
    config, _ = release_job
    job = workflow.read_job(config)
    calls = []
    bad_local = False

    def validate_release(path, release):
        assert (path, release) == (job.local_path, RELEASE)
        calls.append("local")
        if bad_local:
            raise ValueError("wrong local split")

    def read_cli(group, command, handle, *args):
        calls.append(group)
        assert (group, command, handle) == (
            "datasets",
            "download",
            "example/exogenous-release/17",
        )
        assert args == ("-f", "manifest.json", "-p", args[3], "--unzip", "-q")
        (Path(args[3]) / "manifest.json").write_bytes(b"wrong" if error == "remote" else MANIFEST)

    def push_cli(command, *args):
        calls.append(command)
        assert command == "push"
        assert args[-2:] == ("--accelerator", "NvidiaL4")
        assert k._read_stage(Path(args[1])) == record
        return PUSH_SUCCESS

    monkeypatch.setattr(k, "validate_release", validate_release)
    monkeypatch.setattr(k, "_run_cli", read_cli)
    monkeypatch.setattr(k, "_kaggle", push_cli)
    monkeypatch.setattr(k, "_require_cli", lambda: None)
    record = job.prepare()
    with pytest.raises(ValueError, match="local copy"):
        k.push(job.stage, job.receipt)
    bad_local = error == "local"
    if error is None:
        receipt = workflow._dispatch(job, "submit", Namespace())
        assert receipt == record | {"kernel_version": 3}
        assert calls == ["local", "local", "datasets", "push"]
    else:
        with pytest.raises(ValueError, match="wrong .*"):
            workflow._dispatch(job, "submit", Namespace())
        assert calls == ["local", "local"] + (["datasets"] if error == "remote" else [])
        assert not job.receipt.exists()
        assert not k._pending(job.receipt).exists()


@pytest.fixture
def submit_cli(release_job, tmp_path, monkeypatch, offline_tools):
    config, _ = release_job
    job = workflow.read_job(config)
    monkeypatch.setattr(k, "validate_release", lambda *_: None)
    monkeypatch.setattr(k, "_verify_published_release", lambda *_: None)
    monkeypatch.setattr(k, "_require_cli", lambda: None)
    monkeypatch.setattr(k, "_run_cli", offline_tools)
    record = job.prepare()

    # Run an offline stand-in for python -m kaggle through the real submit command.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PUSH_FAILURE", "")
    calls = tmp_path / "pushes"
    (tmp_path / "kaggle.py").write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:4] == ['kernels', 'push', '-p']\n"
        f"with Path({str(calls)!r}).open('a') as log: log.write('push\\n')\n"
        "if os.environ['PUSH_FAILURE'] == 'timeout': time.sleep(60)\n"
        "if os.environ['PUSH_FAILURE'] == 'nonzero': sys.exit('private diagnostic')\n"
        f"print({PUSH_SUCCESS!r})\n"
    )
    return ["--config", str(config)], job, record, calls


@pytest.mark.parametrize("failure", ["missing-executable", "unreadable-package"])
def test_submit_cli_retries_after_local_launch_failure(
    submit_cli, tmp_path, monkeypatch, capsys, failure
):
    args, job, record, calls = submit_cli
    with monkeypatch.context() as missing:
        if failure == "missing-executable":
            missing.setattr(k, "sys", SimpleNamespace(executable=str(tmp_path / "missing-python")))
        else:

            def unreadable_package():
                raise PermissionError("private diagnostic")

            missing.setattr(k, "_require_cli", unreadable_package)
        with pytest.raises(SystemExit) as failed:
            workflow.main([*args, "submit"])
    assert failed.value.code == 1
    message = capsys.readouterr().err
    assert "could not start" in message and "retry submit" in message
    assert "private diagnostic" not in message
    assert not job.receipt.exists()
    assert not k._pending(job.receipt).exists()
    assert not calls.exists()

    workflow.main([*args, "submit"])
    assert json.loads(capsys.readouterr().out) == record | {"kernel_version": 3}
    assert calls.read_text().splitlines() == ["push"]


@pytest.mark.parametrize("failure", ["nonzero", "timeout", "lost-output"])
def test_submit_cli_recovers_after_ambiguous_push(
    submit_cli, monkeypatch, offline_tools, capsys, failure
):
    args, job, record, calls = submit_cli
    monkeypatch.setenv("PUSH_FAILURE", failure)
    if failure == "timeout":
        monkeypatch.setattr(k, "_run_cli", lambda *args, **kw: offline_tools(*args, timeout=3))
    if failure == "lost-output":
        communicate = subprocess.Popen.communicate

        def lose_push_output(process, *args, **kwargs):
            output = communicate(process, *args, **kwargs)
            if process.args[1:5] == ["-m", "kaggle", "kernels", "push"]:
                raise OSError("private diagnostic")
            return output

        monkeypatch.setattr(subprocess.Popen, "communicate", lose_push_output)

    with pytest.raises(SystemExit) as failed:
        workflow.main([*args, "submit"])
    assert failed.value.code == 1
    message = capsys.readouterr().err
    assert not job.receipt.exists()
    assert "unconfirmed" in message and "recover" in message
    assert "private diagnostic" not in message
    assert k._read(k._pending(job.receipt)) == record
    with pytest.raises(SystemExit):
        workflow.main([*args, "submit"])
    assert "unconfirmed" in capsys.readouterr().err

    _mock_remote_version(monkeypatch, job.stage, changes={"docker_image": IMAGE})
    workflow.main([*args, "recover", "--version", "3"])
    assert json.loads(capsys.readouterr().out) == record | {"kernel_version": 3}
    assert calls.read_text().splitlines() == ["push"]


@pytest.mark.parametrize(
    "response",
    [
        "Kernel version successfully pushed.",
        PUSH_SUCCESS.replace("example/", "other/"),
        PUSH_SUCCESS + "The following are not valid dataset sources\n",
        None,
    ],
)
def test_push_without_confirmed_identity_does_not_write_receipt(
    staged, tmp_path, monkeypatch, response
):
    path, _ = staged
    attempted = []

    def submit(*args, **kwargs):
        attempted.append(args)
        if response is None:
            raise k._KaggleFailure("push", transient=True)
        return response

    monkeypatch.setattr(k, "_require_cli", lambda: None)
    monkeypatch.setattr(k, "_kaggle", submit)
    receipt = tmp_path / "submission.json"
    with pytest.raises(ValueError, match="unconfirmed"):
        k.push(path, receipt)
    with pytest.raises(ValueError, match="unconfirmed"):
        k.push(path, receipt)
    assert len(attempted) == 1
    assert not receipt.exists()
    assert k._pending(receipt).is_file()


@pytest.mark.parametrize("tamper", [k.CODE, k.METADATA, "code-and-record", "extra-file"])
def test_push_rejects_modified_stage(staged, tmp_path, tamper):
    path, record = staged
    if tamper == "code-and-record":
        code = path / k.CODE
        code.write_text(code.read_text() + "\n# altered after staging\n")
        (path / k.STAGE).write_text(json.dumps(record | {"script_sha256": k.sha256_file(code)}))
    else:
        (path / tamper).write_text("{}")
    with pytest.raises(ValueError):
        k.push(path, tmp_path / "submission.json")


def test_push_and_pull_exact_version(staged, tmp_path, monkeypatch):
    path, record = staged
    identity = k._identity(record)
    trainer = tmp_path / "trainer"
    trainer.mkdir()
    files = {
        "run.json": b'{"purpose":"synthetic_fixture"}',
        "checkpoint.json": b'{"weights":[]}',
    }
    for name, content in files.items():
        (trainer / name).write_bytes(content)
    result = tmp_path / k.RESULT
    k._pack_result(trainer, result, identity)
    calls = []
    statuses = iter(("RUNNING", "NEW_SCRIPT", "QUEUED", "RUNNING", "COMPLETE"))

    def kaggle(command, *args, **kwargs):
        calls.append((command, *args))
        if command == "push":
            assert args[0] == "-p"
            assert k._read_stage(Path(args[1])) == record
            return PUSH_SUCCESS
        assert args[0] == KERNEL + "/3"
        if command == "status":
            return f'{args[0]} has status "KernelWorkerStatus.{next(statuses)}"'
        if command == "logs":
            return "latest lines from version 3"
        assert command == "output" and args[1] == "-p"
        assert args[3] == "--file-pattern"
        shutil.copyfile(result, Path(args[2]) / k.RESULT)
        (Path(args[2]) / "replay-fixture.log").write_text("discarded log")
        return ""

    monkeypatch.setattr(k, "_kaggle", kaggle)
    monkeypatch.setattr(k, "_require_cli", lambda: None)
    delays = []
    monkeypatch.setattr(k, "time", SimpleNamespace(sleep=delays.append, monotonic=k.time.monotonic))
    receipt_path = tmp_path / "receipt.json"
    receipt = k.push(path, receipt_path)
    assert receipt == record | {"kernel_version": 3}
    assert k.status(receipt_path) == {"kernel": KERNEL + "/3", "status": "running"}
    assert k.logs(receipt_path) == "latest lines from version 3"
    verified = tmp_path / "verified"
    assert k.pull(receipt_path, verified) == receipt
    assert {path.name for path in verified.iterdir()} == {
        *files,
        k.PROVENANCE,
        "submission.json",
    }
    assert all((verified / name).read_bytes() == content for name, content in files.items())
    assert [call[0] for call in calls] == [
        "push",
        "status",
        "logs",
        "status",
        "status",
        "status",
        "status",
        "output",
    ]
    assert delays == [5, 10, 20]


def _mock_remote_version(monkeypatch, directory, *, changes=None, source=None):
    staged = json.loads((directory / k.METADATA).read_bytes())
    # Kaggle CLI 2.2.5 gives the script a slug-based filename and can omit the image digest.
    metadata = staged | {
        "code_file": "replay-fixture.py",
        "title": "Replay Fixture",
        "enable_tpu": False,
        "id_no": 1234,
        "keywords": [],
        "docker_image": "",
        "machine_shape": staged.get("machine_shape", "None"),
    }
    metadata.pop("docker_image_pinning_type", None)
    if changes:
        metadata.update(changes)

    def kaggle(command, handle, path_flag, path, metadata_flag):
        assert (command, handle, path_flag, metadata_flag) == (
            "pull",
            KERNEL + "/3",
            "-p",
            "--metadata",
        )
        root = Path(path)
        script = source if source is not None else (directory / k.CODE).read_bytes()
        (root / "replay-fixture.py").write_bytes(script)
        (root / k.METADATA).write_text(json.dumps(metadata))

    monkeypatch.setattr(k, "_kaggle", kaggle)


def test_recover_only_identical_remote_source(staged, tmp_path, monkeypatch):
    directory, record = staged
    _mock_remote_version(monkeypatch, directory, source=b"other script")
    receipt = tmp_path / "submission.json"
    k._write(k._pending(receipt), record)
    with pytest.raises(ValueError, match="remote version source differs"):
        k.recover(directory, receipt, version=3)
    assert not receipt.exists()

    _mock_remote_version(monkeypatch, directory)
    assert k.recover(directory, receipt, version=3) == record | {"kernel_version": 3}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "other/replay-fixture"),
        ("is_private", False),
        ("is_private", 1),
        ("enable_internet", True),
        ("enable_tpu", True),
        ("enable_gpu", False),
        ("machine_shape", "NvidiaL4"),
        ("competition_sources", ["example/competition"]),
        ("dataset_sources", ["example/other-dataset"]),
        ("docker_image", f"gcr.io/kaggle-gpu-images/python@sha256:{'a' * 64}"),
    ],
)
def test_recover_rejects_mismatched_gpu_fixture_metadata(
    committed_sources, tmp_path, monkeypatch, field, value
):
    _, commit = committed_sources
    directory = tmp_path / "stage"
    record = k.stage(
        directory,
        commit=commit,
        kernel=KERNEL,
        title=TITLE,
        accelerator="NvidiaTeslaT4",
        docker_image=IMAGE,
        run_timeout_seconds=900,
    )
    receipt = tmp_path / "receipt.json"
    _mock_remote_version(monkeypatch, directory, changes={field: value})
    with pytest.raises(ValueError, match=f"remote version metadata differs for {field}"):
        k.recover(directory, receipt, version=3)
    assert not receipt.exists()

    _mock_remote_version(monkeypatch, directory)
    assert k.recover(directory, receipt, version=3) == record | {"kernel_version": 3}


@pytest.mark.parametrize(
    ("source", "bad_manifest", "error"),
    [
        ("example/exogenous-release/17", False, None),
        ("example/exogenous-release", False, None),
        ("example/exogenous-release", True, "wrong manifest SHA256"),
        ("example/exogenous-release/18", False, "differs for dataset_sources"),
        ("example/another-release", False, "differs for dataset_sources"),
    ],
)
def test_release_recovery_requires_matching_source_and_checks_pin_for_slug_only(
    release_job, monkeypatch, source, bad_manifest, error
):
    config, _ = release_job
    job = workflow.read_job(config)
    monkeypatch.setattr(k, "validate_release", lambda path, release: None)
    record = job.prepare()
    _mock_remote_version(
        monkeypatch, job.stage, changes={"dataset_sources": [source], "docker_image": IMAGE}
    )
    checks = []

    def verify(release):
        checks.append(release)
        if bad_manifest:
            raise ValueError("published Kaggle dataset has a wrong manifest SHA256")

    monkeypatch.setattr(k, "_verify_published_release", verify)
    if error is None:
        assert k.recover(job.stage, job.receipt, version=3) == record | {"kernel_version": 3}
    else:
        with pytest.raises(ValueError, match=error):
            k.recover(job.stage, job.receipt, version=3)
        assert not job.receipt.exists()
    assert checks == ([RELEASE] if source == RELEASE["dataset"] else [])


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (None, "lacks a recognizable docker_image digest"),
        ("gcr.io/kaggle-gpu-images/python:latest", "lacks a recognizable docker_image digest"),
        ("sha256:" + "a" * 64, "differs for docker_image"),
    ],
)
def test_release_recovery_requires_observed_image(release_job, monkeypatch, image, error):
    config, _ = release_job
    job = workflow.read_job(config)
    monkeypatch.setattr(k, "validate_release", lambda path, release: None)
    job.prepare()
    _mock_remote_version(monkeypatch, job.stage, changes={"docker_image": image})

    with pytest.raises(ValueError, match=error):
        k.recover(job.stage, job.receipt, version=3)
    assert not job.receipt.exists()


@pytest.mark.parametrize("tamper", ["traversal", "hash", "identity", "incomplete"])
def test_invalid_archive_is_not_published(staged, tmp_path, monkeypatch, tamper):
    _, record = staged
    receipt = tmp_path / "receipt.json"
    k._write(receipt, record | {"kernel_version": 3})
    identity = k._identity(record)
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


@pytest.mark.training
def test_staged_fixture_runs_when_torch_is_available(staged, tmp_path):
    pytest.importorskip("torch")
    from finmath.training.fixture_audit import audit_fixture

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
        for name in ("run.json", "checkpoint.json"):
            payload = archive.read(name)
            assert hashlib.sha256(payload).hexdigest() == provenance["files"][name]["sha256"]
            (output / name).write_bytes(payload)
    assert json.loads((output / "run.json").read_bytes())["runtime"]["device"] == "cpu"
    report = audit_fixture(output)
    assert (report["split"], report["status"]) == ("fixture", "blocked")
    assert sum(row["status"] == "eligible" for row in report["model_candidates"]) == 1
    assert "unreported candidates" in report["blockers"]
