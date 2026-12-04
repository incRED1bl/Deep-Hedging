"""Stage private training and pull the exact Kaggle kernel version.

AI assistance: OpenAI ChatGPT. Workflow adapted from incRED1bl/DL_HW
33a4966e646aad67fc3dc934a0f18a7424d83f11, kaggle/{kaggle_push.py,
kaggle_pull_output.py,run_pipeline.py}.
"""

import argparse
import base64
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from finmath import research_protocol
from finmath.data_release import parse_finite_json, sha256_file
from finmath.research_protocol import (
    CHECKPOINT_EPOCHS,
    RESOURCE,
    SOURCE,
    verify_committed_protocol,
)

if TYPE_CHECKING:
    from finmath.training.preflight import VerifiedTrainingRelease

RECIPE = research_protocol.RECIPE

LEGACY_COMMON = (
    "__init__.py",
    "data_release.py",
    "finance/__init__.py",
    "finance/_extended_black_scholes.py",
    "finance/accounting.py",
    "finance/black_scholes.py",
    "kaggle_kernel.py",
    "mlp_checkpoint.py",
    "training/__init__.py",
    "training/mlp_fixture.py",
    "training/replay.py",
)
PROTOCOL_FILES = ("research_protocol.py", "training/core.py", RESOURCE)
COMMON = (*LEGACY_COMMON, *PROTOCOL_FILES)
RELEASE = (
    "training_input.py",
    "training/kaggle_train.py",
    "training/preflight.py",
    "training/tracking.py",
)
HANDLE = r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]*"
COMMIT = r"[0-9a-f]{40}"
HASH = r"[0-9a-f]{64}"
WANDB = r"wandb/offline-run-[A-Za-z0-9_-]+/run-[A-Za-z0-9_-]+\.wandb"
CODE = "train.py"
METADATA = "kernel-metadata.json"
STAGE = "stage.json"
RESULT = "finmath-result.zip"
PROVENANCE = "provenance.json"
RESULT_LIMIT = 1 << 30
KAGGLE_CLI = "2.2.5"
# Kaggle CLI v2.2.5 documents these GPU machine shapes.
FIXTURE_GPU_ACCELERATOR = "NvidiaTeslaT4"
FIXTURE_GPU_TIMEOUT_LIMIT = 900
GPU_ACCELERATORS = (
    "NvidiaTeslaT4",
    "NvidiaTeslaA100",
    "NvidiaL4",
    "NvidiaL4X1",
    "NvidiaH100",
    "NvidiaRtxPro6000",
)
IMAGE = r"(?:[a-z0-9.-]+/)*[a-z0-9._-]+@sha256:[0-9a-f]{64}"
TRAINING_FIELDS = (
    "epochs",
    "width",
    "learning_rate",
    "seed",
    "batch_size",
    "risk_aversion",
    "commissions",
)
RUNTIME_FIELDS = ("python", "torch", "cuda", "numpy")
RECORD_ONLY = {"kernel_version", "script_sha256", "metadata_sha256"}
IDENTITY_FIELDS = {
    "schema_version",
    "run_id",
    "source_commit",
    "source_lock_sha256",
    "kernel",
    "title",
    "release",
    "mount",
    "tracking",
    "accelerator",
    "docker_image",
    "runtime",
    "run_timeout_seconds",
    *TRAINING_FIELDS,
}


def _json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    value = parse_finite_json(path.read_bytes(), source=path.name)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        file.write(_json(value))


def _write_once(path: Path, value: dict) -> None:
    # Publish a complete file exclusively, including when two submits race.
    with TemporaryDirectory(dir=path.parent) as temporary:
        candidate = Path(temporary) / "record.json"
        _write(candidate, value)
        os.link(candidate, path)


def _new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise ValueError(f"destination already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def _matches(value: object, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _release_pin(value: dict) -> dict:
    from finmath.training.preflight import validate_dataset_pin

    pin = validate_dataset_pin(value)
    if pin["release_id"] != pin["dataset"].split("/")[1]:
        raise ValueError("release ID must match the dataset slug")
    return dict(pin)


def _git(*args: str) -> bytes:
    process = subprocess.run(
        ["git", "--no-replace-objects", *args],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if process.returncode:
        raise ValueError(f"Git could not read the committed source ({args[-1]})")
    return process.stdout


def _source_zip(commit: str, release: bool, *, verify_protocol: bool) -> str:
    if _git("cat-file", "-t", commit).strip() != b"commit":
        raise ValueError("source SHA must identify a Git commit")
    # A packaged protocol alone can predate the shared reader and its source layout.
    modern = bool(_git("ls-tree", commit, "--", "src/finmath/research_protocol.py"))
    common = COMMON if modern else LEGACY_COMMON
    if modern or verify_protocol:
        protocol = _git("cat-file", "blob", f"{commit}:{SOURCE}")
        verify_committed_protocol(protocol)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in (*common, *(RELEASE if release else ())):
            path = f"src/finmath/{name}"
            tree = _git("ls-tree", commit, "--", path)
            if name == RESOURCE:
                if (
                    not tree.startswith(b"120000 blob ")
                    or _git("cat-file", "blob", f"{commit}:{path}") != f"../../{SOURCE}".encode()
                ):
                    raise ValueError(f"{path}: expected a link to the canonical research protocol")
                data = protocol
            else:
                if not tree.startswith(b"100644 blob "):
                    raise ValueError(f"missing regular source file in {commit}: {path}")
                data = _git("cat-file", "blob", f"{commit}:{path}")
            archive.writestr(ZipInfo(f"finmath/{name}"), data)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _versioned_dataset(release: dict) -> str:
    return f"{release['dataset']}/{release['dataset_version']}"


def _metadata(identity: dict) -> dict:
    title = identity["title"]
    if (
        not _matches(title, r"[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*")
        or not 5 <= len(title) <= 50
        or title.lower().replace(" ", "-") != identity["kernel"].split("/")[1]
    ):
        raise ValueError(
            "kernel slug must match the lowercased, hyphenated title (5–50 characters)"
        )
    release = identity["release"]
    accelerator = identity["accelerator"]
    metadata = {
        "id": identity["kernel"],
        "title": title,
        "code_file": CODE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accelerator is not None,
        "enable_internet": False,
        "dataset_sources": [_versioned_dataset(release)] if release else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if accelerator is not None:
        metadata["machine_shape"] = accelerator
    if identity["docker_image"] is not None:
        metadata.update(
            docker_image_pinning_type="original",
            docker_image=identity["docker_image"],
        )
    return metadata


def _source_lock_hash(commit: str) -> str:
    return sha256(_git("cat-file", "blob", f"{commit}:uv.lock")).hexdigest()


def _render_code(identity: dict) -> str:
    commit = identity["source_commit"]
    release = identity["release"] is not None
    runtime_only = not release and identity["runtime"] is not None
    source = _source_zip(commit, release=release or runtime_only, verify_protocol=release)
    # Older commits must fail at dispatch instead of starting their ungated training fixture.
    entrypoint = (
        "run_staged(IDENTITY, runtime_only=True)" if runtime_only else "run_staged(IDENTITY)"
    )
    canonical = json.loads(_json(identity))
    return (
        "import base64\nimport sys\nfrom pathlib import Path\n"
        "from tempfile import TemporaryDirectory\n\n"
        f"IDENTITY = {canonical!r}\n"
        f"SOURCE = {source!r}\n\n"
        "with TemporaryDirectory() as directory:\n"
        '    archive = Path(directory) / "source.zip"\n'
        "    archive.write_bytes(base64.b64decode(SOURCE))\n"
        "    sys.path.insert(0, str(archive))\n"
        "    from finmath.kaggle_kernel import run_staged\n"
        f"    {entrypoint}\n"
    )


def stage(
    output: Path,
    *,
    commit: str,
    kernel: str,
    title: str,
    pin: Path | dict | None = None,
    mount: Path | None = None,
    tracking: bool = False,
    training: dict | None = None,
    runtime: dict | None = None,
    accelerator: str | None = None,
    docker_image: str | None = None,
    run_timeout_seconds: int = 21600,
) -> dict:
    if not _matches(commit, COMMIT) or not _matches(kernel, HANDLE):
        raise ValueError("expected a full Git SHA and a Kaggle owner/kernel-slug")
    if (pin is None) != (mount is None):
        raise ValueError("release mode requires both a pin and a mount")
    if training is None and pin is None:
        training = dict.fromkeys(TRAINING_FIELDS)
    if not isinstance(training, dict) or set(training) != set(TRAINING_FIELDS):
        raise ValueError("expected the complete training settings")
    identity = {
        "schema_version": 2,
        "run_id": uuid.uuid4().hex,
        "source_commit": commit,
        "source_lock_sha256": _source_lock_hash(commit),
        "kernel": kernel,
        "title": title,
        "release": _release_pin(_read(pin) if isinstance(pin, Path) else pin)
        if pin is not None
        else None,
        "mount": str(mount) if mount is not None else None,
        "tracking": tracking,
        "accelerator": accelerator,
        "docker_image": docker_image,
        "runtime": runtime,
        "run_timeout_seconds": run_timeout_seconds,
        **training,
    }
    _validate_settings(identity)
    metadata = _metadata(identity)
    _new(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "stage"
        staged.mkdir()
        code = staged / CODE
        code.write_text(_render_code(identity), encoding="utf-8")
        _write(staged / METADATA, metadata)
        record = identity | {
            "script_sha256": sha256_file(code),
            "metadata_sha256": sha256_file(staged / METADATA),
        }
        _write(staged / STAGE, record)
        _new(output)
        staged.rename(output)
    return record


def _training_settings(record: dict) -> dict:
    return {key: record[key] for key in TRAINING_FIELDS}


def validate_release(directory: Path, release: dict) -> "VerifiedTrainingRelease":
    from finmath.training.preflight import preflight_training_release

    with TemporaryDirectory() as temporary:
        pin = Path(temporary) / "artifact-pin.json"
        _write(pin, release)
        return preflight_training_release(
            directory,
            pin,
            expected_dataset=release["dataset"],
            expected_version=release["dataset_version"],
        )


def _result_paths(identity: dict, names: set[str]) -> set[str]:
    tracking = {name for name in names if _matches(name, WANDB)}
    if len(tracking) != int(identity["tracking"]):
        raise ValueError("unexpected number of W&B run files")
    if identity["release"] is None:
        if identity["runtime"] is not None:
            return {"run.json"}
        return {"checkpoint.json", "run.json"} | tracking
    epochs = [f"epoch-{epoch:03d}" for epoch in CHECKPOINT_EPOCHS if epoch <= identity["epochs"]]
    return (
        {"training-summary.json", "epochs.jsonl"}
        | tracking
        | {
            f"{epoch}/{name}"
            for epoch in epochs
            for name in ("checkpoint.json", "run.json", "validation-pnl.json")
        }
    )


def _pack_result(root: Path, output: Path, identity: dict) -> None:
    # The W&B SDK can create debug links and ancillary metadata outside the run stream.
    paths = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and (
            not path.relative_to(root).is_relative_to("wandb")
            or _matches(path.relative_to(root).as_posix(), WANDB)
        )
    }
    if paths.keys() != _result_paths(identity, set(paths)):
        raise ValueError("trainer output is missing or contains unexpected files")
    if sum(path.stat().st_size for path in paths.values()) > RESULT_LIMIT:
        raise ValueError("trainer outputs exceed the Kaggle result size limit")
    manifest = {
        "identity": identity,
        "files": {
            name: {"size": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in sorted(paths.items())
        },
    }
    _new(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        archive_path = Path(temporary) / RESULT
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(PROVENANCE, _json(manifest))
            for name, path in sorted(paths.items()):
                archive.write(path, name)
        _new(output)
        archive_path.rename(output)


def run_staged(identity: dict, *, runtime_only: bool = False) -> None:
    """Run the self-contained Python script uploaded by the Kaggle CLI."""
    parser = argparse.ArgumentParser(description="Run staged Kaggle training")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    options = parser.parse_args()
    if runtime_only != (identity["release"] is None and identity["runtime"] is not None):
        raise ValueError("runtime probe must use the runtime-only entrypoint")
    _new(options.output / RESULT)
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        results = scratch / "results"
        if runtime_only:
            from finmath.training.kaggle_train import _runtime

            _, observed = _runtime(
                "cuda", **{f"expected_{key}": value for key, value in identity["runtime"].items()}
            )
            results.mkdir()
            _write(results / "run.json", {"purpose": "runtime_probe", "runtime": observed})
        elif identity["release"] is None:
            from finmath.training.mlp_fixture import run_fixture

            run_fixture(results, device="cuda" if identity["accelerator"] else "cpu")
        else:
            from finmath.training.kaggle_train import run_training

            pin = scratch / "artifact-pin.json"
            _write(pin, identity["release"])
            run_training(
                Path(identity["mount"]),
                pin,
                results,
                source_commit=identity["source_commit"],
                kernel=identity["kernel"],
                run_id=identity["run_id"],
                device="cuda",
                tracking=identity["tracking"],
                expected_dataset=identity["release"]["dataset"],
                expected_version=identity["release"]["dataset_version"],
                **_training_settings(identity),
                **{f"expected_{key}": value for key, value in identity["runtime"].items()},
            )
        _pack_result(results, options.output / RESULT, identity)


def _validate_record(record: dict) -> dict:
    if (
        record.keys() - {"kernel_version"} != IDENTITY_FIELDS | {"script_sha256", "metadata_sha256"}
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 2
        or not _matches(record.get("run_id"), r"[0-9a-f]{32}")
        or not _matches(record.get("source_commit"), COMMIT)
        or not _matches(record.get("source_lock_sha256"), HASH)
        or not _matches(record.get("script_sha256"), HASH)
        or not _matches(record.get("metadata_sha256"), HASH)
        or not _matches(record.get("kernel"), HANDLE)
        or type(record.get("tracking")) is not bool
    ):
        raise ValueError("invalid staged run identity")
    _validate_settings(record)
    _metadata(record)
    return record


def _validate_settings(record: dict) -> None:
    _positive(record["run_timeout_seconds"], "run timeout")
    release = record["release"]
    settings = _training_settings(record)
    mount, runtime = record["mount"], record["runtime"]
    accelerator, image = record["accelerator"], record["docker_image"]
    if release is None:
        if any(value is not None for value in (*settings.values(), mount)) or record["tracking"]:
            raise ValueError("invalid fixture run settings")
        if accelerator is None:
            if image is not None or runtime is not None:
                raise ValueError("fixture image pin requires a GPU accelerator")
            return
        if accelerator != FIXTURE_GPU_ACCELERATOR:
            raise ValueError(f"GPU fixture requires {FIXTURE_GPU_ACCELERATOR}")
        if record["run_timeout_seconds"] > FIXTURE_GPU_TIMEOUT_LIMIT:
            raise ValueError(f"GPU fixture timeout must be at most {FIXTURE_GPU_TIMEOUT_LIMIT}s")
        if image is not None and not _matches(image, IMAGE):
            raise ValueError("fixture image pin requires an exact Kaggle Docker image digest")
        if runtime is None:
            return
        if image is None:
            raise ValueError("invalid fixture run settings: runtime probe requires an image digest")
    else:
        if not isinstance(release, dict) or _release_pin(release) != release:
            raise ValueError("invalid staged release pin")
        if accelerator not in GPU_ACCELERATORS:
            raise ValueError(
                f"accelerator must be a supported Kaggle GPU: {', '.join(GPU_ACCELERATORS)}"
            )
        if not _matches(image, IMAGE):
            raise ValueError("release requires an exact Kaggle Docker image digest")
        if (
            not isinstance(mount, str)
            or not Path(mount).is_relative_to("/kaggle/input")
            or Path(mount) == Path("/kaggle/input")
            or ".." in Path(mount).parts
        ):
            raise ValueError("mount must be an explicit directory under /kaggle/input")
        from finmath.training.preflight import validate_training_config

        validate_training_config(**settings)

    from finmath.training.preflight import validate_runtime_pins

    if not isinstance(runtime, dict) or set(runtime) != set(RUNTIME_FIELDS):
        raise ValueError("expected exact Python, PyTorch, NumPy and CUDA runtime versions")
    validate_runtime_pins(
        python=runtime["python"],
        pytorch=runtime["torch"],
        numpy=runtime["numpy"],
        cuda=runtime["cuda"],
        require_cuda=True,
    )


def _identity(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in RECORD_ONLY}


def _read_stage(directory: Path) -> dict:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected a regular staging directory")
    if {entry.name for entry in directory.iterdir()} != {STAGE, CODE, METADATA}:
        raise ValueError("staged directory must contain exactly the expected files")
    record = _validate_record(_read(directory / STAGE))
    if "kernel_version" in record:
        raise ValueError("staged run already contains a version")
    code = directory / CODE
    metadata = directory / METADATA
    if code.is_symlink() or not code.is_file() or sha256_file(code) != record["script_sha256"]:
        raise ValueError("staged script bytes differ from the recorded SHA256")
    expected_metadata = _json(_metadata(record)).encode("utf-8")
    if (
        metadata.is_symlink()
        or not metadata.is_file()
        or metadata.read_bytes() != expected_metadata
        or sha256(expected_metadata).hexdigest() != record["metadata_sha256"]
    ):
        raise ValueError("metadata differs from the staged private offline configuration")
    if (
        _source_lock_hash(record["source_commit"]) != record["source_lock_sha256"]
        or sha256(code.read_bytes()).digest()
        != sha256(_render_code(_identity(record)).encode("utf-8")).digest()
    ):
        raise ValueError("staged script or lock hash differs from the committed snapshot")
    return record


def validate(
    directory: Path,
    *,
    local_path: Path | None = None,
    check_identity: Callable[[dict], None] | None = None,
) -> dict:
    record = _read_stage(directory)
    if check_identity is not None:
        check_identity(record)
    if record["release"] is not None:
        if local_path is None:
            raise ValueError("a local copy of the exact release is required for preflight")
        validate_release(local_path, record["release"])
    return record


class _KaggleFailure(ValueError):
    def __init__(self, command: str, transient: bool = False):
        super().__init__(f"Kaggle {command} failed")
        self.transient = transient


class _KaggleNotStarted(ValueError):
    """Local dependency or launch failure before the CLI can submit."""


def _require_cli() -> None:
    try:
        installed = version("kaggle")
    except PackageNotFoundError:
        installed = None
    if installed != KAGGLE_CLI:
        raise _KaggleNotStarted(f"run with the locked Kaggle dependency group (CLI {KAGGLE_CLI})")


def _run_cli(group: str, *args: str, timeout: float = 120) -> str:
    try:
        _require_cli()
        process = subprocess.Popen(
            [sys.executable, "-m", "kaggle", group, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        raise _KaggleNotStarted(f"could not start Kaggle CLI ({type(error).__name__})") from None
    with process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            raise _KaggleFailure(f"{group} {args[0]}", transient=True) from None
        except BaseException:
            process.kill()
            raise
    if process.returncode:
        transient = bool(
            re.search(
                r"\b(?:429|500|502|503|504|ConnectionError|ReadTimeout)\b",
                stderr + stdout,
            )
        )
        raise _KaggleFailure(f"{group} {args[0]}", transient)
    return stdout


def _kaggle(*args: str, timeout: float = 120) -> str:
    return _run_cli("kernels", *args, timeout=timeout)


def _verify_published_release(release: dict) -> None:
    handle = _versioned_dataset(release)
    for delay in (1, 2, None):
        with TemporaryDirectory() as temporary:
            try:
                _run_cli(
                    "datasets",
                    "download",
                    handle,
                    "-f",
                    "manifest.json",
                    "-p",
                    temporary,
                    "--unzip",
                    "-q",
                )
            except _KaggleFailure as error:
                if not error.transient or delay is None:
                    raise
            else:
                manifest = Path(temporary) / "manifest.json"
                if (
                    manifest.is_symlink()
                    or not manifest.is_file()
                    or sha256_file(manifest) != release["manifest_sha256"]
                ):
                    raise ValueError(
                        f"published Kaggle dataset {handle} has a wrong manifest SHA256"
                    )
                return
        time.sleep(delay)


def _prepare_receipt(directory: Path, output: Path) -> dict:
    record = _read_stage(directory)
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("submission receipt must be outside the staged directory")
    _new(output)
    return record


def _receipt(output: Path, record: dict, version_number: int) -> dict:
    receipt = record | {"kernel_version": version_number}
    _write_once(output, receipt)
    return receipt


def _pending(output: Path) -> Path:
    return output.with_name(output.name + ".pending")


def push(
    directory: Path,
    output: Path,
    *,
    local_path: Path | None = None,
    check_identity: Callable[[dict], None] | None = None,
) -> dict:
    record = _prepare_receipt(directory, output)
    if check_identity is not None:
        check_identity(record)
    unconfirmed = (
        "submission unconfirmed; check the kernel version history and run "
        "recover --version <actual-version> using the same staged package and receipt path"
    )
    pending = _pending(output)
    if pending.exists() or pending.is_symlink():
        raise ValueError(unconfirmed)
    if record["release"] is not None:
        if local_path is None:
            raise ValueError("a local copy of the exact release is required for preflight")
        validate_release(local_path, record["release"])
        _verify_published_release(record["release"])
    with TemporaryDirectory() as temporary:
        snapshot = Path(temporary)
        for name in (STAGE, CODE, METADATA):
            shutil.copyfile(directory / name, snapshot / name)
        if _read_stage(snapshot) != record:
            raise ValueError("staged kernel changed before submission")
        try:
            _write_once(pending, record)
        except FileExistsError:
            raise ValueError(unconfirmed) from None
        arguments = [
            "push",
            "-p",
            temporary,
            "--timeout",
            str(record["run_timeout_seconds"]),
        ]
        if record["accelerator"] is not None:
            arguments += ["--accelerator", record["accelerator"]]
        try:
            response = _kaggle(*arguments)
        except _KaggleNotStarted as error:
            pending.unlink()
            raise ValueError(f"{error}. Fix the local environment and retry submit.") from None
        except (_KaggleFailure, OSError):
            raise ValueError(unconfirmed) from None
    versions = re.findall(
        rf"^Kernel version ([1-9]\d*) successfully pushed\. +Please check progress at "
        rf"https://(?:www\.)?kaggle\.com/code/{re.escape(record['kernel'])}/?$",
        response,
        re.MULTILINE,
    )
    if (
        len(versions) != 1
        or "invalid dataset sources" in response.lower()
        or "not valid dataset sources" in response.lower()
    ):
        raise ValueError(unconfirmed)
    try:
        return _receipt(output, record, int(versions[0]))
    except OSError:
        raise ValueError(unconfirmed) from None


def recover(
    directory: Path,
    output: Path,
    *,
    version: int,
    check_identity: Callable[[dict], None] | None = None,
) -> dict:
    record = _prepare_receipt(directory, output)
    if check_identity is not None:
        check_identity(record)
    _positive(version, "kernel version")
    pending = _pending(output)
    if (pending.exists() or pending.is_symlink()) and _read(pending) != record:
        raise ValueError("staged identity differs from the unconfirmed submission")
    receipt = record | {"kernel_version": version}
    metadata, code_name = _remote_version(receipt)
    _check_remote_metadata(receipt, metadata, code_name, verify_published_release=True)
    return _receipt(output, record, version)


def _check_remote_metadata(
    receipt: dict,
    metadata: dict,
    code_name: str,
    *,
    verify_published_release: bool = False,
) -> None:
    expected = _metadata(receipt) | {"code_file": code_name, "enable_tpu": False}
    fields = (
        "id",
        "code_file",
        "language",
        "kernel_type",
        "is_private",
        "enable_internet",
        "enable_gpu",
        "enable_tpu",
        "competition_sources",
        "kernel_sources",
        "model_sources",
    )
    if receipt["accelerator"] is not None:
        fields += ("machine_shape",)
    for field in fields:
        actual, wanted = metadata.get(field), expected[field]
        if type(actual) is not type(wanted) or actual != wanted:
            raise ValueError(f"remote version metadata differs for {field}")

    _check_observed_image(receipt, metadata.get("docker_image"))

    sources, release = metadata.get("dataset_sources"), receipt["release"]
    if sources != expected["dataset_sources"]:
        if release is None or sources != [release["dataset"]]:
            raise ValueError("remote version metadata differs for dataset_sources")
        # A slug-only response cannot attest which version the kernel mounted.
        if verify_published_release:
            _verify_published_release(release)


def _versioned_kernel(receipt: dict) -> str:
    version_number = _positive(receipt.get("kernel_version"), "kernel version")
    return f"{receipt['kernel']}/{version_number}"


SERVER_IMAGE = "server-image.json"


def _remote_version(receipt: dict) -> tuple[dict, str]:
    handle = _versioned_kernel(receipt)
    with TemporaryDirectory() as temporary:
        _kaggle("pull", handle, "-p", temporary, "--metadata")
        root = Path(temporary)
        code = root / (receipt["kernel"].split("/")[-1] + ".py")
        if code.is_symlink() or not code.is_file() or sha256_file(code) != receipt["script_sha256"]:
            raise ValueError("remote version source differs from the staged script")
        return _read(root / METADATA), code.name


def _check_observed_image(receipt: dict, image: object) -> None:
    requested = receipt["docker_image"]
    if requested is None:
        return
    if _matches(image, IMAGE):
        observed = image.rsplit("@", 1)[1]
    elif _matches(image, rf"sha256:{HASH}"):
        observed = image
    else:
        observed = None
    if observed is None:
        if receipt["runtime"] is not None:
            raise ValueError("remote version metadata lacks a recognizable docker_image digest")
    elif requested.rsplit("@", 1)[1] != observed:
        raise ValueError(
            f"remote version metadata differs for docker_image: requested {requested}, "
            f"observed {image}"
        )


def verify_server_image(directory: Path, receipt: dict, provenance: bytes) -> dict:
    evidence = _read(directory / SERVER_IMAGE)
    if (
        evidence.keys() != {"kernel", "docker_image", "provenance_sha256"}
        or evidence["kernel"] != _versioned_kernel(receipt)
        or evidence["provenance_sha256"] != sha256(provenance).hexdigest()
    ):
        raise ValueError("server image evidence differs from the submission or result provenance")
    _check_observed_image(receipt, evidence["docker_image"])
    return evidence


def read_receipt(receipt_path: Path) -> dict:
    receipt = _validate_record(_read(receipt_path))
    _versioned_kernel(receipt)
    return receipt


def _status(handle: str, *, timeout: float = 60) -> dict:
    response = _kaggle("status", handle, timeout=timeout)
    match = re.search(
        rf'^{re.escape(handle)} has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"$',
        response,
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"Kaggle returned an unrecognized status for {handle}")
    result = {"kernel": handle, "status": match[1].lower()}
    # Kaggle CLI prints the API failure message after the version-specific status.
    detail = re.fullmatch(
        r'Failure message: "(.+)"\s*', response[match.end() :].lstrip("\r\n"), re.DOTALL
    )
    if detail is not None and detail[1].strip():
        result["failure_message"] = detail[1]
    return result


def status(receipt_path: Path) -> dict:
    return _status(_versioned_kernel(read_receipt(receipt_path)))


def logs(receipt_path: Path) -> str:
    return _kaggle("logs", _versioned_kernel(read_receipt(receipt_path)))


def _wait_for_run(handle: str, wait_seconds: int) -> None:
    deadline = time.monotonic() + _positive(wait_seconds, "wait seconds")
    delay = 5
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            state = _status(handle, timeout=min(remaining, 60))["status"]
        except _KaggleFailure as error:
            if not error.transient:
                raise
        else:
            if state == "complete":
                return
            if state not in {"new_script", "queued", "running", "pending", "cancel_requested"}:
                raise ValueError(f"Kaggle run {handle} ended with status {state}")
        time.sleep(max(0, min(delay, deadline - time.monotonic())))
        delay = min(delay * 2, 60)
    raise ValueError(f"timed out waiting for Kaggle run {handle}")


def _verify_identity(provenance: dict, receipt: dict) -> dict:
    identity = _identity(receipt)
    if _json(provenance["identity"]) != _json(identity):
        raise ValueError("Kaggle output identity differs from the submission receipt")
    return identity


def _verify_file(path: Path, entry: dict) -> None:
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != entry["size"]
        or sha256_file(path) != entry["sha256"]
    ):
        raise ValueError(f"Kaggle result has a wrong file size or SHA256: {path.name}")


def _unpack_result(path: Path, destination: Path, receipt: dict) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Kaggle did not return {RESULT}")
    with ZipFile(path) as archive:
        entries = archive.infolist()
        manifest = archive.getinfo(PROVENANCE)
        if (
            len(entries) != len({entry.filename for entry in entries})
            or any(entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) for entry in entries)
            or manifest.file_size > 1 << 20
            or sum(entry.file_size for entry in entries) > RESULT_LIMIT
        ):
            raise ValueError("invalid Kaggle result archive structure")
        provenance_bytes = archive.read(manifest)
        provenance = parse_finite_json(provenance_bytes, source=PROVENANCE)
        identity = _verify_identity(provenance, receipt)
        files = provenance["files"]
        names = {entry.filename for entry in entries} - {PROVENANCE}
        if names != _result_paths(identity, names) or names != files.keys():
            raise ValueError("Kaggle result names differ from the expected inventory")
        for name in sorted(names):
            entry = archive.getinfo(name)
            if entry.file_size <= 0 or entry.file_size != files[name]["size"]:
                raise ValueError(f"Kaggle result has a wrong file size: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("xb") as file:
                shutil.copyfileobj(source, file)
            _verify_file(target, files[name])
        (destination / PROVENANCE).write_bytes(provenance_bytes)


def _download_result(handle: str, directory: Path) -> Path:
    for attempt, delay in enumerate((1, 2, None)):
        target = directory / f"download-{attempt}"
        target.mkdir()
        try:
            _kaggle(
                "output",
                handle,
                "-p",
                str(target),
                "--file-pattern",
                rf"^{re.escape(RESULT)}$",
                "-q",
                timeout=600,
            )
        except _KaggleFailure as error:
            if not error.transient or delay is None:
                raise
            time.sleep(delay)
        else:
            return target / RESULT
    raise AssertionError("download retries exhausted")


def pull(receipt_path: Path, output: Path, *, wait_seconds: int = 21600) -> dict:
    receipt = read_receipt(receipt_path)
    handle = _versioned_kernel(receipt)
    _new(output)
    _wait_for_run(handle, wait_seconds)
    server_image = None
    if receipt["runtime"] is not None:
        metadata, code_name = _remote_version(receipt)
        _check_remote_metadata(receipt, metadata, code_name)
        server_image = metadata["docker_image"]
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        download = _download_result(handle, root)
        verified = root / "verified"
        verified.mkdir()
        _unpack_result(download, verified, receipt)
        _write(verified / "submission.json", receipt)
        if receipt["runtime"] is not None:
            _write(
                verified / SERVER_IMAGE,
                {
                    "kernel": handle,
                    "docker_image": server_image,
                    "provenance_sha256": sha256_file(verified / PROVENANCE),
                },
            )
            if receipt["release"] is not None:
                from finmath.training_artifacts import verify_results

                verify_results(verified, receipt_path)
            else:
                from finmath.training_artifacts import verify_runtime_probe

                verify_runtime_probe(verified, receipt_path)
        _new(output)
        verified.rename(output)
    return receipt


def derive_run(directory: Path, output: Path, *, epoch: int, receipt_path: Path) -> dict:
    from finmath.training_artifacts import derive_run as derive

    return derive(directory, output, epoch=epoch, receipt_path=receipt_path)


if __name__ == "__main__":
    from finmath.kaggle_job import main

    main()
