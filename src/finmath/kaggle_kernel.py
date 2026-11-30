"""Stage private training and pull the exact Kaggle kernel version.

AI assistance: OpenAI ChatGPT. Workflow adapted from incRED1bl/DL_HW
33a4966e646aad67fc3dc934a0f18a7424d83f11, kaggle/{kaggle_push.py,
kaggle_pull_output.py,run_pipeline.py}.
"""

import argparse
import ast
import base64
import io
import json
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from finmath.data_release import sha256_file

COMMON = (
    "__init__.py",
    "data_release.py",
    "finance/__init__.py",
    "finance/accounting.py",
    "finance/black_scholes.py",
    "kaggle_kernel.py",
    "mlp_checkpoint.py",
    "training/__init__.py",
    "training/mlp_fixture.py",
    "training/replay.py",
)
RELEASE = ("training_input.py", "training/kaggle_train.py", "training/tracking.py")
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
WIDTHS = (32, 64)
LEARNING_RATES = (0.0003, 0.001)
CHECKPOINT_EPOCHS = tuple(range(5, 101, 5))


def _json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        file.write(_json(value))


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
    fields = {
        "dataset": HANDLE,
        "release_id": r"[a-z0-9][a-z0-9-]*",
        "manifest_sha256": HASH,
        "generator_commit": COMMIT,
    }
    if not all(_matches(value.get(key), pattern) for key, pattern in fields.items()):
        raise ValueError("invalid release dataset, identity, commit or manifest SHA256")
    if value["release_id"] != value["dataset"].split("/")[1]:
        raise ValueError("release ID must match the dataset slug")
    return {key: value[key] for key in fields} | {
        "dataset_version": _positive(value.get("dataset_version"), "dataset version")
    }


def _git(*args: str) -> bytes:
    process = subprocess.run(
        ["git", "--no-replace-objects", *args], capture_output=True, timeout=30, check=False
    )
    if process.returncode:
        raise ValueError(f"Git could not read the committed source ({args[-1]})")
    return process.stdout


def _source_zip(commit: str, release: bool) -> str:
    if _git("cat-file", "-t", commit).strip() != b"commit":
        raise ValueError("source SHA must identify a Git commit")
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name in (*COMMON, *(RELEASE if release else ())):
            path = f"src/finmath/{name}"
            if not _git("ls-tree", commit, "--", path).startswith(b"100644 blob "):
                raise ValueError(f"missing regular source file in {commit}: {path}")
            archive.writestr(f"finmath/{name}", _git("cat-file", "blob", f"{commit}:{path}"))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _metadata(identity: dict, title: str) -> dict:
    if (
        not _matches(title, r"[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*")
        or not 5 <= len(title) <= 50
        or title.lower().replace(" ", "-") != identity["kernel"].split("/")[1]
    ):
        raise ValueError(
            "kernel slug must match the lowercased, hyphenated title (5–50 characters)"
        )
    release = identity["release"]
    return {
        "id": identity["kernel"],
        "title": title,
        "code_file": CODE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": release is not None,
        "enable_internet": False,
        "dataset_sources": [release["dataset"]] if release else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def stage(
    output: Path,
    *,
    commit: str,
    kernel: str,
    title: str,
    pin: Path | None = None,
    mount: Path | None = None,
    tracking: bool = False,
    epochs: int | None = None,
    width: int | None = None,
    learning_rate: float | None = None,
) -> dict:
    if not _matches(commit, COMMIT) or not _matches(kernel, HANDLE):
        raise ValueError("expected a full Git SHA and a Kaggle owner/kernel-slug")
    if (pin is None) != (mount is None):
        raise ValueError("release mode requires both --pin and --mount")
    if pin is None and (
        tracking or any(value is not None for value in (epochs, width, learning_rate))
    ):
        raise ValueError("tracking and checkpoint grid settings require release mode")
    identity = {
        "schema_version": 1,
        "run_id": uuid.uuid4().hex,
        "source_commit": commit,
        "kernel": kernel,
        "release": _release_pin(_read(pin)) if pin is not None else None,
        "epochs": None if pin is None else (100 if epochs is None else epochs),
        "width": None if pin is None else (32 if width is None else width),
        "learning_rate": None
        if pin is None
        else (0.001 if learning_rate is None else learning_rate),
        "mount": str(mount) if mount is not None else None,
        "tracking": tracking,
    }
    _validate_settings(identity)
    metadata = _metadata(identity, title)
    _new(output)
    source = _source_zip(commit, release=pin is not None)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "stage"
        staged.mkdir()
        code = staged / CODE
        code.write_text(
            "import base64\nimport sys\nfrom pathlib import Path\n"
            "from tempfile import TemporaryDirectory\n\n"
            f"IDENTITY = {identity!r}\n"
            f"SOURCE = {source!r}\n\n"
            "with TemporaryDirectory() as directory:\n"
            '    archive = Path(directory) / "source.zip"\n'
            "    archive.write_bytes(base64.b64decode(SOURCE))\n"
            "    sys.path.insert(0, str(archive))\n"
            "    from finmath.kaggle_kernel import run_staged\n"
            "    run_staged(IDENTITY)\n",
            encoding="utf-8",
        )
        record = identity | {"script_sha256": sha256_file(code)}
        _write(staged / METADATA, metadata)
        _write(staged / STAGE, record)
        _new(output)
        staged.rename(output)
    return record


def _result_paths(identity: dict, names: set[str]) -> set[str]:
    tracking = {name for name in names if _matches(name, WANDB)}
    if len(tracking) != int(identity["tracking"]):
        raise ValueError("unexpected number of W&B run files")
    if identity["release"] is None:
        return {"checkpoint.json", "run.json"} | tracking
    epochs = [f"epoch-{epoch:03d}" for epoch in CHECKPOINT_EPOCHS if epoch <= identity["epochs"]]
    return (
        {"training-summary.json"}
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


def run_staged(identity: dict) -> None:
    """Run the self-contained Python script uploaded by the Kaggle CLI."""
    parser = argparse.ArgumentParser(description="Run staged Kaggle training")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    options = parser.parse_args()
    _new(options.output / RESULT)
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        results = scratch / "results"
        if identity["release"] is None:
            from finmath.training.mlp_fixture import run_fixture

            run_fixture(results)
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
                epochs=identity["epochs"],
                width=identity["width"],
                learning_rate=identity["learning_rate"],
                device="cuda",
                tracking=identity["tracking"],
            )
        _pack_result(results, options.output / RESULT, identity)


def _validate_record(record: dict) -> dict:
    identity_fields = {
        "schema_version",
        "run_id",
        "source_commit",
        "kernel",
        "release",
        "epochs",
        "width",
        "learning_rate",
        "mount",
        "tracking",
        "script_sha256",
    }
    if (
        record.keys() - {"kernel_version"} != identity_fields
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or not _matches(record.get("run_id"), r"[0-9a-f]{32}")
        or not _matches(record.get("source_commit"), COMMIT)
        or not _matches(record.get("script_sha256"), HASH)
        or not _matches(record.get("kernel"), HANDLE)
        or type(record.get("tracking")) is not bool
    ):
        raise ValueError("invalid staged run identity")
    _validate_settings(record)
    return record


def _validate_settings(record: dict) -> None:
    release = record["release"]
    epochs, width, rate, mount = (
        record["epochs"],
        record["width"],
        record["learning_rate"],
        record["mount"],
    )
    if release is None:
        if any(value is not None for value in (epochs, width, rate, mount)) or record["tracking"]:
            raise ValueError("invalid fixture run settings")
        return
    if not isinstance(release, dict) or _release_pin(release) != release:
        raise ValueError("invalid staged release pin")
    if type(epochs) is not int or epochs not in CHECKPOINT_EPOCHS:
        raise ValueError("epochs must be a multiple of 5 in [5, 100]")
    if (
        type(width) is not int
        or width not in WIDTHS
        or type(rate) is not float
        or rate not in LEARNING_RATES
    ):
        raise ValueError("width and learning rate must be in the checkpoint grid")
    if (
        not isinstance(mount, str)
        or not Path(mount).is_relative_to("/kaggle/input")
        or Path(mount) == Path("/kaggle/input")
        or ".." in Path(mount).parts
    ):
        raise ValueError("mount must be an explicit directory under /kaggle/input")


def _read_stage(directory: Path) -> dict:
    record = _validate_record(_read(directory / STAGE))
    if "kernel_version" in record:
        raise ValueError("staged run already contains a version")
    code = directory / CODE
    if code.is_symlink() or not code.is_file() or sha256_file(code) != record["script_sha256"]:
        raise ValueError("staged script bytes differ from the recorded SHA256")
    # Bind the local provenance and hyperparameters to the exact uploaded source.
    line = next(
        (
            line
            for line in code.read_text(encoding="utf-8").splitlines()
            if line.startswith("IDENTITY = ")
        ),
        "",
    )
    try:
        _verify_identity({"identity": ast.literal_eval(line.removeprefix("IDENTITY = "))}, record)
    except (SyntaxError, ValueError) as error:
        raise ValueError("staged provenance differs from the staged script") from error
    metadata = _read(directory / METADATA)
    if _json(metadata) != _json(_metadata(record, metadata.get("title"))):
        raise ValueError("metadata differs from the staged private offline configuration")
    return record


class _KaggleFailure(ValueError):
    def __init__(self, command: str, transient: bool = False):
        super().__init__(f"Kaggle {command} failed")
        self.transient = transient


def _kaggle(*args: str, timeout: float = 120) -> str:
    try:
        installed = version("kaggle")
    except PackageNotFoundError:
        raise ValueError(
            "Kaggle CLI is required. Run with the locked Kaggle dependency group"
        ) from None
    release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", installed)
    if release is None or tuple(map(int, release.groups())) < (2, 2, 5):
        raise ValueError("Kaggle CLI 2.2.5 or newer is required for versioned kernel requests")
    try:
        process = subprocess.run(
            [sys.executable, "-m", "kaggle", "kernels", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise _KaggleFailure(args[0], transient=True) from None
    if process.returncode:
        transient = bool(
            re.search(
                r"\b(?:429|500|502|503|504|ConnectionError|ReadTimeout)\b",
                process.stderr + process.stdout,
            )
        )
        raise _KaggleFailure(args[0], transient)
    return process.stdout


def _prepare_receipt(directory: Path, output: Path) -> dict:
    record = _read_stage(directory)
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("submission receipt must be outside the staged directory")
    _new(output)
    return record


def _receipt(output: Path, record: dict, version: int) -> dict:
    receipt = record | {"kernel_version": version}
    _write(output, receipt)
    return receipt


def push(directory: Path, output: Path, *, run_timeout: int = 21600) -> dict:
    record = _prepare_receipt(directory, output)
    _positive(run_timeout, "run timeout")
    unconfirmed = "submission unconfirmed; check Kaggle and recover the actual version"
    with TemporaryDirectory() as temporary:
        snapshot = Path(temporary)
        for name in (STAGE, CODE, METADATA):
            shutil.copyfile(directory / name, snapshot / name)
        if _read_stage(snapshot) != record:
            raise ValueError("staged kernel changed before submission")
        arguments = ["push", "-p", temporary, "--timeout", str(run_timeout)]
        if record["release"] is not None:
            arguments += ["--accelerator", "NvidiaTeslaT4"]
        try:
            response = _kaggle(*arguments)
        except _KaggleFailure:
            raise ValueError(unconfirmed) from None
    versions = re.findall(
        rf"^Kernel version ([1-9]\d*) successfully pushed\. +Please check progress at "
        rf"https://(?:www\.)?kaggle\.com/code/{re.escape(record['kernel'])}/?$",
        response,
        re.M,
    )
    if (
        len(versions) != 1
        or "invalid dataset sources" in response.lower()
        or "not valid dataset sources" in response.lower()
    ):
        raise ValueError(unconfirmed)
    return _receipt(output, record, int(versions[0]))


def recover(directory: Path, output: Path, *, version: int) -> dict:
    record = _prepare_receipt(directory, output)
    _positive(version, "kernel version")
    with TemporaryDirectory() as temporary:
        _kaggle("pull", f"{record['kernel']}/{version}", "-p", temporary)
        code = Path(temporary) / (record["kernel"].split("/")[-1] + ".py")
        if code.is_symlink() or not code.is_file() or sha256_file(code) != record["script_sha256"]:
            raise ValueError("remote version source differs from the staged script")
    return _receipt(output, record, version)


def _wait_for_run(handle: str, wait_seconds: int) -> None:
    deadline = time.monotonic() + _positive(wait_seconds, "wait seconds")
    delay = 5
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            response = _kaggle("status", handle, timeout=min(remaining, 60))
        except _KaggleFailure as error:
            if not error.transient:
                raise
        else:
            match = re.search(
                rf'^{re.escape(handle)} has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"$',
                response,
                re.M,
            )
            if match is None:
                raise ValueError(f"Kaggle returned an unrecognized status for {handle}")
            state = match[1].lower()
            if state == "complete":
                return
            if state not in {"queued", "running", "pending", "cancel_requested"}:
                raise ValueError(f"Kaggle run {handle} ended with status {state}")
        time.sleep(max(0, min(delay, deadline - time.monotonic())))
        delay = min(delay * 2, 60)
    raise ValueError(f"timed out waiting for Kaggle run {handle}")


def _verify_identity(provenance: dict, receipt: dict) -> dict:
    identity = {
        key: value
        for key, value in receipt.items()
        if key not in {"kernel_version", "script_sha256"}
    }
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
        provenance = json.loads(provenance_bytes)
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
    receipt = _validate_record(_read(receipt_path))
    version = _positive(receipt.get("kernel_version"), "kernel version")
    handle = f"{receipt['kernel']}/{version}"
    _new(output)
    _wait_for_run(handle, wait_seconds)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        download = _download_result(handle, root)
        verified = root / "verified"
        verified.mkdir()
        _unpack_result(download, verified, receipt)
        _write(verified / "submission.json", receipt)
        _new(output)
        verified.rename(output)
    return receipt


def derive_run(directory: Path, output: Path, *, epoch: int) -> dict:
    """Create a downstream run.json from verified, unchanged Kaggle output."""
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("derived run.json must be outside the verified output directory")
    receipt = _validate_record(_read(directory / "submission.json"))
    version = _positive(receipt.get("kernel_version"), "kernel version")
    provenance = _read(directory / PROVENANCE)
    identity = _verify_identity(provenance, receipt)
    release = identity["release"]
    if release is None or epoch not in CHECKPOINT_EPOCHS or epoch > identity["epochs"]:
        raise ValueError("expected a checkpoint epoch from a verified train/validation result")
    candidate = directory / f"epoch-{epoch:03d}"
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError("candidate epoch directory is missing or is a symlink")
    for name in ("checkpoint.json", "run.json", "validation-pnl.json"):
        path = candidate / name
        _verify_file(path, provenance["files"][path.relative_to(directory).as_posix()])
    run = _read(candidate / "run.json")
    validation = _read(candidate / "validation-pnl.json")
    checkpoint_sha = sha256_file(candidate / "checkpoint.json")
    if (
        run.get("purpose") != "train_validation"
        or run.get("source_commit") != identity["source_commit"]
        or run.get("run_id") != identity["run_id"]
        or run.get("kaggle") != {"kernel": identity["kernel"], "kernel_version": None}
        or run.get("dataset_manifest_sha256") != release["manifest_sha256"]
        or run.get("checkpoint_epoch") != epoch
        or run.get("checkpoint_sha256") != checkpoint_sha
        or validation.get("split") != "validation"
        or validation.get("checkpoint_sha256") != checkpoint_sha
        or any(
            run["config"].get(key) != identity[key] for key in ("width", "epochs", "learning_rate")
        )
    ):
        raise ValueError("checkpoint, validation and run metadata disagree with the receipt")
    _new(output)
    run["kaggle"]["kernel_version"] = version
    _write(output, run)
    return {"output": str(output), "kernel": identity["kernel"], "kernel_version": version}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("stage", help="prepare a private kernel from a Git commit")
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--commit", required=True)
    prepare.add_argument("--kernel", required=True)
    prepare.add_argument("--title", required=True)
    prepare.add_argument("--pin", type=Path)
    prepare.add_argument("--mount", type=Path)
    prepare.add_argument("--tracking", action="store_true")
    prepare.add_argument("--epochs", type=int, choices=CHECKPOINT_EPOCHS)
    prepare.add_argument("--width", type=int, choices=WIDTHS)
    prepare.add_argument("--learning-rate", type=float, choices=LEARNING_RATES)
    prepare.set_defaults(function=stage)

    submit = commands.add_parser(
        "push", help="submit the staged script and record its exact version"
    )
    submit.add_argument("directory", type=Path)
    submit.add_argument("output", type=Path)
    submit.add_argument("--run-timeout", type=int, default=21600)
    submit.set_defaults(function=push)

    repair = commands.add_parser(
        "recover", help="recover a receipt for an already submitted version"
    )
    repair.add_argument("directory", type=Path)
    repair.add_argument("output", type=Path)
    repair.add_argument("--version", required=True, type=int)
    repair.set_defaults(function=recover)

    download = commands.add_parser("pull", help="wait for and verify one exact Kaggle version")
    download.add_argument("receipt_path", type=Path)
    download.add_argument("output", type=Path)
    download.add_argument("--wait-seconds", type=int, default=21600)
    download.set_defaults(function=pull)

    derive = commands.add_parser(
        "derive-run", help="write a versioned copy of verified run metadata"
    )
    derive.add_argument("directory", type=Path)
    derive.add_argument("output", type=Path)
    derive.add_argument("--epoch", type=int, choices=CHECKPOINT_EPOCHS, required=True)
    derive.set_defaults(function=derive_run)

    options = vars(parser.parse_args())
    function = options.pop("function")
    try:
        print(_json(function(**options)), end="")
    except (
        BadZipFile,
        KeyError,
        OSError,
        ValueError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as error:
        parser.exit(1, f"Kaggle workflow failed: {error}\n")


if __name__ == "__main__":
    main()
