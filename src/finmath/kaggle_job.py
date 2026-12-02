"""Prepare, submit or inspect one pinned Kaggle training job."""

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from finmath import kaggle_kernel as kernel

CONFIG_KEYS = {
    "source_commit",
    "kernel",
    "dataset",
    "training",
    "runtime",
    "tracking",
    "paths",
    "wait_seconds",
}
KERNEL_KEYS = {
    "owner",
    "slug",
    "title",
    "accelerator",
    "docker_image",
    "run_timeout_seconds",
}
DATASET_KEYS = {
    "dataset",
    "dataset_version",
    "release_id",
    "manifest_sha256",
    "generator_commit",
    "local_path",
    "mount",
}
PATH_KEYS = {"stage", "receipt", "results", "freeze"}


@dataclass(frozen=True)
class Job:
    source_commit: str
    kernel: str
    title: str
    release: dict
    local_path: Path
    mount: Path
    training: dict
    runtime: dict
    tracking: bool
    accelerator: str
    docker_image: str
    run_timeout_seconds: int
    wait_seconds: int
    stage: Path
    receipt: Path
    results: Path
    freeze: Path

    def check_identity(self, record: dict) -> None:
        expected = {
            "source_commit": self.source_commit,
            "kernel": self.kernel,
            "title": self.title,
            "release": self.release,
            "mount": str(self.mount),
            "runtime": self.runtime,
            "tracking": self.tracking,
            "accelerator": self.accelerator,
            "docker_image": self.docker_image,
            "run_timeout_seconds": self.run_timeout_seconds,
            **self.training,
        }
        changed = [key for key, value in expected.items() if record.get(key) != value]
        if changed:
            raise ValueError(f"configured job differs in {', '.join(changed)}")

    def prepare(self) -> dict:
        if self.stage.exists() or self.stage.is_symlink():
            return self.validate()
        kernel.validate_release(self.local_path, self.release)
        return kernel.stage(
            self.stage,
            commit=self.source_commit,
            kernel=self.kernel,
            title=self.title,
            pin=self.release,
            mount=self.mount,
            tracking=self.tracking,
            training=self.training,
            runtime=self.runtime,
            accelerator=self.accelerator,
            docker_image=self.docker_image,
            run_timeout_seconds=self.run_timeout_seconds,
        )

    def validate(self) -> dict:
        return kernel.validate(
            self.stage,
            local_path=self.local_path,
            check_identity=self.check_identity,
        )


def _object(value: object, fields: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must contain exactly {', '.join(sorted(fields))}")
    return value


def _path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "REPLACE_WITH_" in value:
        raise ValueError(f"set {label} to a real path")
    return Path(value)


def read_job(path: Path) -> Job:
    config = _object(kernel._read(path), CONFIG_KEYS, "job")
    owner = _object(config["kernel"], KERNEL_KEYS, "kernel")
    dataset = _object(config["dataset"], DATASET_KEYS, "dataset")
    outputs = _object(config["paths"], PATH_KEYS, "paths")
    training = _object(
        config["training"],
        set(kernel.TRAINING_FIELDS) | kernel.RECIPE.keys(),
        "training",
    )
    for key, expected in kernel.RECIPE.items():
        if type(training[key]) is not type(expected) or training[key] != expected:
            raise ValueError(f"training.{key} must match the protocol value {expected!r}")
    training = {key: training[key] for key in kernel.TRAINING_FIELDS}
    runtime = _object(config["runtime"], set(kernel.RUNTIME_FIELDS), "runtime")
    if type(config["tracking"]) is not bool:
        raise ValueError("tracking must be true or false")
    commit = config["source_commit"]
    handle = f"{owner['owner']}/{owner['slug']}"
    if (
        not isinstance(owner["owner"], str)
        or not isinstance(owner["slug"], str)
        or not kernel._matches(handle, kernel.HANDLE)
        or not kernel._matches(commit, kernel.COMMIT)
    ):
        raise ValueError("set a full source commit SHA and real Kaggle owner and kernel slug")
    local_path = path.parent / _path(dataset["local_path"], "dataset.local_path")
    paths = {key: path.parent / _path(outputs[key], f"paths.{key}") for key in PATH_KEYS}
    named = [path, local_path, *paths.values(), kernel._pending(paths["receipt"])]
    resolved = [entry.resolve() for entry in named]
    if any(left.is_relative_to(right) for left in resolved for right in resolved if left != right):
        raise ValueError("job config, release and workflow paths must not contain one another")
    if len(set(resolved)) != len(resolved):
        raise ValueError("job config, release and workflow paths must be distinct")
    release = kernel._release_pin(dataset)
    mount = _path(dataset["mount"], "dataset.mount")
    settings = {
        "release": release,
        "mount": str(mount),
        "runtime": runtime,
        "tracking": config["tracking"],
        "accelerator": owner["accelerator"],
        "docker_image": owner["docker_image"],
        "run_timeout_seconds": owner["run_timeout_seconds"],
        **training,
    }
    kernel._validate_settings(settings)
    kernel._metadata(settings | {"kernel": handle, "title": owner["title"]})
    return Job(
        source_commit=commit,
        kernel=handle,
        title=owner["title"],
        release=release,
        local_path=local_path,
        mount=mount,
        training=training,
        runtime=runtime,
        tracking=config["tracking"],
        accelerator=owner["accelerator"],
        docker_image=owner["docker_image"],
        run_timeout_seconds=owner["run_timeout_seconds"],
        wait_seconds=kernel._positive(config["wait_seconds"], "wait seconds"),
        **paths,
    )


def _dispatch(job: Job, command: str, args: argparse.Namespace) -> dict | str:
    if command == "prepare":
        return job.prepare()
    if command == "validate":
        return job.validate()
    if command == "submit":
        return kernel.push(
            job.stage,
            job.receipt,
            local_path=job.local_path,
            check_identity=job.check_identity,
        )
    if command == "recover":
        return kernel.recover(
            job.stage,
            job.receipt,
            version=args.version,
            check_identity=job.check_identity,
        )

    job.check_identity(kernel.read_receipt(job.receipt))
    if command == "status":
        return kernel.status(job.receipt)
    if command == "logs":
        return kernel.logs(job.receipt)
    if command == "download":
        return kernel.pull(job.receipt, job.results, wait_seconds=job.wait_seconds)
    if command == "derive-run":
        return kernel.derive_run(
            job.results,
            args.output,
            epoch=args.epoch,
            receipt_path=job.receipt,
        )
    from finmath.training_artifacts import prepare_freeze, verify_results

    if command == "verify":
        result = verify_results(job.results, job.receipt)
        return {
            "result": str(job.results),
            "receipt": result.receipt,
            "epochs": sorted(result.epochs),
        }
    if command == "prepare-freeze":
        return prepare_freeze(
            job.results,
            job.freeze,
            receipt_path=job.receipt,
            selection_path=args.selection,
            selection_sha256=args.selection_sha256,
        )
    raise AssertionError(f"unhandled command {command}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="path to the training job JSON")
    commands = parser.add_subparsers()
    parser.set_defaults(command="prepare")

    def add(name: str, help_text: str, *aliases: str) -> argparse.ArgumentParser:
        subparser = commands.add_parser(
            name, help=help_text, aliases=list(aliases), allow_abbrev=False
        )
        subparser.set_defaults(command=name)
        return subparser

    add("prepare", "check local inputs and stage a private GPU job (default)", "stage")
    add(
        "validate",
        "check the staged package and local dataset without training or network",
    )
    add("submit", "verify the published release and submit one job", "push")
    repair = add("recover", "recover the receipt for an already submitted version")
    repair.add_argument("--version", required=True, type=int)
    add("status", "show status of the confirmed version")
    add("logs", "show logs from the confirmed version")
    add(
        "download",
        "wait for the confirmed version, download and verify its results",
        "pull",
    )
    add("verify", "verify downloaded results against the original receipt")
    derive = add("derive-run", "create a versioned copy of one epoch's verified run metadata")
    derive.add_argument("--epoch", type=int, choices=kernel.CHECKPOINT_EPOCHS, required=True)
    derive.add_argument("--output", type=Path, required=True)
    freeze = add("prepare-freeze", "prepare inputs for freeze after validation selection")
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--selection-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = _dispatch(read_job(args.config), args.command, args)
        if isinstance(result, dict):
            print(kernel._json(result), end="")
        else:
            print(result, end="" if result.endswith("\n") else "\n")
    except (
        BadZipFile,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        subprocess.TimeoutExpired,
    ) as error:
        parser.exit(1, f"Kaggle workflow failed: {error}\n")


if __name__ == "__main__":
    main()
