"""Plan the four validation trainings and bind the candidate registry to their results."""

# AI assistance: OpenAI Codex. Covered by the static four-job artifact tests.

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, replace
from functools import cache
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath import kaggle_kernel, training_artifacts
from finmath.data_release import parse_finite_json, sha256_file
from finmath.kaggle_job import Job, read_job
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.preflight import REPLAY_HORIZON, TRAIN_SEEDS, VALIDATION_SEEDS
from finmath.training.replay import ReplayConfig, ReplayEpisode, replay_episode
from finmath.validation_evidence import normalization_sha256
from finmath.validation_selection import CHECKPOINTS, FEES_BPS, Checkpoint, Episode, ReplayResult

PNL_ABS_TOLERANCE = 1e-10
PLAN_NAME = "plan.json"
CONFIG_NAME = "training-job.json"
FAILURE_NAME = "kaggle-failure.json"
PATHS = {"stage": "stage", "receipt": "submission.json", "results": "result", "freeze": "freeze"}
JOB_GRID = tuple(dict.fromkeys((width, rate) for width, rate, _ in CHECKPOINTS))
EPISODES = frozenset((seed, "0") for seed in VALIDATION_SEEDS)
TERMINAL_ERRORS = {"error", "failed"}


@dataclass(frozen=True)
class _PlannedJob:
    job_id: str
    config_path: Path
    config: Job
    config_sha256: str

    @property
    def failure_path(self) -> Path:
        return self.config_path.parent / FAILURE_NAME


@dataclass(frozen=True)
class RegistryJob:
    """Locate the original receipt, results and freeze destination of a planned run."""

    job_id: str
    config_path: Path
    receipt_path: Path
    results_path: Path
    freeze_path: Path
    verified: training_artifacts.VerifiedTrainingResult | None


@dataclass(frozen=True)
class CandidateRegistry:
    """Candidate P&L comes from replaying each exported policy on the pinned validation paths."""

    sha256: str
    dataset_pin: dict
    source_commit: str
    local_release_path: Path
    episodes: frozenset[Episode]
    checkpoints: dict[Checkpoint, ReplayResult]
    normalization_sha256: str | None
    validation_seeds: tuple[int, ...] | None
    replay_terms: dict | None
    replay_instrument: dict | None
    fill_model: str | None
    horizon: int | None
    jobs: tuple[RegistryJob, ...]

    def source_for(self, key: Checkpoint) -> RegistryJob:
        """Find the verified bundle of an eligible checkpoint by its protocol key."""
        width, rate, epoch = key
        job_id = _job_id(width, rate)
        for job in self.jobs:
            if job.job_id == job_id and job.verified is not None:
                if epoch in job.verified.checkpoints:
                    return job
        raise ValueError(f"checkpoint lacks verified training artifacts: {key}")

    def check_output_path(self, output: Path) -> None:
        """Protect the pinned release and Kaggle workflow paths from derived writes."""
        managed = {self.local_release_path}
        for job in self.jobs:
            managed.update(
                (
                    job.results_path,
                    job.freeze_path,
                    job.receipt_path,
                    kaggle_kernel._pending(job.receipt_path),
                    job.config_path.parent / FAILURE_NAME,
                    job.config_path.parent / PATHS["stage"],
                )
            )
        resolved = output.resolve()
        if any(resolved.is_relative_to(source.resolve()) for source in managed):
            raise ValueError("write derived files outside the dataset and Kaggle workflow paths")


def _job_id(width: int, rate: float) -> str:
    return f"w{width}-lr-{str(rate).removeprefix('0.')}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: dict) -> bytes:
    return kaggle_kernel._json(value).encode("utf-8")


def _regular_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return path.read_bytes()


def _object(data: bytes, source: str) -> dict:
    value = parse_finite_json(data, source=source)
    if not isinstance(value, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return value


def _common(job: Job) -> dict:
    return {
        "source_commit": job.source_commit,
        "dataset_pin": job.release,
        "local_release": str(job.local_path.resolve()),
        "kaggle_owner": job.kernel.split("/")[0],
        "dataset_mount": str(job.mount),
        "training": {
            key: value
            for key, value in job.training.items()
            if key not in {"width", "learning_rate"}
        }
        | kaggle_kernel.RECIPE,
        "runtime": job.runtime,
        "tracking": job.tracking,
        "accelerator": job.accelerator,
        "docker_image": job.docker_image,
        "run_timeout_seconds": job.run_timeout_seconds,
        "wait_seconds": job.wait_seconds,
    }


def _planned_jobs(root: Path) -> tuple[dict, list[_PlannedJob]]:
    jobs = []
    rows = []
    common = None
    kernels = set()
    for width, rate in JOB_GRID:
        job_id = _job_id(width, rate)
        directory = root / job_id
        if directory.is_symlink():
            raise ValueError(f"{job_id}: expected a regular job directory")
        config_path = directory / CONFIG_NAME
        config_sha256 = _sha(_regular_bytes(config_path))
        job = read_job(config_path)
        if sha256_file(config_path) != config_sha256:
            raise ValueError(f"{job_id}: config changed while validating the plan")
        if (
            job.training["width"] != width
            or job.training["learning_rate"] != rate
            or job.training["epochs"] != CHECKPOINTS[-1][2]
        ):
            raise ValueError(
                f"{job_id}: expected the planned width, learning rate and "
                f"{CHECKPOINTS[-1][2]} epochs"
            )
        shared = _common(job)
        if common is not None and shared != common:
            raise ValueError(f"{job_id}: dataset pin, source or shared job settings differ")
        common = shared
        if job.kernel in kernels or not job.kernel.endswith(f"-{job_id}"):
            raise ValueError(f"{job_id}: expected a distinct Kaggle kernel for this job")
        kernels.add(job.kernel)
        if any(getattr(job, key) != directory / name for key, name in PATHS.items()):
            raise ValueError(f"{job_id}: workflow files must use the planned job directory")
        if job.local_path.resolve().is_relative_to(root.resolve()):
            raise ValueError("the local dataset must be outside the plan directory")
        planned = _PlannedJob(job_id, config_path, job, config_sha256)
        jobs.append(planned)
        rows.append(
            {
                "job_id": job_id,
                "width": width,
                "learning_rate": rate,
                "kaggle_kernel": job.kernel,
                "config": config_path.relative_to(root).as_posix(),
                "config_sha256": config_sha256,
                **{key: f"{job_id}/{name}" for key, name in PATHS.items()},
                "failure": f"{job_id}/{FAILURE_NAME}",
                "checkpoint_epochs": [
                    epoch for w, lr, epoch in CHECKPOINTS if (w, lr) == (width, rate)
                ],
            }
        )
    return {
        "schema_version": 1,
        "purpose": "validation_training_plan",
        "shared": common,
        "replay_inputs": {
            "horizon": REPLAY_HORIZON,
            "splits": {
                name: {
                    "seeds_file": f"{name}-seeds.json",
                    "paths_file": f"{name}-paths.npz",
                    "seed_range_inclusive": [min(seeds), max(seeds)],
                }
                for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS))
            },
        },
        "episode_keys": [list(key) for key in sorted(EPISODES)],
        "candidate_count": len(CHECKPOINTS),
        "jobs": rows,
    }, jobs


def create_plan(template_path: Path, output_dir: Path) -> dict:
    """Create four local Kaggle configs and their plan without staging any kernel."""
    template_bytes = _regular_bytes(template_path)
    template = _object(template_bytes, template_path.name)
    base = read_job(template_path)
    if _regular_bytes(template_path) != template_bytes:
        raise ValueError("the job template changed while generating the plan")
    max_base_title = 50 - max(len(_job_id(*key)) + 1 for key in JOB_GRID)
    if len(base.title) > max_base_title:
        raise ValueError(
            f"shorten the base Kaggle title and slug to at most {max_base_title} characters"
        )
    shared_dataset = template["dataset"] | {"local_path": str(base.local_path.resolve())}
    kaggle_kernel._new(output_dir)
    if base.local_path.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError("the local dataset must be outside the plan directory")
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        draft = Path(temp) / "plan"
        for width, rate in JOB_GRID:
            job_id = _job_id(width, rate)
            directory = draft / job_id
            directory.mkdir(parents=True)
            config = template | {
                "dataset": shared_dataset,
                "kernel": template["kernel"]
                | {
                    "slug": f"{base.kernel.split('/')[1]}-{job_id}",
                    "title": f"{base.title}-{job_id}",
                },
                "training": template["training"]
                | {"width": width, "learning_rate": rate, "epochs": CHECKPOINTS[-1][2]},
                "paths": PATHS,
            }
            kaggle_kernel._write(directory / CONFIG_NAME, config)
        manifest, _ = _planned_jobs(draft)
        kaggle_kernel._write(draft / PLAN_NAME, manifest)
        kaggle_kernel._new(output_dir)
        draft.rename(output_dir)
    return manifest


def _load_plan(path: Path) -> tuple[dict, list[_PlannedJob], str]:
    data = _regular_bytes(path)
    manifest, jobs = _planned_jobs(path.parent)
    if data != _json_bytes(manifest):
        raise ValueError("training plan differs from its four job configs and protocol grid")
    return manifest, jobs, _sha(data)


def validate_plan(path: Path) -> dict:
    """Reconstruct the full grid from the job configs and compare it with the plan."""
    manifest, _, _ = _load_plan(path)
    return manifest


def _read_receipt(job: _PlannedJob) -> tuple[dict, str]:
    path = job.config.receipt
    sha = _sha(_regular_bytes(path))
    receipt = kaggle_kernel.read_receipt(path)
    job.config.check_identity(receipt)
    if sha256_file(path) != sha:
        raise ValueError(f"{job.job_id}: submission receipt changed while reading it")
    return receipt, sha


def _failure_evidence(status: dict, receipt: dict, receipt_sha256: str) -> dict:
    handle = f"{receipt['kernel']}/{receipt['kernel_version']}"
    if status.get("kernel") != handle or status.get("status") not in TERMINAL_ERRORS:
        raise ValueError(f"{handle}: expected terminal Kaggle training error, got {status}")
    message = status.get("failure_message")
    if message is not None and (not isinstance(message, str) or not message.strip()):
        raise ValueError(f"{handle}: invalid Kaggle failure message")
    return {
        "schema_version": 1,
        "source": "kaggle kernels status",
        "run_id": receipt["run_id"],
        "receipt_sha256": receipt_sha256,
        "kernel": handle,
        "status": status["status"],
        **({"failure_message": message} if message else {}),
    }


def record_failure(plan_path: Path, job_id: str) -> dict:
    """Capture a terminal failure from the existing read-only, versioned status command."""
    _, jobs, _ = _load_plan(plan_path)
    job = next((job for job in jobs if job.job_id == job_id), None)
    if job is None:
        raise ValueError(f"unknown planned job: {job_id}")
    if job.config.results.exists() or job.config.results.is_symlink():
        raise ValueError(f"{job_id}: training results exist; use their original verifier")
    if job.failure_path.exists() or job.failure_path.is_symlink():
        raise ValueError(f"destination already exists: {job.failure_path}")
    receipt, receipt_sha256 = _read_receipt(job)
    status = kaggle_kernel.status(job.config.receipt)
    if sha256_file(job.config.receipt) != receipt_sha256:
        raise ValueError(f"{job_id}: submission receipt changed while querying status")
    evidence = _failure_evidence(status, receipt, receipt_sha256)
    kaggle_kernel._write_once(job.failure_path, evidence)
    return evidence


def _checkpoint_conditions(run: dict) -> dict:
    config = run["config"]
    common = {key: value for key, value in config.items() if key not in {"width", "learning_rate"}}
    common["adam_defaults"] = {
        key: value for key, value in config["adam_defaults"].items() if key != "lr"
    }
    return {
        "config": common,
        "runtime": run["runtime"],
        "train_seeds": run["train_seeds"],
        "validation_seeds": run["validation_seeds"],
    }


def _validation_episodes(job: Job, run: dict) -> dict[Episode, ReplayEpisode]:
    release = kaggle_kernel.validate_release(job.local_path, job.release)
    if (
        run["config"]["replay_terms"] != asdict(release.terms)
        or run["config"]["replay_instrument"] != release.data.instrument
        or run["train_seeds"] != list(map(str, release.data.train.episode_seed))
        or run["validation_seeds"] != list(map(str, release.data.validation.episode_seed))
    ):
        raise ValueError(
            "training replay terms, instrument or seeds differ from the pinned release"
        )
    return release.validation_episodes()


def _replayed_result(
    job_id: str,
    checkpoint: training_artifacts.VerifiedCheckpoint,
    episodes: dict[Episode, ReplayEpisode],
) -> ReplayResult:
    model = MlpCheckpoint.loads(checkpoint.checkpoint)
    terms = ReplayConfig(**checkpoint.run["config"]["replay_terms"])

    # Different seeds can have identical paths. Share only identical inputs to this checkpoint.
    @cache
    def normalized_pnl(episode: ReplayEpisode, fee: int) -> float:
        return replay_episode(
            episode,
            replace(terms, commission=fee / 10_000),
            lambda row: model.target_fractions([row])[0],
        ).normalized_pnl

    pnl = {fee: {} for fee in FEES_BPS}
    for record in json.loads(checkpoint.validation)["episodes"]:
        key = int(record["seed"]), record["episode_id"]
        for fee in FEES_BPS:
            expected = record["normalized_pnl_by_fee_bps"][str(fee)]
            actual = normalized_pnl(episodes[key], fee)
            # Float64 CPU/GPU arithmetic may differ below the absolute ranking tie tolerance.
            if not isclose(actual, expected, rel_tol=0.0, abs_tol=PNL_ABS_TOLERANCE):
                raise ValueError(
                    f"{job_id}, epoch {checkpoint.run['checkpoint_epoch']}, seed {key[0]}, "
                    f"{fee} bps: exported checkpoint replay P&L {actual} differs from {expected}"
                )
            pnl[fee][key] = actual
    return ReplayResult(pnl, checkpoint_sha256=checkpoint.sha256)


def _registry_snapshot(plan_path: Path, path: Path) -> tuple[dict, CandidateRegistry]:
    plan, planned_jobs, plan_sha256 = _load_plan(plan_path)
    conditions = None
    normalization = None
    source_lock_sha256 = None
    sources = []
    jobs = []
    rows = []
    results = {}
    seen_run_ids = set()
    validation_episodes = None
    for job_plan, job in zip(plan["jobs"], planned_jobs, strict=True):
        job_id = job.job_id
        config = job.config
        source = {"job_id": job_id, "status": "unreported"}
        receipt = None
        verified = None
        has_results = config.results.exists() or config.results.is_symlink()
        has_failure = job.failure_path.exists() or job.failure_path.is_symlink()
        if config.receipt.exists() or config.receipt.is_symlink() or has_results or has_failure:
            receipt, receipt_sha256 = _read_receipt(job)
            if receipt["run_id"] in seen_run_ids:
                raise ValueError(f"{job_id}: duplicate training run ID")
            seen_run_ids.add(receipt["run_id"])
            if source_lock_sha256 not in (None, receipt["source_lock_sha256"]):
                raise ValueError(f"{job_id}: source dependency lock differs between receipts")
            source_lock_sha256 = receipt["source_lock_sha256"]
            source |= {
                "receipt_sha256": receipt_sha256,
                "run_id": receipt["run_id"],
                "kaggle_kernel": receipt["kernel"],
                "kaggle_kernel_version": receipt["kernel_version"],
            }
        if has_results and has_failure:
            raise ValueError(f"{job_id}: both a result and terminal failure evidence are present")
        if has_results:
            verified = training_artifacts.verify_results(config.results, config.receipt)
            if verified.receipt != receipt or sha256_file(config.receipt) != receipt_sha256:
                raise ValueError(f"{job_id}: submission receipt changed during result verification")
            source |= {"status": "verified", "provenance_sha256": _sha(verified.provenance)}
            run = next(iter(verified.checkpoints.values())).run
            current = _checkpoint_conditions(run)
            if conditions is not None and current != conditions:
                raise ValueError(f"{job_id}: replay conditions, seeds or runtime differ")
            if validation_episodes is None:
                validation_episodes = _validation_episodes(config, run)
            conditions = current
        if has_failure:
            evidence_bytes = _regular_bytes(job.failure_path)
            evidence = _object(evidence_bytes, job.failure_path.name)
            if evidence_bytes != _json_bytes(_failure_evidence(evidence, receipt, receipt_sha256)):
                raise ValueError(f"{job_id}: terminal failure differs from the original receipt")
            reason = f"Kaggle {evidence['kernel']} reported {evidence['status']}"
            if message := evidence.get("failure_message"):
                reason += f": {message}"
            source |= {"status": "failed", "failure_sha256": _sha(evidence_bytes), "reason": reason}

        sources.append(source)
        jobs.append(
            RegistryJob(
                job_id, job.config_path, config.receipt, config.results, config.freeze, verified
            )
        )
        for epoch in job_plan["checkpoint_epochs"]:
            key = job_plan["width"], job_plan["learning_rate"], epoch
            row = {
                "width": key[0],
                "learning_rate": key[1],
                "epoch": epoch,
                "job_id": job_id,
                "status": source["status"],
            }
            if verified is not None:
                ckpt = verified.checkpoints[epoch]
                digest = normalization_sha256(json.loads(ckpt.checkpoint)["normalization"])
                if normalization is not None and digest != normalization:
                    raise ValueError(f"{job_id}, epoch {epoch}: train normalization differs")
                normalization = digest
                results[key] = _replayed_result(job_id, ckpt, validation_episodes)
                row |= {
                    "checkpoint_sha256": ckpt.sha256,
                    "validation_pnl": f"epoch-{epoch:03d}/validation-pnl.json",
                    "validation_pnl_sha256": _sha(ckpt.validation),
                }
            elif has_failure:
                results[key] = ReplayResult(failure=source["reason"])
                row["reason"] = source["reason"]
            rows.append(row)

    shared = plan["shared"]
    run_config = (conditions or {}).get("config", {})
    validation_seeds = tuple(map(int, conditions["validation_seeds"])) if conditions else None
    snapshot = {
        "schema_version": 1,
        "purpose": "validation_candidate_registry",
        "plan": os.path.relpath(plan_path, start=path.parent),
        "plan_sha256": plan_sha256,
        "dataset_pin": shared["dataset_pin"],
        "source_commit": shared["source_commit"],
        "source_lock_sha256": source_lock_sha256,
        "episode_keys": plan["episode_keys"],
        "normalization_sha256": normalization,
        "conditions": conditions,
        "jobs": sources,
        "candidates": rows,
    }
    return snapshot, CandidateRegistry(
        sha256=_sha(_json_bytes(snapshot)),
        dataset_pin=shared["dataset_pin"],
        source_commit=shared["source_commit"],
        local_release_path=Path(shared["local_release"]),
        episodes=EPISODES,
        checkpoints=results,
        normalization_sha256=normalization,
        validation_seeds=validation_seeds,
        replay_terms=run_config.get("replay_terms"),
        replay_instrument=run_config.get("replay_instrument"),
        fill_model=run_config.get("fill_model"),
        horizon=run_config.get("horizon"),
        jobs=tuple(jobs),
    )


def collect_results(plan_path: Path, output: Path) -> dict:
    """Verify original sources and write the registry once, including unreported rows."""
    snapshot, registry = _registry_snapshot(plan_path, output)
    registry.check_output_path(output)
    kaggle_kernel._new(output)
    kaggle_kernel._write_once(output, snapshot)
    return {
        "output": str(output),
        "sha256": registry.sha256,
        **{
            status: sum(row["status"] == status for row in snapshot["candidates"])
            for status in ("verified", "failed", "unreported")
        },
    }


def load_registry(path: Path) -> CandidateRegistry:
    """Reverify the source receipts and artifacts, then require the exact saved snapshot."""
    data = _regular_bytes(path)
    saved = _object(data, path.name)
    plan = saved.get("plan")
    if not isinstance(plan, str) or not plan:
        raise ValueError("registry must reference its training plan")
    expected, registry = _registry_snapshot(path.parent / plan, path)
    if data != _json_bytes(expected):
        raise ValueError("registry differs from its training plan, original receipts or results")
    return registry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="generate the four offline job configs")
    plan.add_argument("--template", type=Path, required=True)
    plan.add_argument("--output-dir", type=Path, required=True)
    validate = commands.add_parser("validate-plan", help="verify the planned job configs")
    validate.add_argument("--plan", type=Path, required=True)
    collect = commands.add_parser(
        "collect", help="build the registry from original verified results"
    )
    collect.add_argument("--plan", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    failure = commands.add_parser("record-failure", help="capture a terminal Kaggle error")
    failure.add_argument("--plan", type=Path, required=True)
    failure.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = create_plan(args.template, args.output_dir)
        elif args.command == "validate-plan":
            result = validate_plan(args.plan)
        elif args.command == "collect":
            result = collect_results(args.plan, args.output)
        else:
            result = record_failure(args.plan, args.job)
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        subprocess.TimeoutExpired,
    ) as error:
        parser.exit(1, f"validation jobs: {error}\n")
    print(kaggle_kernel._json(result), end="")


if __name__ == "__main__":
    main()
