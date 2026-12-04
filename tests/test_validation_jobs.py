"""Four static result bundles exercise the real verifier without running a trainer."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from shutil import rmtree

import pytest
from test_training_artifacts import _manifest, write_static_result
from validation_fixtures import TERMS, _synthetic_release

from finmath import kaggle_kernel, validation_jobs
from finmath.kaggle_job import read_job
from finmath.validation_selection import (
    BAND_WIDTHS,
    CHECKPOINTS,
    FEES_BPS,
    ReplayResult,
    select_replay,
)

DEFAULT_PIN = {
    "dataset": "example-owner/example-release",
    "dataset_version": 3,
    "release_id": "example-release",
    "manifest_sha256": "a" * 64,
    "generator_commit": "a" * 40,
}
TEMPLATE = Path(__file__).resolve().parents[1] / "kaggle/templates/training-job.json.example"


def _write(path, value):
    path.write_text(kaggle_kernel._json(value), encoding="utf-8")


def _make_template(tmp_path, dataset_pin, source_commit):
    config = json.loads(TEMPLATE.read_bytes())
    config["source_commit"] = source_commit or "b" * 40
    config["kernel"]["owner"] = "example-owner"
    config["dataset"] = (dataset_pin or DEFAULT_PIN) | {
        "local_path": "release",
        "mount": "/kaggle/input/example-owner/example-release",
    }
    template = tmp_path / "training-job-template.json"
    _write(template, config)
    return template


def _identity(job, version):
    return {
        "schema_version": 2,
        "source_commit": job.source_commit,
        "source_lock_sha256": "b" * 64,
        "run_id": f"{version:032x}",
        "kernel": job.kernel,
        "title": job.title,
        "release": job.release,
        "mount": str(job.mount),
        "tracking": job.tracking,
        "runtime": job.runtime,
        "accelerator": job.accelerator,
        "docker_image": job.docker_image,
        "run_timeout_seconds": job.run_timeout_seconds,
        **job.training,
    }


def _job_configs(plan):
    return [
        read_job(plan.parent / row["config"]) for row in validation_jobs.validate_plan(plan)["jobs"]
    ]


def make_planned_bundles(
    tmp_path,
    *,
    dataset_pin=None,
    replay_terms=None,
    replay_instrument=None,
    validation_seeds=None,
    source_commit=None,
    normalization=None,
    checkpoint_bias=None,
):
    """Provide one plan and four verifier-compatible synthetic result archives on disk."""
    if dataset_pin is None:
        research_terms = replace(TERMS, annual_funding_rate=0.0)
        _, pin, instrument = _synthetic_release(tmp_path, terms=research_terms)
        dataset_pin = json.loads(pin.read_bytes())
        replay_terms = asdict(research_terms)
        replay_instrument = {
            key: instrument[key]
            for key in ("cash_decimal_places", "tick_value_per_share", "lot_size_micros")
        }
    template = _make_template(tmp_path, dataset_pin, source_commit)
    output = tmp_path / "validation-training"
    validation_jobs.create_plan(template, output)
    plan = output / validation_jobs.PLAN_NAME
    if validation_seeds is not None:
        validation_seeds = tuple(validation_seeds)
    for version, job in enumerate(_job_configs(plan), 1):
        write_static_result(
            job.results,
            job.receipt,
            _identity(job, version),
            replay_terms=replay_terms,
            replay_instrument=replay_instrument,
            validation_seeds=validation_seeds,
            normalization=normalization,
            checkpoint_bias=checkpoint_bias,
            kernel_version=version,
        )
    return plan


def test_plan_cli_generates_four_offline_configs(tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("the offline training plan must not stage, train or invoke Kaggle")

    monkeypatch.setattr(kaggle_kernel, "_kaggle", forbidden)
    monkeypatch.setattr(kaggle_kernel, "stage", forbidden)
    template = _make_template(tmp_path, None, None)
    output = tmp_path / "jobs"
    validation_jobs.main(["plan", "--template", str(template), "--output-dir", str(output)])
    plan = json.loads(capsys.readouterr().out)
    path = output / "plan.json"
    validation_jobs.main(["validate-plan", "--plan", str(path)])
    assert json.loads(capsys.readouterr().out) == plan == json.loads(path.read_bytes())
    assert len(plan["jobs"]) == len({row["kaggle_kernel"] for row in plan["jobs"]}) == 4
    assert {output / row["stage"] for row in plan["jobs"]}.isdisjoint(output.rglob("*"))
    actual = [
        (job["width"], job["learning_rate"], epoch)
        for job in plan["jobs"]
        for epoch in job["checkpoint_epochs"]
    ]
    assert tuple(actual) == CHECKPOINTS
    assert plan["shared"]["local_release"] == str(tmp_path / "release")
    assert plan["shared"]["dataset_pin"] == DEFAULT_PIN
    assert plan["shared"]["training"]["seed"] == 40_000


@pytest.mark.parametrize("suffix", ["", ".pending"])
def test_collect_refuses_output_at_reserved_workflow_path(tmp_path, suffix):
    output = tmp_path / "jobs"
    validation_jobs.create_plan(_make_template(tmp_path, None, None), output)
    plan = output / "plan.json"
    job = _job_configs(plan)[0]
    reserved = job.receipt.with_name(job.receipt.name + suffix)
    with pytest.raises(ValueError, match="outside the dataset and Kaggle workflow paths"):
        validation_jobs.collect_results(plan, reserved)
    assert not reserved.exists()


def test_collect_cli_verifies_exact_version_and_pnl_for_all_80_candidates(tmp_path, capsys):
    plan = make_planned_bundles(tmp_path)
    job = _job_configs(plan)[2]
    validation = job.results / "epoch-095/validation-pnl.json"
    payload = json.loads(validation.read_bytes())
    episode = next(row for row in payload["episodes"] if row["seed"] == "30000")
    reference = episode["normalized_pnl_by_fee_bps"]["5"]
    # Trainer roundoff is acceptable. Ranking still uses the exported model's replay.
    episode["normalized_pnl_by_fee_bps"]["5"] = reference + 5e-11
    _write(validation, payload)
    _manifest(job.results, _identity(job, 3))
    output = tmp_path / "registry.json"
    validation_jobs.main(["collect", "--plan", str(plan), "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    registry = validation_jobs.load_registry(output)
    assert result == {
        "output": str(output),
        "sha256": sha256(output.read_bytes()).hexdigest(),
        "verified": 80,
        "failed": 0,
        "unreported": 0,
    }
    assert tuple(registry.checkpoints) == CHECKPOINTS
    assert registry.dataset_pin == json.loads((tmp_path / "artifact-pin.json").read_bytes())
    assert registry.source_commit == "b" * 40
    assert registry.validation_seeds == tuple(reversed(range(30_000, 30_050)))
    assert registry.horizon == 20
    assert registry.fill_model == "continuous_lot_full_fill_next_close"
    assert registry.episodes == frozenset((seed, "0") for seed in range(30_000, 30_050))

    key = (64, 0.0003, 95)
    job = registry.source_for(key)
    checkpoint = job.verified.checkpoints[key[2]]
    assert job.verified.receipt["kernel_version"] == 3
    assert registry.checkpoints[key].checkpoint_sha256 == checkpoint.sha256
    assert registry.checkpoints[key].pnl_by_fee_bps[5][(30_000, "0")] == reference
    assert (job.results_path / "epoch-095/checkpoint.json").read_bytes() == checkpoint.checkpoint


def test_registry_rejects_runner_up_with_correct_risk_but_wrong_episode_pnl(tmp_path):
    plan = make_planned_bundles(tmp_path)
    job = _job_configs(plan)[-1]
    result = job.results / "epoch-100/validation-pnl.json"
    payload = json.loads(result.read_bytes())
    # Swapping observations at just one fee preserves every reported risk and the ranking.
    first, second = [row["normalized_pnl_by_fee_bps"] for row in payload["episodes"][:2]]
    assert first["40"] != second["40"]
    first["40"], second["40"] = second["40"], first["40"]
    _write(result, payload)
    _manifest(job.results, _identity(job, 4))
    registry = tmp_path / "registry.json"
    with pytest.raises(ValueError, match=r"epoch 100.*seed 30049.*40 bps"):
        validation_jobs.collect_results(plan, registry)
    assert not registry.exists()


def test_registry_rejects_rehashed_export_with_original_scores(tmp_path):
    plan = make_planned_bundles(tmp_path)
    job = _job_configs(plan)[0]
    folder = job.results / "epoch-005"
    model = json.loads((folder / "checkpoint.json").read_bytes())
    model["layers"][-1]["bias"] = [-6.0]
    _write(folder / "checkpoint.json", model)
    digest = sha256((folder / "checkpoint.json").read_bytes()).hexdigest()
    for filename in ("run.json", "validation-pnl.json"):
        path = folder / filename
        _write(path, json.loads(path.read_bytes()) | {"checkpoint_sha256": digest})
    summary = job.results / "training-summary.json"
    metadata = json.loads(summary.read_bytes())
    metadata["checkpoints"][0]["sha256"] = digest
    _write(summary, metadata)
    _manifest(job.results, _identity(job, 1))
    with pytest.raises(ValueError, match=r"epoch 5.*seed 30049.*0 bps: exported checkpoint replay"):
        validation_jobs.collect_results(plan, tmp_path / "registry.json")


def test_missing_result_remains_unreported_and_blocks_selection(tmp_path):
    plan = make_planned_bundles(tmp_path)
    [first, second, *_] = _job_configs(plan)
    rmtree(first.results)
    rmtree(second.results)
    second.receipt.unlink()
    output = tmp_path / "registry.json"
    result = validation_jobs.collect_results(plan, output)
    registry = validation_jobs.load_registry(output)
    assert result["unreported"] == 40
    assert result["failed"] == 0
    assert (32, 0.0003, 5) not in registry.checkpoints
    report = select_replay(
        split="validation",
        episodes=registry.episodes,
        checkpoints=registry.checkpoints,
        bands={
            (fee, width): ReplayResult({fee: dict.fromkeys(registry.episodes, -width)})
            for fee in FEES_BPS
            for width in BAND_WIDTHS
        },
    )
    assert report["status"] == "blocked"
    assert report["model_candidates"][0]["status"] == "unreported"


def test_failed_result_requires_terminal_status_from_the_exact_version(tmp_path, monkeypatch):
    plan = make_planned_bundles(tmp_path)
    [job, *_] = _job_configs(plan)
    rmtree(job.results)
    job_id = job.receipt.parent.name
    evidence_file = job.receipt.parent / validation_jobs.FAILURE_NAME
    remote = {"kernel": f"{job.kernel}/7", "status": "ERROR"}
    message = 'CUDA out of memory\nTried to allocate "16 GiB".'
    looked_up = []

    def kaggle(command, handle, **kwargs):
        looked_up.append((command, handle))
        result = f'{remote["kernel"]} has status "KernelWorkerStatus.{remote["status"]}"'
        return (
            f'{result}\nFailure message: "{message}"\n' if remote["status"] == "ERROR" else result
        )

    monkeypatch.setattr(kaggle_kernel, "_kaggle", kaggle)
    with pytest.raises(ValueError, match="unrecognized status"):
        validation_jobs.record_failure(plan, job_id)
    remote["kernel"] = f"{job.kernel}/1"
    remote["status"] = "RUNNING"
    with pytest.raises(ValueError, match="expected terminal Kaggle training error"):
        validation_jobs.record_failure(plan, job_id)
    assert not evidence_file.exists()

    remote["status"] = "ERROR"
    evidence = validation_jobs.record_failure(plan, job_id)
    assert looked_up == [("status", f"{job.kernel}/1")] * 3
    assert evidence["failure_message"] == message
    assert evidence["receipt_sha256"] == sha256(job.receipt.read_bytes()).hexdigest()
    output = tmp_path / "registry.json"
    result = validation_jobs.collect_results(plan, output)
    registry = validation_jobs.load_registry(output)
    assert (result["verified"], result["failed"], result["unreported"]) == (60, 20, 0)
    assert registry.checkpoints[(32, 0.0003, 5)].failure == (
        f"Kaggle {job.kernel}/1 reported error: {message}"
    )
    with pytest.raises(ValueError, match="lacks verified training artifacts"):
        registry.source_for((32, 0.0003, 5))

    _write(evidence_file, evidence | {"receipt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="terminal failure differs from the original receipt"):
        validation_jobs.load_registry(output)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("other dataset", "configured job differs in release"),
        ("other source", "configured job differs in source_commit"),
        ("other seed", "training seed must be"),
        ("duplicate run", "duplicate training run ID"),
        ("other source lock", "source dependency lock differs"),
        ("missing epoch", "result directory differs"),
    ],
)
def test_collect_rejects_unverified_receipts_or_partial_results(tmp_path, change, error):
    plan = make_planned_bundles(tmp_path)
    [first, second, *_] = _job_configs(plan)
    receipt = json.loads(second.receipt.read_bytes())
    if change == "missing epoch":
        rmtree(second.results / "epoch-100")
    else:
        if change == "other dataset":
            receipt["release"]["manifest_sha256"] = "c" * 64
        elif change == "other source":
            receipt["source_commit"] = "c" * 40
        elif change == "other seed":
            receipt["seed"] += 1
        elif change == "duplicate run":
            receipt["run_id"] = json.loads(first.receipt.read_bytes())["run_id"]
        elif change == "other source lock":
            receipt["source_lock_sha256"] = "c" * 64
        _write(second.receipt, receipt)
    output = tmp_path / "registry.json"
    with pytest.raises(ValueError, match=error):
        validation_jobs.collect_results(plan, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("change", "value", "error"),
    [
        (
            "normalization",
            {"mean": [1.0] * 6, "scale": [1.0] * 6},
            "train normalization differs",
        ),
        (
            "validation_seeds",
            tuple(range(30_000, 30_050)),
            "replay conditions, seeds or runtime differ",
        ),
        (
            "replay_instrument",
            {"cash_decimal_places": 2, "tick_value_per_share": 2, "lot_size_micros": 1},
            "replay conditions, seeds or runtime differ",
        ),
    ],
)
def test_collect_rejects_incompatible_individually_verified_bundles(tmp_path, change, value, error):
    plan = make_planned_bundles(tmp_path)
    [_, job, *_] = _job_configs(plan)
    original = json.loads((job.results / "training-summary.json").read_bytes())
    rmtree(job.results)
    fields = {
        "replay_instrument": original["config"]["replay_instrument"],
        "replay_terms": original["config"]["replay_terms"],
        change: value,
    }
    write_static_result(job.results, job.receipt, _identity(job, 2), kernel_version=2, **fields)
    with pytest.raises(ValueError, match=error):
        validation_jobs.collect_results(plan, tmp_path / "registry.json")


def test_registry_rejects_duplicate_rows_and_revalidates_original_evidence(tmp_path):
    plan = make_planned_bundles(tmp_path)
    registry = tmp_path / "registry.json"
    validation_jobs.collect_results(plan, registry)
    data = registry.read_bytes()
    altered = json.loads(data)
    altered["candidates"][-1] = altered["candidates"][0]
    _write(registry, altered)
    with pytest.raises(ValueError, match="registry differs"):
        validation_jobs.load_registry(registry)

    registry.write_bytes(data)
    paths = tmp_path / "release" / "validation-paths.npz"
    original_paths = paths.read_bytes()
    paths.write_bytes(original_paths + b"changed")
    with pytest.raises(ValueError, match=r"validation-paths.npz: size or SHA256 differs"):
        validation_jobs.load_registry(registry)
    paths.write_bytes(original_paths)
    [job, *_] = _job_configs(plan)
    (job.results / "epoch-100/validation-pnl.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong file size or SHA256"):
        validation_jobs.load_registry(registry)
