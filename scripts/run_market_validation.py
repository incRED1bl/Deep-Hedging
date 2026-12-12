"""Run and resume the pinned interactive validation matrix using the Rust simulator."""

# AI assistance: OpenAI Codex (matrix orchestration and resume receipts).
import argparse
import fcntl
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from prepare_market_cell import prepare_cell

from finmath import market_journal
from finmath.data_release import sha256_file
from finmath.experiments.registry import _read_build_info, _validate_build_info
from finmath.market_cell_export import _journal_digest, export_cell
from finmath.market_evidence import (
    build_market_plan,
    encode_evidence,
    parse_evidence_object,
    read_evidence_file,
    read_handoff,
    read_release_provenance,
    sha256_bytes,
)
from finmath.market_source import CELL_DIRECTORY, SOURCE_NAME, source_rows, write_market_source
from finmath.training.preflight import preflight_training_release

CELL_FILES = ("config.json", "source.json", "run.json", "actions.json")
FIGURE_CELL = "validation-30000-dl-0bps"
FIGURE_WINDOW = (160, 500, 520)


def load_object(path: Path) -> dict:
    return parse_evidence_object(path.read_bytes(), path.name)


def cell_hashes(directory: Path) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in CELL_FILES}


def verify_completed(directory: Path, cell: dict) -> None:
    receipt = load_object(directory / "receipt.json")
    if (
        receipt["scenario_id"] != cell["scenario_id"]
        or receipt["files"] != cell_hashes(directory)
        or receipt["files"]["config.json"] != cell["effective_config_sha256"]
        or _journal_digest(directory / "journal") != receipt["journal_sha256"]
    ):
        raise ValueError(f"{cell['scenario_id']}: completed cell differs from its receipt")


def execute_cell(
    args: argparse.Namespace,
    cell: dict,
    prepare: Callable[[Path], list[str]],
    figure_windows: tuple[tuple[int, int, int], ...] = (),
) -> None:
    identifier = cell["scenario_id"]
    destination = args.work / "cells" / identifier
    begin = time.monotonic()
    with _cell_stage(args.work, identifier) as stage:
        command = prepare(stage)
        result = subprocess.run([args.executable, *command], capture_output=True, check=False)
        if result.returncode:
            message = result.stderr.decode(errors="replace").strip()
            raise ValueError(f"simulator exit {result.returncode}: {message}")
        source, run, actions = export_cell(
            stage / "config.json", stage / "journal", cell, figure_windows=figure_windows
        )
        for name, value in (("source", source), ("run", run), ("actions", {"records": actions})):
            (stage / f"{name}.json").write_bytes(encode_evidence(value))
        (stage / "receipt.json").write_bytes(
            encode_evidence(
                {
                    "scenario_id": identifier,
                    "elapsed_seconds": time.monotonic() - begin,
                    "journal_sha256": source["journal_sha256"],
                    "files": cell_hashes(stage),
                }
            )
        )
        stage.rename(destination)


class _CellFailure(ValueError):
    def __init__(self, reason: str, step: int | None = None, journal: str | None = None):
        super().__init__(reason)
        self.details = {"last_committed_step": step, "journal": journal}


def _last_committed_step(stage: Path, journal: Path) -> int | None:
    last = None
    try:
        config = load_object(stage / "config.json")
        end = config["burn_in_days"] + config["observed_days"]
        for day in market_journal.journal_days(journal, end, complete=False):
            last = day["step"]
    except (OSError, ValueError, KeyError, TypeError):
        # A partial run ends at the first missing, torn or invalid record.
        pass
    return last


@contextmanager
def _cell_stage(work: Path, identifier: str) -> Iterator[Path]:
    with TemporaryDirectory(dir=work) as temporary:
        stage = Path(temporary) / "cell"
        try:
            yield stage
        except Exception as error:
            reason = str(error)
            step = retained = None
            try:
                # Rust keeps unpublished attempts under a private staging directory.
                # After simulator success, export can still fail on the published journal.
                candidates = [stage / "journal", *stage.glob(".market-journal-*/journal")]
                journals = [
                    path
                    for path in candidates
                    if not path.parent.is_symlink() and not path.is_symlink() and path.is_dir()
                ]
                if not stage.is_symlink() and len(journals) == 1:
                    journal = journals[0]
                    step = _last_committed_step(stage, journal)
                    failures = work / "failures"
                    failures.mkdir(exist_ok=True)
                    attempt = Path(mkdtemp(prefix=f"{identifier}-", dir=failures))
                    saved = journal.rename(attempt / "journal")
                    retained = str(saved.relative_to(work))
                    reason = reason.replace(str(journal), str(saved))
            except OSError as retention_error:
                reason += f" (journal retention failed: {retention_error})"
            raise _CellFailure(reason, step, retained) from error


def run_cell(args: argparse.Namespace, cell: dict) -> None:
    identifier = cell["scenario_id"]
    execute_cell(
        args,
        cell,
        lambda stage: prepare_cell(args.handoff, args.handoff_sha256, identifier, stage),
        (FIGURE_WINDOW,) if identifier == FIGURE_CELL else (),
    )


def verify_build(args: argparse.Namespace, source_commit: str) -> dict:
    pin = parse_evidence_object(
        read_evidence_file(args.build_pin, args.build_pin_sha256), args.build_pin.name
    )
    if pin["source_commit"] != source_commit:
        raise ValueError("pinned build source commit differs from the market plan")
    digest = sha256_file(args.executable)
    if digest != pin["executable_sha256"]:
        raise ValueError("executable SHA256 differs from the pinned build")
    build = _read_build_info(args.executable)
    _validate_build_info(build)
    if build["profile"]["base"] != "release" or build["profile"]["debug_assertions"]:
        raise ValueError("market execution requires a release build without debug assertions")
    if build != pin["build"]:
        raise ValueError("executable build info differs from the pinned build")
    return {"source_commit": source_commit, "executable_sha256": digest, "build": build}


def verify_inputs(args: argparse.Namespace) -> tuple[dict, dict]:
    _, files = read_handoff(args.handoff, args.handoff_sha256)
    plan = parse_evidence_object(files["market-plan.json"], "market-plan.json")
    config = parse_evidence_object(files["market-config.json"], "market-config.json")
    selection = parse_evidence_object(files["selection.json"], "selection.json")
    provenance = plan["provenance"]
    release = preflight_training_release(args.release, args.dataset_pin)
    if release.pin != provenance["dataset_pin"] or any(
        provenance[name] != digest for name, digest in read_release_provenance(args.release).items()
    ):
        raise ValueError("validation plan and pinned release differ")
    if plan != build_market_plan(config, selection, provenance):
        raise ValueError("handoff does not contain the complete protocol validation plan")
    build = verify_build(args, provenance["market_source_commit"])
    return plan, {
        "handoff_sha256": args.handoff_sha256,
        "plan_sha256": sha256_file(args.handoff / "market-plan.json"),
        "provenance": provenance,
        **build,
    }


def source_header(identity: dict) -> dict:
    header_keys = ("source_commit", "plan_sha256", "executable_sha256")
    if identity.get("split") == "final-test":
        return {key: identity[key] for key in header_keys} | {
            "purpose": "final_market_runner_source",
            "split": "final-test",
            "fixture_only": False,
            "final_test_included": True,
            "freeze_sha256": identity["freeze_sha256"],
            "seed_manifest_sha256": identity["seed_manifest_sha256"],
        }
    return {key: identity[key] for key in header_keys} | {
        "purpose": "interactive_market_runner_source",
        "split": "validation",
        "fixture_only": False,
        "final_test_included": False,
    }


def matrix_files(directories: list[Path], identity: dict, source_pin: str) -> dict[str, bytes]:
    runs = [load_object(directory / "run.json") for directory in directories]
    actions = [
        action
        for directory in directories
        for action in load_object(directory / "actions.json")["records"]
    ]
    provenance = identity | {
        "market_source_sha256": source_pin,
        "cells": len(runs),
        "negative_pnl_cells": sum(row["metrics"]["net_pnl_per_hedger"] < 0 for row in runs),
    }
    files = {
        "runs.json": encode_evidence({"runs": runs}),
        "actions.json": encode_evidence({"records": actions}),
    }
    if identity.get("split") == "final-test":
        metrics = encode_evidence([row["metrics"] for row in runs])
        files["metrics.json"] = metrics
        provenance["metrics_sha256"] = sha256_bytes(metrics)
    return files | {"provenance.json": encode_evidence(provenance)}


def publish(destination: Path, directories: list[Path], identity: dict) -> str:
    with TemporaryDirectory(dir=destination.parent) as temp:
        draft = Path(temp) / "matrix"
        draft.mkdir()
        source_pin = write_market_source(
            draft / "source",
            source_header(identity),
            (load_object(directory / "source.json") for directory in directories),
        )
        for name, data in matrix_files(directories, identity, source_pin).items():
            (draft / name).write_bytes(data)
        draft.rename(destination)
    return source_pin


def verify_publication(matrix: Path, directories: list[Path], identity: dict) -> str:
    source = matrix / "source"
    data = read_evidence_file(source / SOURCE_NAME)
    digest = sha256_bytes(data)
    index = parse_evidence_object(data, SOURCE_NAME)
    header = {key: value for key, value in index.items() if key != "runs"}
    if header != source_header(identity) | {"schema_version": 2}:
        raise ValueError("published market source provenance differs from the run")
    rows = source_rows(index, source / CELL_DIRECTORY)
    for row, directory in zip(rows, directories, strict=True):
        if row != load_object(directory / "source.json"):
            raise ValueError(f"{directory.name}: published source differs from the completed cell")
    for name, expected in matrix_files(directories, identity, digest).items():
        if read_evidence_file(matrix / name) != expected:
            raise ValueError(f"published {name} differs from the completed cells")
    return digest


def run_matrix(
    args: argparse.Namespace,
    cells: list[dict],
    identity: dict,
    run_one: Callable[[argparse.Namespace, dict], None],
) -> int:
    split = identity.get("split", "validation")
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = args.work / "identity.json"
        if identity_path.exists():
            if load_object(identity_path) != identity:
                raise ValueError("existing run uses a different plan, release or executable")
        else:
            with TemporaryDirectory(dir=args.work) as temporary:
                staged_identity = Path(temporary) / identity_path.name
                staged_identity.write_bytes(encode_evidence(identity))
                staged_identity.rename(identity_path)
        (args.work / "cells").mkdir(exist_ok=True)
        start = time.monotonic()
        selected = cells[: args.limit]
        pending = []
        for cell in selected:
            directory = args.work / "cells" / cell["scenario_id"]
            if directory.exists():
                verify_completed(directory, cell)
            else:
                pending.append(cell)
        resumed = len(selected) - len(pending)
        print(f"Verified and skipped {resumed}; running {len(pending)} {split} cells.", flush=True)
        completed = resumed
        failures = {}
        failure_details = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(run_one, args, cell): cell["scenario_id"] for cell in pending}
            for job in as_completed(jobs):
                identifier = jobs[job]
                try:
                    job.result()
                except Exception as error:
                    failures[identifier] = str(error)
                    failure_details[identifier] = (
                        error.details
                        if isinstance(error, _CellFailure)
                        else {"last_committed_step": None, "journal": None}
                    )
                    print(f"{identifier} failed: {error}", flush=True)
                else:
                    completed += 1
                    if completed % 25 == 0:
                        print(f"Completed {completed}/{len(cells)} {split} cells.", flush=True)
        summary = {
            "completed": completed,
            "resumed": resumed,
            "failed": failures,
            "wall_seconds": time.monotonic() - start,
        }
        if failures:
            summary["failure_details"] = failure_details
        if completed == len(cells):
            if sha256_file(args.executable) != identity["executable_sha256"]:
                raise ValueError("market executable changed before the matrix was published")
            matrix = args.work / "matrix"
            directories = [args.work / "cells" / cell["scenario_id"] for cell in cells]
            if matrix.exists():
                summary["market_source_sha256"] = verify_publication(matrix, directories, identity)
            else:
                summary["market_source_sha256"] = publish(matrix, directories, identity)
        with (args.work / "attempts.jsonl").open("a") as log:
            log.write(json.dumps(summary, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)
        return int(bool(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("handoff", "release", "dataset-pin", "executable", "build-pin", "work"):
        parser.add_argument(f"--{name}", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--build-pin-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="run only the first N validation cells")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if args.work.is_relative_to(args.handoff) or args.work.is_relative_to(args.release):
        parser.error("work directory must be outside the pinned inputs")
    try:
        plan, identity = verify_inputs(args)
        return run_matrix(args, plan["cells"], identity, run_cell)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Market validation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
