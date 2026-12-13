"""Run the final market matrix from a verified research freeze and seed manifest."""

import argparse
import subprocess
from functools import partial
from pathlib import Path

from run_market_validation import execute_cell, run_matrix, verify_build

import finmath
from finmath.freeze_evidence import load_frozen
from finmath.market_evidence import (
    CONFIG_NAME,
    build_market_cells,
    encode_evidence,
    parse_evidence_object,
    parse_market_config,
    read_evidence_file,
    sha256_bytes,
)
from finmath.research_protocol import PROTOCOL, seed_range
from finmath.statistics.final_protocol import load_final_protocol

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TRACKED_FILES = (
    "scripts/run_market_final_test.py",
    "scripts/run_market_validation.py",
    "scripts/prepare_market_cell.py",
    "src/finmath/__init__.py",
    "research/protocol-v1.json",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
)
PINNED_STATUS_PATHS = (
    "scripts/run_market_final_test.py",
    "scripts/run_market_validation.py",
    "scripts/prepare_market_cell.py",
    "src/finmath",
    "research/protocol-v1.json",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
)


def experiment_commit() -> str:
    """Pin the Python runner separately from the simulator build in the freeze."""
    root = ROOT.resolve()
    if finmath.__file__ is None or Path(finmath.__file__).resolve().parent != root / "src/finmath":
        raise ValueError("final-test requires the finmath package from this checkout")
    toplevel = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    toplevel_path = toplevel.stdout.rstrip("\r\n")
    if toplevel.returncode != 0 or not toplevel_path:
        raise ValueError("final-test runner requires a Git checkout")
    if Path(toplevel_path).resolve() != root:
        raise ValueError("final-test runner must run from its own Git checkout root")
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", *REQUIRED_TRACKED_FILES],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode != 0:
        detail = tracked.stderr.strip() or f"git ls-files exited {tracked.returncode}"
        raise ValueError(f"final-test runner could not verify tracked files: {detail}")
    tracked_files = {entry for entry in tracked.stdout.split("\0") if entry}
    missing = [path for path in REQUIRED_TRACKED_FILES if path not in tracked_files]
    if missing:
        raise ValueError(
            f"final-test runner is missing required tracked files: {', '.join(missing)}"
        )
    status = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            *PINNED_STATUS_PATHS,
        ],
        cwd=root,
        text=True,
    )
    if status:
        raise ValueError(f"final-test runner has local changes:\n{status.rstrip()}")
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True
    ).strip()


def verify_inputs(args: argparse.Namespace) -> tuple[list[dict], dict, dict, bytes]:
    manifest_data = read_evidence_file(args.freeze / "manifest.json", args.freeze_sha256)
    manifest = parse_evidence_object(manifest_data, "freeze manifest")
    load_frozen(args.freeze, args.freeze_sha256, args.release)
    pins = manifest["files"]
    config = parse_market_config(read_evidence_file(args.freeze / CONFIG_NAME, pins[CONFIG_NAME]))
    selection = parse_evidence_object(
        read_evidence_file(args.freeze / "selection.json", pins["selection.json"]),
        "selection.json",
    )
    checkpoint = read_evidence_file(args.freeze / "checkpoint.json", pins["checkpoint.json"])
    build = verify_build(args, manifest["source_commit"])

    protocol = load_final_protocol(args.seed_manifest)
    if (
        any(
            seed in seed_range(split)
            for split in PROTOCOL["seed_ranges_inclusive"]
            for seed in protocol.seeds
        )
        or PROTOCOL["bootstrap"]["seed"] in protocol.seeds
    ):
        raise ValueError("final-test seeds overlap a reserved protocol seed space")

    cells = build_market_cells(
        config, selection, pins["checkpoint.json"], protocol.seeds, "final-test"
    )
    identity = {
        "split": "final-test",
        "plan_sha256": sha256_bytes(encode_evidence(cells)),
        "freeze_sha256": args.freeze_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "seed_manifest_sha256": protocol.seed_manifest_sha256,
        "market_config_sha256": pins[CONFIG_NAME],
        "checkpoint_sha256": pins["checkpoint.json"],
        "selection_sha256": pins["selection.json"],
        "dataset_pin_sha256": pins["dataset-pin.json"],
        **build,
    }
    return cells, identity, config, checkpoint


def prepare_final_cell(stage: Path, cell: dict, config: dict, checkpoint: bytes) -> list[str]:
    requested = cell["requested"]
    effective = encode_evidence(
        config | {"seed": int(cell["seed"]), "one_way_commission": requested["one_way_commission"]}
    )
    if sha256_bytes(effective) != cell["effective_config_sha256"]:
        raise ValueError("effective market config differs from the planned final-test cell")
    stage.mkdir()
    config_path = stage / "config.json"
    config_path.write_bytes(effective)
    argv = [str(config_path), requested["method"], str(stage / "journal")]
    if cell["policy"] == "dl":
        if sha256_bytes(checkpoint) != requested["checkpoint_sha256"]:
            raise ValueError("frozen checkpoint differs from the planned final-test cell")
        checkpoint_path = stage.parent / "checkpoint.json"
        checkpoint_path.write_bytes(checkpoint)
        argv.extend(["--checkpoint", str(checkpoint_path)])
    elif cell["policy"] == "band":
        argv.extend(["--band-width", str(requested["band_half_width"])])
    return [*argv, "--chunked-journal", "--hedge-orders"]


def run_final_cell(
    args: argparse.Namespace,
    cell: dict,
    *,
    config: dict,
    checkpoint: bytes,
    expected_commit: str,
) -> None:
    actual_commit = experiment_commit()
    if actual_commit != expected_commit:
        raise ValueError(
            "final-test runner revision changed before cell execution: "
            f"expected {expected_commit}, got {actual_commit}"
        )
    execute_cell(args, cell, lambda stage: prepare_final_cell(stage, cell, config, checkpoint))


def run(args: argparse.Namespace) -> int:
    commit = experiment_commit()
    cells, identity, config, checkpoint = verify_inputs(args)
    if experiment_commit() != commit:
        raise ValueError("final-test runner HEAD changed during input verification")
    identity["experiment_commit"] = commit
    run_one = partial(
        run_final_cell,
        config=config,
        checkpoint=checkpoint,
        expected_commit=commit,
    )
    return run_matrix(args, cells, identity, run_one)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "release", "seed-manifest", "executable", "build-pin", "work"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--build-pin-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="run only the first N final-test cells")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if args.work.is_relative_to(args.freeze) or args.work.is_relative_to(args.release):
        parser.error("work directory must be outside the frozen inputs and release")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Final market evaluation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
