"""Bind the registered final analysis and release inputs to a verified runner publication."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from package_research_release import export_results, finite_float, read_object, unique_fields
from run_market_validation import source_header

from finmath.experiments.registry import _validate_build_info
from finmath.freeze_evidence import load_frozen
from finmath.market_evidence import (
    CONFIG_NAME,
    build_market_cells,
    check_output_destination,
    encode_evidence,
    matches_pattern,
    parse_market_config,
    read_evidence_file,
    sha256_bytes,
)
from finmath.research_protocol import PROTOCOL, seed_range
from finmath.statistics import analyze_protocol_matrix
from finmath.statistics.final_protocol import load_final_protocol
from finmath.validation_evidence import COMMIT, SHA256


def pinned(path: Path, digest: str) -> bytes:
    # read_evidence_file also supports unpinned reads. Never opt into those here.
    if not matches_pattern(SHA256, digest):
        raise ValueError(f"{path.name}: expected a SHA256 pin")
    return read_evidence_file(path, digest)


def check_source(matrix: Path, provenance: dict, cells: list[dict]) -> None:
    """Check the producer's index. Full source and journal verification belongs to resume."""
    path = matrix / "source" / "market-source.json"
    index = read_object(pinned(path, provenance["market_source_sha256"]), path.name)
    entries = index.pop("runs")
    header = source_header(provenance) | {"schema_version": 2}
    if encode_evidence(index) != encode_evidence(header) or not isinstance(entries, list):
        raise ValueError("unexpected market source header or cell index")
    for entry, cell in zip(entries, cells, strict=True):
        if (
            not isinstance(entry, dict)
            or entry.keys() != {"scenario_id", "sha256"}
            or entry["scenario_id"] != cell["scenario_id"]
            or not matches_pattern(SHA256, entry["sha256"])
        ):
            raise ValueError("market source index differs from the final plan")


def prepare(args: argparse.Namespace) -> dict[str, bytes]:
    origin = read_object(
        pinned(args.matrix / "provenance.json", args.provenance_sha256), "runner provenance"
    )
    if origin["split"] != "final-test" or origin["freeze_sha256"] != args.freeze_sha256:
        raise ValueError("expected final-test results from the specified freeze")
    if not matches_pattern(COMMIT, origin["experiment_commit"]):
        raise ValueError("expected the Python experiment_commit recorded by the final runner")
    _validate_build_info(origin["build"])
    profile = origin["build"]["profile"]
    if (
        profile["base"] != "release"
        or profile["debug_assertions"]
        or not matches_pattern(SHA256, origin["executable_sha256"])
    ):
        raise ValueError("expected a pinned release build")

    manifest = read_object(pinned(args.freeze / "manifest.json", args.freeze_sha256), "freeze")
    load_frozen(args.freeze, args.freeze_sha256, args.release)
    pins = manifest["files"]
    scenario = pinned(args.freeze / CONFIG_NAME, pins[CONFIG_NAME])
    dataset = read_object(
        pinned(args.freeze / "dataset-pin.json", pins["dataset-pin.json"]), "dataset"
    )
    selection = read_object(
        pinned(args.freeze / "selection.json", pins["selection.json"]), "selection"
    )
    checkpoint = pins["checkpoint.json"]
    # The registered loader enforces approval and #17 release before reading the private file.
    protocol = load_final_protocol(args.seed_manifest)
    if (
        any(
            seed in seed_range(split)
            for split in PROTOCOL["seed_ranges_inclusive"]
            for seed in protocol.seeds
        )
        or protocol.bootstrap_seed in protocol.seeds
    ):
        raise ValueError("final-test seeds overlap a reserved protocol seed space")
    cells = build_market_cells(
        parse_market_config(scenario), selection, checkpoint, protocol.seeds, "final-test"
    )
    expected = {
        "source_commit": manifest["source_commit"],
        "checkpoint_sha256": checkpoint,
        "market_config_sha256": pins[CONFIG_NAME],
        "dataset_pin_sha256": pins["dataset-pin.json"],
        "selection_sha256": pins["selection.json"],
        "protocol_sha256": protocol.protocol_sha256,
        "seed_manifest_sha256": protocol.seed_manifest_sha256,
        "plan_sha256": sha256_bytes(encode_evidence(cells)),
        "cells": len(cells),
    }
    for field, value in expected.items():
        if type(origin[field]) is not type(value) or origin[field] != value:
            raise ValueError(f"runner {field} differs from the registered experiment")
    check_source(args.matrix, origin, cells)

    rows = json.loads(
        pinned(args.matrix / "metrics.json", origin["metrics_sha256"]),
        parse_float=finite_float,
        parse_constant=finite_float,
        object_pairs_hook=unique_fields,
    )
    if (
        not isinstance(rows, list)
        or len(rows) != len(cells)
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError("expected a full array of final metrics")
    negative = sum(row["net_pnl_per_hedger"] < 0 for row in rows)
    if type(origin["negative_pnl_cells"]) is not int or origin["negative_pnl_cells"] != negative:
        raise ValueError("negative P&L count differs from the runner")
    # The analyzer checks the exact set of (policy, commission, seed) keys, not row order.
    result = analyze_protocol_matrix(rows, seed_manifest=args.seed_manifest).to_dict()
    result["matrix_provenance"] = {
        "provenance_sha256": args.provenance_sha256,
        "metrics_sha256": origin["metrics_sha256"],
        "market_source_sha256": origin["market_source_sha256"],
        "freeze_sha256": args.freeze_sha256,
        "experiment_commit": origin["experiment_commit"],
    }
    analysis = encode_evidence(result)
    public = {
        "experiment_commit": origin["experiment_commit"],
        "dataset": {
            "id": dataset["release_id"],
            "version": str(dataset["dataset_version"]),
            "sha256": dataset["manifest_sha256"],
        },
        "model": {"id": "mlp", "version": checkpoint, "sha256": checkpoint},
        "analysis_sha256": sha256_bytes(analysis),
        "scenario_sha256": pins[CONFIG_NAME],
    }
    return {
        "analysis.json": analysis,
        "scenario.json": scenario,
        "provenance.json": encode_evidence(public),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("matrix", "freeze", "release", "seed-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("provenance-sha256", "freeze-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    inputs = (args.matrix, args.freeze, args.release, args.seed_manifest)
    try:
        check_output_destination(args.output, *inputs)
        files = prepare(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            stage = Path(tmp) / "analysis"
            stage.mkdir()
            for name, data in files.items():
                (stage / name).write_bytes(data)
            # Verify ancestry, exact protocol bytes at the experiment commit, and Holm decisions.
            export_results(stage, stage / "results.csv")
            check_output_destination(args.output, *inputs)
            stage.rename(args.output)
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Final matrix analysis failed: {error}\n")
    print(json.dumps({"analysis_sha256": sha256_bytes(files["analysis.json"])}))


if __name__ == "__main__":
    main()
