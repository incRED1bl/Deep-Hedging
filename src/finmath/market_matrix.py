"""Shared validation runner receipts and matrix publication checks."""

from pathlib import Path

from finmath.data_release import sha256_file
from finmath.experiments.registry import _validate_build_info
from finmath.market_cell_export import _journal_digest
from finmath.market_evidence import (
    SOURCE_NAME,
    encode_evidence,
    parse_evidence_object,
    read_evidence_file,
    sha256_bytes,
)

CELL_FILES = ("config.json", "source.json", "run.json", "actions.json")
FIGURE_CELL = "validation-30000-dl-0bps"
FIGURE_WINDOW = (160, 500, 520)


def verify_release_build(build: dict) -> None:
    _validate_build_info(build)
    if build["profile"]["base"] != "release" or build["profile"]["debug_assertions"]:
        raise ValueError("market execution requires a release build without debug assertions")


def load_object(path: Path) -> dict:
    return parse_evidence_object(read_evidence_file(path), path.name)


def cell_hashes(directory: Path) -> dict[str, str]:
    if any(path.is_symlink() or not path.is_file() for path in map(directory.joinpath, CELL_FILES)):
        raise ValueError(f"expected regular cell files: {directory}")
    return {name: sha256_file(directory / name) for name in CELL_FILES}


def verify_completed(directory: Path, cell: dict) -> dict:
    if directory.is_symlink() or (directory / "journal").is_symlink():
        raise ValueError(f"expected regular cell and journal directories: {directory}")
    receipt = load_object(directory / "receipt.json")
    if (
        receipt["scenario_id"] != cell["scenario_id"]
        or receipt["files"] != cell_hashes(directory)
        or receipt["files"]["config.json"] != cell["effective_config_sha256"]
        or _journal_digest(directory / "journal") != receipt["journal_sha256"]
    ):
        raise ValueError(f"{cell['scenario_id']}: completed cell differs from its receipt")
    return receipt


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


def verified_matrix_files(
    matrix: Path, directories: list[Path], identity: dict, digest: str
) -> dict[str, bytes]:
    """Return only the exact payloads reproduced from the completed cells."""
    files = matrix_files(directories, identity, digest)
    for name, expected in files.items():
        if read_evidence_file(matrix / name) != expected:
            raise ValueError(f"published {name} differs from the completed cells")
    return files


def read_validation_matrix(
    work: Path, plan: dict, plan_sha256: str, handoff_sha256: str, source_sha256: str
) -> dict[str, bytes]:
    """Bind the runner publication to both independent pins and all original receipts."""
    matrix = work / "matrix"
    cells = work / "cells"
    if any(path.is_symlink() for path in (work, matrix, matrix / "source", cells)):
        raise ValueError("expected regular validation work directories")
    identity = load_object(work / "identity.json")
    if identity.get("split", "validation") != "validation":
        raise ValueError("expected validation runner output")
    data = read_evidence_file(matrix / "source" / SOURCE_NAME, source_sha256)
    source = parse_evidence_object(data, SOURCE_NAME)
    expected = {
        "handoff_sha256": handoff_sha256,
        "plan_sha256": plan_sha256,
        "provenance": plan["provenance"],
        "source_commit": plan["provenance"]["market_source_commit"],
        "executable_sha256": source["executable_sha256"],
        "build": identity["build"],
    }
    header = {key: value for key, value in source.items() if key != "runs"}
    expected_header = source_header(expected) | {"schema_version": 2}
    if encode_evidence(identity) != encode_evidence(expected) or encode_evidence(
        header
    ) != encode_evidence(expected_header):
        raise ValueError("validation matrix differs from the pinned handoff or market source")
    verify_release_build(identity["build"])
    identifiers = [cell["scenario_id"] for cell in plan["cells"]]
    if [entry["scenario_id"] for entry in source["runs"]] != identifiers:
        raise ValueError("published source index differs from the validation plan")
    directories = [cells / identifier for identifier in identifiers]
    if any(directory.is_symlink() for directory in directories):
        raise ValueError("expected regular validation cell directories")
    files = verified_matrix_files(matrix, directories, identity, source_sha256)
    runs = parse_evidence_object(files["runs.json"], "runs.json")["runs"]
    for directory, cell, run in zip(directories, plan["cells"], runs, strict=True):
        receipt = verify_completed(directory, cell)
        # The runner writes source.json in canonical form. Its receipt must agree
        # with the run commitment independently checked against the indexed source.
        if (
            run["scenario_id"] != cell["scenario_id"]
            or run["journal_sha256"] != receipt["journal_sha256"]
            or run["source_record_sha256"] != receipt["files"]["source.json"]
        ):
            raise ValueError(f"{directory.name}: published run differs from the cell receipt")
    return files | {SOURCE_NAME: data}
