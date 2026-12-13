"""Plan the #16 interactive validation and verify its transfer into the #17 freeze.

See the static transfer and inference tests.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from finmath import market_evidence
from finmath.data_release import read_seeds, verify_release
from finmath.freeze_evidence import load_frozen, verify_payload
from finmath.hedge_diagnostics import read_hedge_trace, render_figure
from finmath.market_evidence import (
    ACTIONS_NAME,
    CONFIG_NAME,
    EVIDENCE_NAME,
    EVIDENCE_PURPOSE,
    PLAN_NAME,
    POLICIES,
    PROTOCOL_POPULATION,
    SOURCE_NAME,
    build_market_plan,
    build_plan_provenance,
    check_output_destination,
    encode_evidence,
    matches_pattern,
    parse_evidence_object,
    parse_market_config,
    read_evidence_file,
    read_handoff,
    read_interactive_evidence,
    read_release_provenance,
    verify_interactive_transfer,
    verify_market_release_config,
)
from finmath.market_matrix import FIGURE_CELL, FIGURE_WINDOW, read_validation_matrix
from finmath.market_source import CELL_DIRECTORY, stage_market_source
from finmath.training_artifacts import prepare_freeze
from finmath.validation_evidence import (
    CHECKPOINT_GRID,
    FEES_BPS,
    SHA256,
    VALIDATION_SEEDS,
    sha256_bytes,
)

# Keep the market-cell exporter in PR #79 compatible with the extracted helpers.
_bytes = encode_evidence
_check_destination = check_output_destination
_execution_orders = market_evidence._execution_orders
_file = read_evidence_file
_object = parse_evidence_object
_read_handoff = read_handoff
_sha = sha256_bytes
_verify_run = market_evidence._verify_run


__all__ = [
    "ACTIONS_NAME",
    "CONFIG_NAME",
    "EVIDENCE_NAME",
    "EVIDENCE_PURPOSE",
    "PLAN_NAME",
    "PROTOCOL_POPULATION",
    "SOURCE_NAME",
    "finalize_freeze",
    "report_validation",
    "prepare_handoff",
    "verify_interactive_transfer",
]


def _write_files(directory: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (directory / name).write_bytes(data)


def prepare_handoff(
    registry_path: Path,
    selection_path: Path,
    selection_sha256: str,
    release: Path,
    market_config: Path,
    market_config_sha256: str,
    market_commit: str,
    output: Path,
    *,
    classical_path: Path,
    classical_sha256: str,
) -> dict:
    """Prepare a pinned selected candidate and a plan for all interactive validation cells."""
    from finmath.validation_jobs import load_registry
    from finmath.validation_replay import _read_replay, _selection_report

    check_output_destination(output, release)
    if not matches_pattern(SHA256, selection_sha256) or not matches_pattern(
        SHA256, market_config_sha256
    ):
        raise ValueError("selection and market config require independent SHA256 pins")
    registry = load_registry(registry_path)
    registry.check_output_path(output)
    selection_data = read_evidence_file(selection_path, selection_sha256)
    selection = parse_evidence_object(selection_data, "selection.json")
    config_data = read_evidence_file(market_config, market_config_sha256)
    config = parse_market_config(config_data)
    selected = selection.get("model")
    if not isinstance(selected, dict) or selection.get("status") != "selected":
        raise ValueError("expected a completed, independently pinned replay selection")
    if missing := CHECKPOINT_GRID - registry.checkpoints.keys():
        raise ValueError(f"{len(missing)} model candidates are unreported in the verified registry")
    if not matches_pattern(SHA256, classical_sha256):
        raise ValueError("classical replay requires an independent SHA256 pin")
    classical, digest = _read_replay(classical_path, classical_sha256)
    if encode_evidence(selection) != encode_evidence(
        _selection_report(registry, classical, digest)
    ):
        raise ValueError("selection audit differs from the verified training and classical replay")
    job = registry.source_for((selected["width"], selected["learning_rate"], selected["epoch"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        prepared = Path(temp) / "handoff"
        prepared.mkdir()
        candidate = prepared / "candidate"
        freeze = prepare_freeze(
            job.results_path,
            candidate,
            receipt_path=job.receipt_path,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
        )
        verify_release(release, candidate / "dataset-pin.json", allow_fixture=False)
        dataset_pin = parse_evidence_object(
            read_evidence_file(candidate / "dataset-pin.json"), "dataset-pin.json"
        )
        release_manifest = parse_evidence_object(
            read_evidence_file(release / "manifest.json"), "release manifest"
        )
        if release_manifest["generation_mode"] != "exogenous_pretrain" or sorted(
            read_seeds(release / "validation-seeds.json")
        ) != list(VALIDATION_SEEDS):
            raise ValueError("expected the pinned exogenous release for protocol validation")
        verify_market_release_config(config, release)
        release_provenance = read_release_provenance(release)
        expected_selection_provenance = {
            **release_provenance,
            "dataset_pin": dataset_pin,
            "training_source_commit": registry.source_commit,
            "normalization_sha256": registry.normalization_sha256,
            "registry_sha256": registry.sha256,
        }
        provenance = selection.get("provenance", {})
        if not isinstance(provenance, dict) or any(
            provenance.get(key) != value for key, value in expected_selection_provenance.items()
        ):
            raise ValueError("selection provenance differs from the verified registry and release")
        run = parse_evidence_object(read_evidence_file(candidate / "run.json"), "run.json")
        if run["source_commit"] != registry.source_commit or any(
            run[f"{split}_seeds"] != list(map(str, read_seeds(release / f"{split}-seeds.json")))
            for split in ("train", "validation")
        ):
            raise ValueError("prepared run seeds or training source differ from the pinned input")
        plan_provenance = build_plan_provenance(
            market_commit=market_commit,
            market_config_sha256=market_config_sha256,
            release_provenance=release_provenance,
            dataset_pin=dataset_pin,
            run=run,
            checkpoint_sha256=freeze["checkpoint_sha256"],
            selection_sha256=selection_sha256,
            normalization_sha256=registry.normalization_sha256,
        )
        plan_data = encode_evidence(build_market_plan(config, selection, plan_provenance))
        handoff_data = encode_evidence(
            {
                "schema_version": 1,
                "purpose": "selected_candidate_market_handoff",
                "split": "validation",
                "final_test_included": False,
                "candidate_preparation_sha256": freeze["preparation_sha256"],
                "files": {PLAN_NAME: sha256_bytes(plan_data), CONFIG_NAME: market_config_sha256},
            }
        )
        _write_files(
            prepared,
            {CONFIG_NAME: config_data, PLAN_NAME: plan_data, "handoff.json": handoff_data},
        )
        check_output_destination(output, release)
        registry.check_output_path(output)
        prepared.rename(output)
    return {
        "output": str(output),
        "handoff_sha256": sha256_bytes(handoff_data),
        "market_plan_sha256": sha256_bytes(plan_data),
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "cells": len(VALIDATION_SEEDS) * len(POLICIES) * len(FEES_BPS),
    }


def _transfer_metadata(
    preparation: dict, files: dict[str, bytes], market_source_sha256: str
) -> dict:
    provenance = parse_evidence_object(files[PLAN_NAME], PLAN_NAME)["provenance"]
    return {
        "source_commit": provenance["market_source_commit"],
        "kaggle": preparation["kaggle"],
        "normalization_sha256": preparation["normalization_sha256"],
        "calibration_sha256": provenance["calibration_sha256"],
        "files": {name: sha256_bytes(data) for name, data in files.items()}
        | {SOURCE_NAME: market_source_sha256},
    }


def report_validation(
    handoff: Path,
    handoff_sha256: str,
    release: Path,
    work: Path,
    market_source_sha256: str,
    output: Path,
) -> dict:
    """Publish a checked validation report without creating a freeze or changing selection."""
    check_output_destination(output, handoff, release, work)
    if not matches_pattern(SHA256, market_source_sha256):
        raise ValueError("supply the independent SHA256 of the producer's market-source.json")
    preparation, files = read_handoff(handoff, handoff_sha256)
    plan = parse_evidence_object(files[PLAN_NAME], PLAN_NAME)
    config = parse_market_config(files[CONFIG_NAME])
    selection = parse_evidence_object(files["selection.json"], "selection.json")
    # Use only protocol cell identifiers as input paths.
    expected = build_market_plan(config, selection, plan["provenance"])
    if encode_evidence(plan) != encode_evidence(expected):
        raise ValueError("handoff does not contain the complete protocol validation plan")
    plan_sha256 = sha256_bytes(files[PLAN_NAME])
    matrix = read_validation_matrix(work, plan, plan_sha256, handoff_sha256, market_source_sha256)
    provenance = parse_evidence_object(matrix["provenance.json"], "provenance.json")
    actions = parse_evidence_object(matrix[ACTIONS_NAME], ACTIONS_NAME)["records"]
    runs = parse_evidence_object(matrix["runs.json"], "runs.json")["runs"]
    dl_ids = [cell["scenario_id"] for cell in plan["cells"] if cell["policy"] == "dl"]

    agent, first, last = FIGURE_WINDOW
    trace = read_hedge_trace(
        work / "cells" / FIGURE_CELL / "journal", agent=agent, start=first, end=last
    )
    figure = "positions-and-trades.svg"
    measurements = ("positions", "trades")
    artifacts = {
        ACTIONS_NAME: encode_evidence(
            {"schema_version": 1, "split": "validation", "records": actions}
        ),
        figure: render_figure(
            trace,
            label=FIGURE_CELL,
            measurements=measurements,
            opening_anchor=first == config["burn_in_days"],
            suffix=".svg",
        ),
    }
    report = {
        "schema_version": 1,
        "purpose": EVIDENCE_PURPOSE,
        "split": "validation",
        "status": "passed",
        "fixture_only": False,
        "final_test_included": False,
        "source_commit": provenance["source_commit"],
        "executable_sha256": provenance["executable_sha256"],
        "checkpoint_sha256": sha256_bytes(files["checkpoint.json"]),
        "plan_sha256": plan_sha256,
        "source_sha256": market_source_sha256,
        "provenance": plan["provenance"],
        "scenario_ids": dl_ids,
        "runs": runs,
        "figures": [figure],
        "figure_windows": {
            figure: {
                "scenario_id": FIGURE_CELL,
                "hedger_id": agent,
                "first_step": first,
                "last_step": last,
                "measurements": list(measurements),
            }
        },
        "artifact_sha256": {name: sha256_bytes(data) for name, data in artifacts.items()},
        "limitations": (
            "Replay assumes continuous lots and full fills at the next close. Market orders "
            "face lot rounding, position limits, partial fills and endogenous prices. "
            "The figure covers one hedger and one window. Validation checks the selected "
            "checkpoint and sampled decisions without reselecting it or establishing superiority."
        ),
    }
    artifacts[EVIDENCE_NAME] = encode_evidence(report)
    pin = sha256_bytes(artifacts[EVIDENCE_NAME])
    files.update(artifacts)
    verify_payload(
        files | {SOURCE_NAME: matrix[SOURCE_NAME]},
        _transfer_metadata(preparation, files, market_source_sha256),
        release,
        candidate=handoff / "candidate",
        cell_directory=work / "matrix" / "source" / CELL_DIRECTORY,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "evidence"
        staged.mkdir()
        _write_files(staged, artifacts)
        if read_interactive_evidence(staged, pin, missing_source=False) != artifacts:
            raise ValueError("staged validation artifacts differ from the checked report")
        check_output_destination(output, handoff, release, work)
        staged.rename(output)
    return {
        "output": str(output),
        "evidence_sha256": pin,
        "market_source_sha256": market_source_sha256,
        "cells": len(runs),
        "dl_scenarios": len(dl_ids),
        "actions": len(actions),
        "negative_pnl_cells": provenance["negative_pnl_cells"],
    }


def finalize_freeze(
    handoff: Path,
    handoff_sha256: str,
    release: Path,
    evidence: Path,
    evidence_sha256: str | None,
    output: Path,
    *,
    market_source: Path | None = None,
    market_source_sha256: str | None = None,
) -> dict:
    """Materialize the established freeze bundle after verifying interactive evidence."""
    check_output_destination(output, handoff, release, evidence)
    preparation, files = read_handoff(handoff, handoff_sha256)
    missing_source = market_source is None or not market_source.is_file()
    files.update(
        read_interactive_evidence(evidence, evidence_sha256, missing_source=missing_source)
    )
    if not matches_pattern(SHA256, market_source_sha256):
        raise ValueError("supply the independent SHA256 of the producer's market-source.json")

    manifest = {
        "schema_version": 1,
        "purpose": "research_freeze",
        "final_test_included": False,
        "fees_bps": list(FEES_BPS),
        "handoff_sha256": handoff_sha256,
        **_transfer_metadata(preparation, files, market_source_sha256),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "freeze"
        staged.mkdir()
        manifest_data = encode_evidence(manifest)
        manifest_sha256 = sha256_bytes(manifest_data)
        _write_files(staged, files | {"manifest.json": manifest_data})
        stage_market_source(market_source, market_source_sha256, staged)
        load_frozen(staged, manifest_sha256, release)
        check_output_destination(output, handoff, release, evidence)
        staged.rename(output)
    return {"output": str(output), "manifest_sha256": manifest_sha256}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="plan the interactive validation")
    for name in ("registry", "selection", "classical", "market-config"):
        prepare.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection-sha256", "classical-sha256", "market-config-sha256", "market-commit"):
        prepare.add_argument(f"--{name}", required=True)
    report = commands.add_parser(
        "report", help="verify the completed validation matrix and report it"
    )
    report.add_argument("--work", type=Path, required=True)
    report.add_argument("--market-source-sha256", required=True)
    finalize = commands.add_parser("finalize", help="verify market evidence and prepare freeze")
    for command in (report, finalize):
        command.add_argument("--handoff", type=Path, required=True)
        command.add_argument("--handoff-sha256", required=True)
    finalize.add_argument("--evidence", type=Path, required=True)
    finalize.add_argument("--evidence-sha256")
    finalize.add_argument("--market-source", type=Path)
    finalize.add_argument("--market-source-sha256")
    for command in (prepare, report, finalize):
        command.add_argument("--release", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_handoff(
                args.registry,
                args.selection,
                args.selection_sha256,
                args.release,
                args.market_config,
                args.market_config_sha256,
                args.market_commit,
                args.output,
                classical_path=args.classical,
                classical_sha256=args.classical_sha256,
            )
        elif args.command == "report":
            result = report_validation(
                args.handoff,
                args.handoff_sha256,
                args.release,
                args.work,
                args.market_source_sha256,
                args.output,
            )
        else:
            result = finalize_freeze(
                args.handoff,
                args.handoff_sha256,
                args.release,
                args.evidence,
                args.evidence_sha256,
                args.output,
                market_source=args.market_source,
                market_source_sha256=args.market_source_sha256,
            )
        print(encode_evidence(result).decode(), end="")
    except (
        AttributeError,
        BadZipFile,
        LookupError,
        OSError,
        TypeError,
        ValueError,
        ArithmeticError,
    ) as error:
        parser.exit(1, f"Market handoff failed: {error}\n")


if __name__ == "__main__":
    main()
