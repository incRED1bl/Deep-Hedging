"""Add the two missing action headers to a pinned #16 archive before #17 finalization."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.market_evidence import (
    ACTIONS_NAME,
    EVIDENCE_NAME,
    EVIDENCE_PURPOSE,
    POLICIES,
    check_output_destination,
    encode_evidence,
    parse_evidence_object,
    read_interactive_evidence,
)
from finmath.validation_evidence import FEES_BPS, VALIDATION_SEEDS, sha256_bytes


def _check_validation(report: dict, actions: dict) -> None:
    if (
        type(report["schema_version"]) is not int
        or report["schema_version"] != 1
        or report["purpose"] != EVIDENCE_PURPOSE
        or report["split"] != "validation"
        or report["status"] != "passed"
        or report["fixture_only"] is not False
        or report["final_test_included"] is not False
        or len(set(report["figures"])) != len(report["figures"])
    ):
        raise ValueError("expected a passed research validation report without final-test inputs")
    if actions.keys() != {"records"} or not isinstance(actions["records"], list):
        raise ValueError("expected archived actions.json with only a records array")
    expected = {
        f"validation-{seed}-{policy}-{fee}bps"
        for seed, policy, fee in product(VALIDATION_SEEDS, POLICIES, FEES_BPS)
    }
    dl = {identifier for identifier in expected if "-dl-" in identifier}
    runs, scenarios = report["runs"], report["scenario_ids"]
    if (
        not isinstance(runs, list)
        or len(runs) != len(expected)
        or {run["scenario_id"] for run in runs if run["status"] == "completed"} != expected
        or not isinstance(scenarios, list)
        or len(scenarios) != len(dl)
        or set(scenarios) != dl
        or {record["scenario_id"] for record in actions["records"]} != dl
    ):
        raise ValueError("expected all completed validation cells and their DL actions")


def prepare_archive(evidence: Path, evidence_sha256: str, output: Path) -> dict:
    """Preserve the archived records and figures, changing only the envelope and its pin."""
    check_output_destination(output, evidence)
    files = read_interactive_evidence(evidence, evidence_sha256, missing_source=False)
    report = parse_evidence_object(files.pop(EVIDENCE_NAME), EVIDENCE_NAME)
    digests = {name: sha256_bytes(data) for name, data in files.items()}
    if report["artifact_sha256"] != digests:
        raise ValueError("archived artifacts differ from their pinned SHA256 inventory")
    actions = parse_evidence_object(files[ACTIONS_NAME], ACTIONS_NAME)
    _check_validation(report, actions)

    files[ACTIONS_NAME] = encode_evidence(actions | {"schema_version": 1, "split": "validation"})
    actions_pin = sha256_bytes(files[ACTIONS_NAME])
    report["artifact_sha256"][ACTIONS_NAME] = actions_pin
    files[EVIDENCE_NAME] = encode_evidence(report)
    pin = sha256_bytes(files[EVIDENCE_NAME])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "evidence"
        draft.mkdir()
        for name, data in files.items():
            (draft / name).write_bytes(data)
        if read_interactive_evidence(draft, pin, missing_source=False) != files:
            raise ValueError("prepared evidence differs from its expected bytes")
        check_output_destination(output, evidence)
        draft.rename(output)
    return {
        "output": str(output),
        "original_evidence_sha256": evidence_sha256,
        "evidence_sha256": pin,
        "original_actions_sha256": digests[ACTIONS_NAME],
        "actions_sha256": actions_pin,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare_archive(args.evidence, args.evidence_sha256, args.output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Validation archive preparation failed: {error}\n")
    print(encode_evidence(result).decode(), end="")


if __name__ == "__main__":
    main()
