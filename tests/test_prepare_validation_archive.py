"""Static #16 archive migration tests. Full model verification stays in finalize."""

import json
import runpy
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from finmath.market_evidence import ACTIONS_NAME, EVIDENCE_NAME, encode_evidence

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_validation_archive.py"
FIGURE = "positions-and-trades.svg"


@pytest.fixture
def archive(tmp_path):
    source = tmp_path / "review-evidence"
    source.mkdir()
    runs = [
        {"scenario_id": f"validation-{seed}-{policy}-{fee}bps", "status": "completed"}
        for seed, policy, fee in product(
            range(30000, 30050), ("bs", "leland", "band", "dl"), (0, 5, 10, 20, 40)
        )
    ]
    scenarios = [run["scenario_id"] for run in runs if "-dl-" in run["scenario_id"]]
    records = [
        {"scenario_id": scenario, "observation_step": step, "target_fraction": 0.1234567890123456}
        for scenario, step in product(scenarios, (500, 501))
    ]
    (source / ACTIONS_NAME).write_bytes(encode_evidence({"records": records}))
    (source / FIGURE).write_bytes(b"<svg></svg>\n")
    report = {
        "schema_version": 1,
        "purpose": "interactive_market_validation",
        "split": "validation",
        "status": "passed",
        "fixture_only": False,
        "final_test_included": False,
        "figures": [FIGURE],
        "scenario_ids": scenarios,
        "runs": runs,
        "source_sha256": "a" * 64,
        "artifact_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in source.iterdir()},
    }
    (source / EVIDENCE_NAME).write_bytes(encode_evidence(report))
    return source, tmp_path / "prepared", runpy.run_path(str(SCRIPT))


def test_archive_cli_changes_only_headers_and_action_pin(archive, capsys):
    source, output, script = archive
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    pin = sha256(original[EVIDENCE_NAME]).hexdigest()
    script["main"](["--evidence", str(source), "--evidence-sha256", pin, "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    actions = encode_evidence(
        json.loads(original[ACTIONS_NAME]) | {"schema_version": 1, "split": "validation"}
    )
    report = json.loads(original[EVIDENCE_NAME])
    report["artifact_sha256"][ACTIONS_NAME] = sha256(actions).hexdigest()
    expected = original | {ACTIONS_NAME: actions, EVIDENCE_NAME: encode_evidence(report)}
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    for name, field in ((EVIDENCE_NAME, "evidence_sha256"), (ACTIONS_NAME, "actions_sha256")):
        assert result["original_" + field] == sha256(original[name]).hexdigest()
        assert result[field] == sha256(expected[name]).hexdigest()
    with pytest.raises(ValueError, match="only a records array"):
        script["prepare_archive"](output, result["evidence_sha256"], output.with_name("again"))
    for destination in (source / "nested", output):
        with pytest.raises(ValueError, match="destination"):
            script["prepare_archive"](source, pin, destination)


@pytest.mark.parametrize("name", [EVIDENCE_NAME, ACTIONS_NAME, FIGURE])
def test_archive_rejects_modified_bytes(archive, name):
    source, output, script = archive
    pin = sha256((source / EVIDENCE_NAME).read_bytes()).hexdigest()
    with (source / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        script["prepare_archive"](source, pin, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "defect", ["fixture", "final", "status", "missing", "extra", "actions", "split"]
)
def test_archive_rejects_invalid_repinned_input(archive, defect):
    source, output, script = archive
    report = json.loads((source / EVIDENCE_NAME).read_bytes())
    if defect == "fixture":
        report["fixture_only"] = True
    elif defect == "final":
        report["final_test_included"] = True
    elif defect == "status":
        report["status"] = "blocked"
    elif defect == "missing":
        report["runs"].pop()
    elif defect == "extra":
        report["artifact_sha256"]["unknown.svg"] = "0" * 64
    else:
        actions = json.loads((source / ACTIONS_NAME).read_bytes())
        if defect == "split":
            actions["split"] = "final-test"
        else:
            actions["records"].clear()
        data = encode_evidence(actions)
        (source / ACTIONS_NAME).write_bytes(data)
        report["artifact_sha256"][ACTIONS_NAME] = sha256(data).hexdigest()
    data = encode_evidence(report)
    (source / EVIDENCE_NAME).write_bytes(data)
    with pytest.raises(ValueError):
        script["prepare_archive"](source, sha256(data).hexdigest(), output)
    assert not output.exists()
