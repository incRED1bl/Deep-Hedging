import json
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_final_retry_retains_both_failed_attempts_and_ignores_torn_record(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from run_market_final_test import prepare_final_cell
    from run_market_validation import encode_evidence, execute_cell, run_matrix

    simulator = tmp_path / "simulator"
    simulator.write_text(
        f"#!{sys.executable}\n"
        """import sys
from pathlib import Path

journal = Path(sys.argv[3]).parent / ".market-journal-fixture" / "journal"
journal.mkdir(parents=True)
(journal / "0000000000.jsonl").write_bytes(
    b'{"schema_version":1,"step":0}\\n{"schema_version":1,"step":1}'
)
print(f"Journal attempt retained at {journal}", file=sys.stderr)
sys.exit("Accounting overflow")
"""
    )
    simulator.chmod(0o700)
    args = SimpleNamespace(work=tmp_path / "work", executable=simulator, workers=1, limit=None)
    config = {"burn_in_days": 0, "observed_days": 2}
    effective = encode_evidence(config | {"seed": 1, "one_way_commission": 0.0})
    identifier = "final-test-fixture"
    cell = {
        "scenario_id": identifier,
        "seed": "1",
        "policy": "bs",
        "requested": {"method": "bs", "one_way_commission": 0.0},
        "effective_config_sha256": sha256(effective).hexdigest(),
    }
    prepare = partial(prepare_final_cell, cell=cell, config=config, checkpoint=b"")
    run_one = partial(execute_cell, prepare=prepare)
    for _ in range(2):
        assert run_matrix(args, [cell], {"split": "final-test"}, run_one) == 1

    first, second = map(json.loads, (args.work / "attempts.jsonl").read_text().splitlines())
    assert first["failure_details"] != second["failure_details"]
    for attempt in (first, second):
        assert attempt["completed"] == attempt["resumed"] == 0
        details = attempt["failure_details"][identifier]
        assert details["last_committed_step"] == 0
        journal = args.work / details["journal"]
        assert journal.is_relative_to(args.work / "failures")
        assert "Accounting overflow" in attempt["failed"][identifier]
        assert str(journal) in attempt["failed"][identifier]
        assert (journal / "0000000000.jsonl").read_bytes().endswith(b'"step":1}')
    assert not (args.work / "cells" / identifier).exists()
    assert not (args.work / "matrix").exists()


@pytest.mark.parametrize("failure", ["prepare", "foreign", "export"])
def test_validation_failure_before_or_after_simulator(tmp_path, monkeypatch, failure):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import run_market_validation as runner

    def prepare(handoff, pin, identifier, stage):
        if failure == "prepare":
            raise ValueError("config mismatch")
        stage.mkdir()
        (stage / "config.json").write_text('{"burn_in_days":0,"observed_days":2}')
        if failure == "foreign":
            (tmp_path / "journal").mkdir()
            (stage / ".market-journal-fixture").symlink_to(tmp_path, target_is_directory=True)
            raise ValueError("journal path mismatch")
        journal = stage / "journal"
        journal.mkdir()
        (journal / "0000000000.jsonl").write_text(
            "".join(json.dumps({"schema_version": 1, "step": step}) + "\n" for step in range(3))
        )
        return ["-c", "pass"]

    def reject_export(*args, **kwargs):
        raise ValueError("ledger mismatch")

    monkeypatch.setattr(runner, "prepare_cell", prepare)
    monkeypatch.setattr(runner, "export_cell", reject_export)
    args = SimpleNamespace(
        work=tmp_path, executable=sys.executable, handoff=None, handoff_sha256=""
    )
    with pytest.raises(ValueError, match="mismatch") as error:
        runner.run_cell(args, {"scenario_id": "validation-fixture"})
    details = error.value.details
    if failure == "foreign":
        assert (tmp_path / "journal").is_dir()
    if failure != "export":
        assert details == {"last_committed_step": None, "journal": None}
    else:
        assert details["last_committed_step"] == 2
        assert (tmp_path / details["journal"] / "0000000000.jsonl").exists()
