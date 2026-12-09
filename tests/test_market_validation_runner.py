import runpy
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_resume_verifies_recorded_files_and_original_journal(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    runner = runpy.run_path(str(SCRIPTS / "run_market_validation.py"))
    journal = tmp_path / "journal"
    journal.mkdir()
    chunk = journal / "0000000000.jsonl"
    chunk.write_text('{"step":0}\n')
    for name in runner["CELL_FILES"]:
        (tmp_path / name).write_text("{}\n")
    files = runner["cell_hashes"](tmp_path)
    cell = {
        "scenario_id": "validation-30000-bs-0bps",
        "effective_config_sha256": files["config.json"],
    }
    receipt = cell | {"files": files, "journal_sha256": runner["_journal_digest"](journal)}
    (tmp_path / "receipt.json").write_bytes(runner["encode_evidence"](receipt))

    runner["verify_completed"](tmp_path, cell)
    chunk.write_text('{"step":1}\n')
    with pytest.raises(ValueError, match="completed cell differs from its receipt"):
        runner["verify_completed"](tmp_path, cell)

    chunk.write_text('{"step":0}\n')
    (tmp_path / "actions.json").write_text('{"records":[]}\n')
    with pytest.raises(ValueError, match="completed cell differs from its receipt"):
        runner["verify_completed"](tmp_path, cell)
