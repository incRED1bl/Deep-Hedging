import json
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from finmath.market_cell_export import _journal_digest
from finmath.market_matrix import CELL_FILES

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "run_market_validation.py"))


def test_resume_verifies_recorded_files_and_original_journal(tmp_path, runner):
    journal = tmp_path / "journal"
    journal.mkdir()
    chunk = journal / "0000000000.jsonl"
    chunk.write_text('{"step":0}\n')
    for name in CELL_FILES:
        (tmp_path / name).write_text("{}\n")
    files = runner["cell_hashes"](tmp_path)
    cell = {
        "scenario_id": "validation-30000-bs-0bps",
        "effective_config_sha256": files["config.json"],
    }
    receipt = cell | {"files": files, "journal_sha256": _journal_digest(journal)}
    (tmp_path / "receipt.json").write_bytes(runner["encode_evidence"](receipt))

    runner["verify_completed"](tmp_path, cell)
    chunk.write_text('{"step":1}\n')
    with pytest.raises(ValueError, match="completed cell differs from its receipt"):
        runner["verify_completed"](tmp_path, cell)

    chunk.write_text('{"step":0}\n')
    (tmp_path / "actions.json").write_text('{"records":[]}\n')
    with pytest.raises(ValueError, match="completed cell differs from its receipt"):
        runner["verify_completed"](tmp_path, cell)


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        (None, None),
        ("pin", "SHA256 differs from its pin"),
        ("commit", "source commit differs"),
        ("binary", "executable SHA256 differs"),
        ("debug", "requires a release build"),
        ("build info", "build info differs"),
    ],
)
def test_verify_build_checks_independent_pin_and_release_profile(
    tmp_path, monkeypatch, runner, defect, error
):
    commit = "1" * 40
    executable = tmp_path / "run_scenario"
    executable.write_bytes(b"pinned simulator")
    build = {
        "target": "aarch64-apple-darwin",
        "rustc_version": "rustc 1.100.1",
        "profile": {
            "base": "debug" if defect == "debug" else "release",
            "opt_level": "3",
            "debug_assertions": False,
            "debug_info": False,
        },
    }
    digest = sha256(executable.read_bytes()).hexdigest()
    pin = tmp_path / "build.json"
    pin.write_bytes(
        runner["encode_evidence"](
            {
                "source_commit": "2" * 40 if defect == "commit" else commit,
                "executable_sha256": "0" * 64 if defect == "binary" else digest,
                "build": build | {"target": "other"} if defect == "build info" else build,
            }
        )
    )
    verified = runner["verify_build"]
    inspected = []

    def read_build_info(path):
        inspected.append(path)
        return build

    monkeypatch.setitem(verified.__globals__, "_read_build_info", read_build_info)
    args = SimpleNamespace(
        executable=executable,
        build_pin=pin,
        build_pin_sha256="0" * 64 if defect == "pin" else sha256(pin.read_bytes()).hexdigest(),
    )
    if error is None:
        assert verified(args, commit) == {
            "source_commit": commit,
            "executable_sha256": digest,
            "build": build,
        }
    else:
        with pytest.raises(ValueError, match=error):
            verified(args, commit)
    assert inspected == ([] if defect in {"pin", "commit", "binary"} else [executable])


@pytest.mark.parametrize("corruption", ["directory", "source", "runs.json", "actions.json"])
def test_resume_rejects_missing_or_changed_published_payloads(tmp_path, runner, corruption):
    cell = tmp_path / "validation-30000-bs-0bps"
    cell.mkdir()
    values = {
        "source.json": {"scenario_id": cell.name},
        "run.json": {"scenario_id": cell.name, "metrics": {"net_pnl_per_hedger": -1}},
        "actions.json": {"records": []},
    }
    for name, value in values.items():
        (cell / name).write_bytes(runner["encode_evidence"](value))
    matrix = tmp_path / "matrix"
    identity = {"source_commit": "1" * 40, "executable_sha256": "2" * 64, "plan_sha256": "3" * 64}
    digest = runner["publish"](matrix, [cell], identity)
    assert runner["verify_publication"](matrix, [cell], identity) == digest

    rows = matrix / "source/market-source-cells"
    if corruption == "directory":
        rows.rename(tmp_path / "detached-cells")
    elif corruption == "source":
        (rows / f"{cell.name}.json").unlink()
    else:
        (matrix / corruption).write_text("{}\n")
    with pytest.raises(ValueError, match="source cell directory|source cell|differs from"):
        runner["verify_publication"](matrix, [cell], identity)


def test_final_publication_pins_the_metrics_for_statistics(tmp_path, runner):
    cell = tmp_path / "final-test-90000-dl-10bps"
    cell.mkdir()
    metrics = {"seed": "90000", "net_pnl_per_hedger": -1}
    for name, value in {
        "source.json": {"scenario_id": cell.name},
        "run.json": {"scenario_id": cell.name, "metrics": metrics},
        "actions.json": {"records": []},
    }.items():
        (cell / name).write_bytes(runner["encode_evidence"](value))
    identity = {
        "split": "final-test",
        "source_commit": "1" * 40,
        "executable_sha256": "2" * 64,
        "plan_sha256": "3" * 64,
        "freeze_sha256": "4" * 64,
        "seed_manifest_sha256": "5" * 64,
    }
    matrix = tmp_path / "matrix"
    digest = runner["publish"](matrix, [cell], identity)
    index = json.loads((matrix / "source/market-source.json").read_bytes())
    assert index["split"] == "final-test"
    assert index["final_test_included"] is True
    assert index["freeze_sha256"] == identity["freeze_sha256"]
    metrics_file = matrix / "metrics.json"
    assert json.loads(metrics_file.read_bytes()) == [metrics]
    provenance = json.loads((matrix / "provenance.json").read_bytes())
    assert provenance["metrics_sha256"] == sha256(metrics_file.read_bytes()).hexdigest()
    assert runner["verify_publication"](matrix, [cell], identity) == digest

    metrics_file.write_text("[]\n")
    with pytest.raises(ValueError, match="published metrics.json differs"):
        runner["verify_publication"](matrix, [cell], identity)
