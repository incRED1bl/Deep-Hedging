"""Synthetic registered inputs for final-analysis tests."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from finmath.statistics import final_protocol

PROTOCOL = Path(__file__).resolve().parents[1] / "research/protocol-v1.json"


@pytest.fixture
def synthetic_final_inputs(tmp_path, monkeypatch):
    directory = tmp_path / "registration"
    directory.mkdir()
    manifest = directory / "synthetic-seeds.json"
    manifest.write_text(json.dumps([str(i) for i in range(1000, 1050)]), encoding="utf-8")
    protocol = json.loads(PROTOCOL.read_bytes())
    protocol.update(status="approved", team_review_completed=True)
    protocol["final_test_seed_manifest"]["sha256"] = sha256(manifest.read_bytes()).hexdigest()
    # Synthetic post-freeze fixture: opt into used_for_runs for final-mode tests.
    protocol["final_test_seed_manifest"]["used_for_runs"] = True
    protocol_path = directory / "synthetic-protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(final_protocol, "REGISTERED_PROTOCOL", protocol_path)
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", sha256(protocol_path.read_bytes()).hexdigest()
    )
    return {"seed_manifest": manifest}
