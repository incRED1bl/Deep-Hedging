"""Opt-in regeneration check for the independent Black–Scholes reference."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/black-scholes-finite-extremes.json"
GENERATOR = ROOT / "scripts/regenerate_option_reference.py"


def test_regenerates_all_finite_extreme_metrics(tmp_path: Path) -> None:
    mpmath = pytest.importorskip("mpmath")
    if mpmath.__version__ != "1.3.0":
        pytest.skip("Reference regeneration requires mpmath 1.3.0")
    fixture = json.loads(FIXTURE.read_bytes())
    for case in fixture["cases"]:
        case["expected"] = dict.fromkeys(case["expected"], None)
    destination = tmp_path / FIXTURE.name
    destination.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    command = [sys.executable, "-I", str(GENERATOR), str(destination)]
    result = subprocess.run([*command, "--write"], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert destination.read_bytes() == FIXTURE.read_bytes()
