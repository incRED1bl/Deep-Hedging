import runpy
import subprocess
from pathlib import Path

import pytest


def test_generator_rejects_changed_scorer_at_the_same_commit(tmp_path):
    runner = Path(__file__).resolve().parents[2] / "scripts/run_market_calibration.py"
    generator_commit = runpy.run_path(str(runner))["generator_commit"]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    scorer = tmp_path / "src/finmath/calibration/objective.py"
    scorer.parent.mkdir(parents=True)
    scorer.write_text("criterion = 'original'\n")
    git("add", "src/finmath")
    git("-c", "user.name=Tests", "-c", "user.email=tests@example.com", "commit", "-qm", "scorer")
    commit = generator_commit(tmp_path)

    scorer.write_text("criterion = 'modified'\n")
    assert git("rev-parse", "HEAD") == commit
    with pytest.raises(ValueError, match="calibration generator has local changes"):
        generator_commit(tmp_path)

    git("restore", "src/finmath")
    assert generator_commit(tmp_path) == commit
