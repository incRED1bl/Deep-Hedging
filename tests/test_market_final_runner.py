"""Verify Python revision pins without opening any final-test inputs."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Tests", "-c", "user.email=tests@example.com", *args],
        cwd=root,
        text=True,
    ).strip()


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import run_market_final_test

    git(tmp_path, "init", "-q")
    package = tmp_path / "src/finmath/__init__.py"
    package.parent.mkdir(parents=True)
    package.touch()
    (tmp_path / ".gitignore").write_text(".venv/\nartifacts/\n__pycache__/\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "Initial runner")
    monkeypatch.setattr(run_market_final_test, "ROOT", tmp_path)
    monkeypatch.setattr(run_market_final_test, "finmath", SimpleNamespace(__file__=str(package)))
    return run_market_final_test


def test_resume_requires_the_same_python_commit_with_the_same_simulator(
    runner, tmp_path, monkeypatch
):
    for folder in (".venv", "artifacts", "src/finmath/__pycache__"):
        directory = tmp_path / folder
        directory.mkdir()
        (directory / "local").touch()
    executable = tmp_path / "artifacts/local"
    args = SimpleNamespace(work=tmp_path / "work", executable=executable, workers=1, limit=None)
    identity = {
        "split": "final-test",
        "source_commit": "a" * 40,
        "executable_sha256": sha256(executable.read_bytes()).hexdigest(),
        "plan_sha256": "b" * 64,
        "freeze_sha256": "c" * 64,
        "seed_manifest_sha256": "d" * 64,
    }
    # An empty synthetic plan exercises the real resume and publication path without workers.
    monkeypatch.setattr(runner, "verify_inputs", lambda _: ([], identity.copy(), {}, b""))
    assert runner.run(args) == 0
    expected = git(tmp_path, "rev-parse", "HEAD")
    for name in ("identity.json", "matrix/provenance.json"):
        pins = json.loads((args.work / name).read_bytes())
        assert pins["experiment_commit"] == expected
        assert pins["source_commit"] == identity["source_commit"]
    assert runner.run(args) == 0

    (tmp_path / "src/finmath/__init__.py").write_text("# Updated metrics\n")
    git(tmp_path, "commit", "-qam", "Update metrics")
    with pytest.raises(ValueError, match="existing run uses a different"):
        runner.run(args)


@pytest.mark.parametrize(
    "name",
    [
        "src/finmath/__init__.py",
        "src/finmath/new.py",
        "scripts/run_market_validation.py",
        "research/protocol-v1.json",
    ],
)
def test_dirty_sources_fail_before_input_verification(runner, tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("changed")
    if name.startswith("scripts/"):
        git(tmp_path, "add", name)
    with pytest.raises(ValueError, match="runner has local changes"):
        runner.run(SimpleNamespace())


def test_rejects_an_import_from_another_checkout(runner, tmp_path):
    runner.finmath.__file__ = str(tmp_path / "other/src/finmath/__init__.py")
    with pytest.raises(ValueError, match="finmath package from this checkout"):
        runner.run(SimpleNamespace())


def test_rechecks_head_after_input_verification(runner, tmp_path, monkeypatch):
    def verify_inputs(_):
        git(tmp_path, "commit", "--allow-empty", "-qm", "Another revision")
        return [], {}, {}, b""

    monkeypatch.setattr(runner, "verify_inputs", verify_inputs)
    with pytest.raises(ValueError, match="HEAD changed during input verification"):
        runner.run(SimpleNamespace())
