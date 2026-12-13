"""Verify Python revision pins without opening any final-test inputs."""

import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Tests", "-c", "user.email=tests@example.com", *args],
        cwd=root,
        text=True,
    ).strip()


def write_required_files(root: Path, text: str = "") -> Path:
    import run_market_final_test

    for rel in run_market_final_test.REQUIRED_TRACKED_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root / "src/finmath/__init__.py"


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import run_market_final_test

    git(tmp_path, "init", "-q")
    package = write_required_files(tmp_path)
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


def test_rejects_nested_ignored_copy_without_own_git(runner, tmp_path, monkeypatch):
    nested = tmp_path / "artifacts/review"
    package = write_required_files(nested, text="# unpacked archive\n")
    monkeypatch.setattr(runner, "ROOT", nested)
    monkeypatch.setattr(runner, "finmath", SimpleNamespace(__file__=str(package)))
    with pytest.raises(ValueError, match="own Git checkout root"):
        runner.experiment_commit()
    with pytest.raises(ValueError, match="own Git checkout root"):
        runner.run(SimpleNamespace())


def test_rejects_untracked_directory_outside_git(runner, tmp_path_factory, monkeypatch):
    unpacked = tmp_path_factory.mktemp("archive-copy")
    package = write_required_files(unpacked, text="# unpacked archive\n")
    monkeypatch.setattr(runner, "ROOT", unpacked)
    monkeypatch.setattr(runner, "finmath", SimpleNamespace(__file__=str(package)))
    with pytest.raises(ValueError, match="requires a Git checkout"):
        runner.experiment_commit()


@pytest.mark.parametrize(
    "missing_file",
    ["scripts/run_market_final_test.py", "src/finmath/__init__.py", "pyproject.toml"],
)
def test_rejects_untracked_required_file(runner, tmp_path, missing_file):
    git(tmp_path, "rm", "--cached", "-q", missing_file)
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(gitignore.read_text() + f"{missing_file}\n")
    git(tmp_path, "add", ".gitignore")
    git(tmp_path, "commit", "-qm", f"Stop tracking {missing_file}")
    assert git(tmp_path, "status", "--porcelain=v1") == ""
    with pytest.raises(ValueError, match="missing required tracked files"):
        runner.experiment_commit()


def test_accepts_clean_git_worktree(runner, tmp_path, tmp_path_factory, monkeypatch):
    worktree = tmp_path_factory.mktemp("runner-worktree") / "wt"
    git(tmp_path, "worktree", "add", "-q", "--detach", str(worktree), "HEAD")
    monkeypatch.setattr(runner, "ROOT", worktree)
    monkeypatch.setattr(
        runner, "finmath", SimpleNamespace(__file__=str(worktree / "src/finmath/__init__.py"))
    )
    assert runner.experiment_commit() == git(tmp_path, "rev-parse", "HEAD")


def test_run_final_cell_checks_revision_before_execution(runner, tmp_path, monkeypatch):
    commit_a = git(tmp_path, "rev-parse", "HEAD")
    executed = []
    monkeypatch.setattr(runner, "execute_cell", lambda *args, **kwargs: executed.append(args))

    cell = {"scenario_id": "synthetic-cell"}
    runner.run_final_cell(
        SimpleNamespace(),
        cell,
        config={},
        checkpoint=b"",
        expected_commit=commit_a,
    )
    assert len(executed) == 1

    (tmp_path / "src/finmath/__init__.py").write_text("# Uncommitted change\n")
    with pytest.raises(ValueError, match="runner has local changes"):
        runner.run_final_cell(
            SimpleNamespace(),
            cell,
            config={},
            checkpoint=b"",
            expected_commit=commit_a,
        )
    assert len(executed) == 1

    git(tmp_path, "commit", "-qam", "Revision B")
    with pytest.raises(ValueError, match="revision changed before cell execution"):
        runner.run_final_cell(
            SimpleNamespace(),
            cell,
            config={},
            checkpoint=b"",
            expected_commit=commit_a,
        )
    assert len(executed) == 1


def test_spawn_worker_rejects_head_change_before_pool_creation(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copytree(
        REPO_ROOT / "src/finmath",
        repo / "src/finmath",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (repo / "scripts").mkdir()
    for name in (
        "run_market_final_test.py",
        "run_market_validation.py",
        "prepare_market_cell.py",
    ):
        shutil.copy2(SCRIPTS / name, repo / "scripts" / name)
    for rel in ("research/protocol-v1.json", "pyproject.toml", "uv.lock", ".python-version"):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n" if rel.endswith(".json") else "pinned\n")
    (repo / ".gitignore").write_text(".venv/\nartifacts/\n__pycache__/\n*.pyc\n")

    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Revision A")
    commit_a = git(repo, "rev-parse", "HEAD")

    work = tmp_path / "work"
    marker = tmp_path / "simulator-ran"
    executable = tmp_path / "fake-sim"
    executable.write_text(f"#!/bin/sh\necho ran > {marker}\n")
    executable.chmod(0o755)

    driver = f"""
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import run_market_final_test as runner
import run_market_validation as validation

repo = Path({str(repo)!r})
work = Path({str(work)!r})
executable = Path({str(executable)!r})
identity = {{
    "split": "final-test",
    "source_commit": "a" * 40,
    "executable_sha256": sha256(executable.read_bytes()).hexdigest(),
    "plan_sha256": "b" * 64,
    "freeze_sha256": "c" * 64,
    "seed_manifest_sha256": "d" * 64,
}}
cell = {{
    "scenario_id": "synthetic-cell",
    "seed": 1,
    "policy": "delta",
    "requested": {{"method": "delta", "one_way_commission": 0.0}},
    "effective_config_sha256": "e" * 64,
}}
runner.verify_inputs = lambda _: ([cell], identity.copy(), {{}}, b"")

def switch_head_then_spawn(*args, **kwargs):
    (repo / "src/finmath/__init__.py").write_text("# Revision B\\n")
    subprocess.check_call(
        [
            "git",
            "-c",
            "user.name=Tests",
            "-c",
            "user.email=tests@example.com",
            "commit",
            "-qam",
            "Revision B",
        ],
        cwd=repo,
    )
    kwargs["mp_context"] = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(*args, **kwargs)

validation.ProcessPoolExecutor = switch_head_then_spawn
args = SimpleNamespace(work=work, executable=executable, workers=1, limit=None)
exit_code = runner.run(args)
assert exit_code == 1, f"expected failure exit code 1, got {{exit_code}}"
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo / 'src'}{os.pathsep}{repo / 'scripts'}"
    subprocess.run([sys.executable, "-c", driver], check=True, env=env)

    commit_b = git(repo, "rev-parse", "HEAD")
    assert commit_b != commit_a
    assert json.loads((work / "identity.json").read_bytes())["experiment_commit"] == commit_a
    assert not (work / "cells/synthetic-cell").exists()
    assert not (work / "matrix").exists()
    assert not marker.exists()

    attempts = [
        json.loads(line) for line in (work / "attempts.jsonl").read_text().splitlines() if line
    ]
    assert len(attempts) == 1
    assert attempts[0]["completed"] == 0
    error = attempts[0]["failed"]["synthetic-cell"]
    assert "revision changed before cell execution" in error
    assert commit_a in error
    assert commit_b in error
