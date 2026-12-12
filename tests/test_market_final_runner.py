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
