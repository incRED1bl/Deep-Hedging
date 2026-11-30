"""Check the allowlisted publication bundle and its provenance."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGER = Path(__file__).resolve().parents[1] / "scripts" / "package_research_release.py"


@pytest.fixture
def submission(tmp_path):
    # Use a temporary repository so the tests work in shallow PR checkouts and archives.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "Fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    source = tmp_path / "research" / "submission"
    source.mkdir(parents=True)
    for name in ("report.pdf", "slides.pdf"):
        (source / name).write_bytes(b"%PDF-1.7\n")
    (source / "results.csv").write_text("policy,volatility\nbs,0.25\n", encoding="utf-8")
    (source / "scenario.json").write_text('{"seed": 1701}', encoding="utf-8")
    pin = {"id": "synthetic", "version": "1", "sha256": "a" * 64}
    provenance = {
        "experiment_commit": commit,
        "model": pin,
        "dataset": pin,
        "local_path": "private",
    }
    (source / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    return source


def run_packager(source):
    return subprocess.run(
        [sys.executable, str(PACKAGER), "--output", "bundle"],
        cwd=source.parents[1],
        capture_output=True,
        text=True,
    )


def test_packages_exact_bytes_and_only_public_fields(submission):
    (submission / "private-notes.txt").write_text("internal", encoding="utf-8")
    assert run_packager(submission).returncode == 0
    output = submission.parents[1] / "bundle"
    manifest = json.loads((output / "manifest.json").read_text())
    assets = {"report.pdf", "slides.pdf", "results.csv", "scenario.json"}
    assert {p.name for p in output.iterdir()} == assets | {"manifest.json"}
    assert manifest["release_commit"] == manifest["experiment_commit"]
    assert "local_path" not in manifest
    for name in assets:
        data = (submission / name).read_bytes()
        assert (output / name).read_bytes() == data
        assert manifest["files_sha256"][name] == hashlib.sha256(data).hexdigest()
    assert run_packager(submission).returncode != 0


@pytest.mark.parametrize(
    ("name", "contents"),
    [
        ("slides.pdf", b"invalid"),
        ("report.pdf", None),
        ("scenario.json", b"[]"),
        ("provenance.json", b'{"experiment_commit": "unknown"}'),
        ("results.csv", b"policy,volatility\n"),
        ("results.csv", b"policy,volatility\nbs\n"),
    ],
)
def test_invalid_submission_leaves_no_bundle(submission, name, contents):
    path = submission / name
    if contents is None:
        path.unlink()
    else:
        path.write_bytes(contents)
    assert run_packager(submission).returncode != 0
    assert not (submission.parents[1] / "bundle").exists()
