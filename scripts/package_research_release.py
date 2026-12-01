"""Assemble the public research release from reviewed submission files."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ASSETS = ("report.pdf", "slides.pdf", "results.csv", "scenario.json")


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path.name} must contain a nonempty JSON object")
    return value


def read_provenance(path: Path) -> dict:
    provenance = read_object(path)
    commit = provenance.get("experiment_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("experiment_commit must be a full Git commit SHA")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    pins = {}
    for name in ("dataset", "model"):
        pin = provenance.get(name)
        if not isinstance(pin, dict) or not all(
            isinstance(pin.get(key), str) and pin[key].strip() for key in ("id", "version")
        ):
            raise ValueError(f"{name} needs an artifact id and version")
        if not isinstance(pin.get("sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", pin["sha256"]
        ):
            raise ValueError(f"{name} needs a SHA256 digest")
        pins[name] = {key: pin[key] for key in ("id", "version", "sha256")}
    return {"experiment_commit": commit, **pins}


def validate_table(path: Path) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if (
            not header
            or any(not name.strip() for name in header)
            or len(set(header)) != len(header)
        ):
            raise ValueError("results.csv needs a header with unique column names")
        count = 0
        for row in rows:
            if len(row) != len(header) or not any(field.strip() for field in row):
                raise ValueError(f"invalid results.csv record ending at line {rows.line_num}")
            count += 1
        if count == 0:
            raise ValueError("results.csv has no data rows")


def package(source: Path, output: Path) -> None:
    if output.exists():
        raise ValueError(f"choose a new output directory: {output}")
    for name in (*ASSETS, "provenance.json"):
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular submission file: {name}")
    provenance = read_provenance(source / "provenance.json")
    read_object(source / "scenario.json")
    validate_table(source / "results.csv")
    for name in ("report.pdf", "slides.pdf"):
        with (source / name).open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"{name} has no PDF header")

    release_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        hashes = {}
        for name in ASSETS:
            copy = staged / name
            shutil.copyfile(source / name, copy)
            with copy.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "schema_version": 1,
            "release_commit": release_commit,
            **provenance,
            "files_sha256": hashes,
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("research/submission"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.source, args.output)
