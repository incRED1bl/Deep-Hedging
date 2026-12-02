"""Store the runner's source rows as independently pinned files, indexed by scenario ID.

AI assistance: OpenAI Codex. The source and freeze tests exercise pins, staging, and retries.
"""

import hashlib
import json
import re
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.data_release import parse_finite_json, sha256_file

SOURCE_NAME = "market-source.json"
CELL_DIRECTORY = "market-source-cells"


def _filename(identifier: object) -> str:
    if not isinstance(identifier, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]*", identifier
    ):
        raise ValueError(f"invalid source cell identifier: {identifier!r}")
    return f"{identifier}.json"


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return path


def _cell_files(index: dict, directory: Path) -> Iterator[tuple[str, str, Path]]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"expected a regular source cell directory: {directory}")
    entries = index["runs"]
    if not isinstance(entries, list):
        raise ValueError("expected an index of original market cells")
    remaining = {entry.name for entry in directory.iterdir()}
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != {"scenario_id", "sha256"}:
            raise ValueError("invalid original market cell index entry")
        identifier, digest = entry["scenario_id"], entry["sha256"]
        name = _filename(identifier)
        if (
            name not in remaining
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"missing, duplicate or invalid source cell: {identifier}")
        remaining.remove(name)
        yield identifier, digest, _regular_file(directory / name)
    if remaining:
        raise ValueError(f"unexpected original market cell file: {min(remaining)}")


def source_rows(source: dict, directory: Path | None) -> Iterator[dict]:
    """Read each row from the exact bytes bound to the producer's pinned source."""
    if source["schema_version"] == 1:
        if directory is not None and (directory.exists() or directory.is_symlink()):
            raise ValueError("legacy market source contains an undeclared source cell directory")
        yield from source["runs"]
        return
    if source["schema_version"] != 2 or directory is None:
        raise ValueError("expected an indexed market source with a source cell directory")
    for identifier, digest, path in _cell_files(source, directory):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{path.name}: SHA256 differs from its pin")
        row = parse_finite_json(data, source=path.name)
        if not isinstance(row, dict) or row.get("scenario_id") != identifier:
            raise ValueError(f"{path.name}: source row differs from its indexed scenario")
        yield row


def stage_market_source(index: Path, pin: str, staged: Path) -> None:
    """Copy the pinned index and its referenced cell files to an unpublished freeze."""
    copy = staged / SOURCE_NAME
    shutil.copyfile(_regular_file(index), copy)
    if sha256_file(copy) != pin:
        raise ValueError(f"{index.name}: SHA256 differs from its pin")
    directory = index.parent / CELL_DIRECTORY
    if not directory.exists() and not directory.is_symlink():
        return  # The freeze reader also checks a v2 index that is missing its directory.
    source = parse_finite_json(copy.read_bytes(), source=SOURCE_NAME)
    if source["schema_version"] != 2:
        return
    target = staged / CELL_DIRECTORY
    target.mkdir()
    for _, _, path in _cell_files(source, directory):
        shutil.copyfile(path, target / path.name)
    # load_frozen verifies the copied bytes before the staged freeze can be published.


def write_market_source(output: Path, header: dict, rows: Iterable[dict]) -> str:
    """Publish a new producer directory from a single pass over exported source rows."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "source"
        cells = draft / CELL_DIRECTORY
        cells.mkdir(parents=True)
        entries = []
        for row in rows:
            identifier = row["scenario_id"]
            path = cells / _filename(identifier)
            data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            with path.open("xb") as stream:
                stream.write(data)
            entries.append({"scenario_id": identifier, "sha256": hashlib.sha256(data).hexdigest()})
        index = header | {"schema_version": 2, "runs": entries}
        path = draft / SOURCE_NAME
        path.write_text(
            json.dumps(index, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pin = sha256_file(path)
        draft.rename(output)
    return pin
