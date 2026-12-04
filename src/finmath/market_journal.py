"""Read the simulator's v1 day records from daily files or 128-step JSON Lines chunks.

AI assistance: OpenAI Codex. Daily-file parity and torn suffixes are checked in the journal tests.
"""

import json
from collections.abc import Iterator
from pathlib import Path

CHUNK_DAYS = 128


def _check_names(actual: set[str], expected: set[str]) -> None:
    if missing := expected - actual:
        raise ValueError(f"journal missing {len(missing)} steps or chunks, first is {min(missing)}")
    if extra := actual - expected:
        raise ValueError(f"journal has unexpected step or chunk {min(extra)}")


def _day(data: bytes, step: int) -> dict:
    entry = json.loads(data)
    if entry["schema_version"] != 1 or type(entry["step"]) is not int or entry["step"] != step:
        raise ValueError(f"journal {step}: unexpected version or step number")
    return entry


def journal_days(directory: Path, last_step: int, *, complete: bool) -> Iterator[dict]:
    """Read through last_step. A complete run also rejects extra records or chunk files."""
    chunk_names = {path.name for path in directory.glob("*.jsonl")}
    if not chunk_names:
        if complete:
            _check_names(
                {path.name for path in directory.glob("*.json")},
                {f"{step:010d}.json" for step in range(last_step + 1)},
            )
        for step in range(last_step + 1):
            yield _day((directory / f"{step:010d}.json").read_bytes(), step)
        return
    if next(directory.glob("*.json"), None) is not None:
        raise ValueError("journal mixes daily records and chunks")
    starts = range(0, last_step + 1, CHUNK_DAYS)
    if complete:
        _check_names(chunk_names, {f"{first:010d}.jsonl" for first in starts})
    for first in starts:
        with (directory / f"{first:010d}.jsonl").open("rb") as stream:
            last = min(first + CHUNK_DAYS - 1, last_step)
            for step in range(first, last + 1):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    raise ValueError(f"journal {step}: missing or incomplete chunk record")
                yield _day(line, step)
            if (complete or last < last_step) and stream.read(1):
                raise ValueError(f"journal chunk {first} extends beyond step {last}")
