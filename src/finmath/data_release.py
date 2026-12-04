"""Verify a downloaded train/validation release against its external pin."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class ReplayPaths:
    episode_seed: NDArray[np.uint64]
    spot: NDArray[np.float64]
    vol_observed: NDArray[np.float64]
    strike: NDArray[np.float64]

    @property
    def horizon(self) -> int:
        return self.spot.shape[1] - 1


BASE_FILES = frozenset(
    {
        "calibration.json",
        "simulation-config.json",
        "train-seeds.json",
        "validation-seeds.json",
        "DATA_CARD.md",
    }
)
PAYLOADS = {
    "interactive_seeded": BASE_FILES,
    "exogenous_pretrain": BASE_FILES | {"train-paths.npz", "validation-paths.npz"},
}
MAX_SEED = 2**64 - 1
GENERATOR_COMMIT_PATTERN = r"[0-9a-f]{40}"


def read_seeds(path: Path) -> list[int]:
    """Read canonical decimal strings as exact integers in the Rust u64 range."""
    return parse_seeds(json.loads(path.read_text(encoding="utf-8")), source=path.name)


def parse_seeds(values: object, *, source: str) -> list[int]:
    """Validate a JSON seed array before converting its canonical decimal strings."""
    if not isinstance(values, list) or not values:
        raise ValueError(f"{source}: expected a nonempty array of seeds")

    seeds = []
    for value in values:
        if not isinstance(value, str) or re.fullmatch(r"0|[1-9][0-9]{0,19}", value) is None:
            raise ValueError(f"{source}: expected unsigned decimal seed strings")
        seed = int(value)
        if seed > MAX_SEED:
            raise ValueError(f"{source}: seed exceeds the u64 range")
        seeds.append(seed)
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"{source}: duplicate seeds")
    return seeds


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def parse_finite_json(data: str | bytes, *, source: str) -> object:
    """Read JSON without non-finite Python floats, including exponent overflow."""

    def finite_number(text: str) -> float:
        value = float(text)
        if not isfinite(value):
            raise ValueError(f"non-finite JSON number {text!r}")
        return value

    try:
        return json.loads(data, parse_float=finite_number, parse_constant=finite_number)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def parse_utc_timestamp(value: object) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError as error:
        raise ValueError("created_at_utc: expected an ISO-8601 UTC timestamp") from error
    if timestamp is None or timestamp.utcoffset() != timedelta(0):
        raise ValueError("created_at_utc: expected an ISO-8601 UTC timestamp")
    return timestamp


def _reference_sha256(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a valid FRED snapshot SHA256")
    return value


def verify_replay_calibration(evidence: dict, config_sha256: str, *, fixture: bool) -> None:
    """Bind the saved scorer reports to the unchanged base file supplied to Rust."""
    fixture_marker = evidence.get("status") == "uncalibrated_fixture"
    if fixture:
        if not fixture_marker or "selection" in evidence or "holdout" in evidence:
            raise ValueError("--fixture requires an uncalibrated_fixture without scorer reports")
        return
    if fixture_marker:
        raise ValueError("uncalibrated_fixture requires explicit --fixture mode")

    selection = evidence.get("selection")
    holdout = evidence.get("holdout")
    if not isinstance(selection, dict) or not isinstance(holdout, dict):
        raise ValueError("calibration.json requires the selection and holdout reports")
    if selection.get("selected_config_sha256") != config_sha256:
        raise ValueError("selection.selected_config_sha256 differs from simulation-config.json")
    if holdout.get("config_sha256") != config_sha256:
        raise ValueError("holdout.config_sha256 differs from simulation-config.json")

    candidate = selection.get("selected")
    if not isinstance(candidate, str) or not candidate or holdout.get("candidate") != candidate:
        raise ValueError("holdout candidate differs from the selected calibration candidate")
    scores = selection.get("scores")
    if (
        not isinstance(scores, list)
        or not scores
        or not isinstance(scores[0], dict)
        or scores[0].get("candidate") != candidate
        or scores[0].get("config_sha256") != config_sha256
    ):
        raise ValueError(
            "the selected score must identify the same candidate and base configuration"
        )
    if _reference_sha256(selection.get("reference_sha256")) != holdout.get("reference_sha256"):
        raise ValueError("selection and holdout reference_sha256 differ")


def verify_release(directory: Path, pin_path: Path, *, allow_fixture: bool = True) -> None:
    """Verify a pinned release, optionally requiring research calibration."""
    _verify_release(directory, pin_path, allow_fixture=allow_fixture)


def _verify_release(
    directory: Path, pin_path: Path, *, load_replay: bool = False, allow_fixture: bool = True
) -> dict[str, ReplayPaths]:
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    entries = {path.name: path for path in directory.iterdir()}
    if any(path.is_symlink() or not path.is_file() for path in entries.values()):
        raise ValueError("release must contain only regular files at its root")

    manifest_path = entries["manifest.json"]
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != pin["manifest_sha256"]:
        raise ValueError("manifest SHA256 differs from the external pin")

    manifest = json.loads(manifest_bytes)
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or manifest["purpose"] != "train_validation"
        or manifest["final_test_included"] is not False
        or manifest["raw_market_data_included"] is not False
    ):
        raise ValueError("expected a schema v1 train/validation release")
    for field, pattern in (
        ("release_id", r"[A-Za-z0-9][A-Za-z0-9._-]*"),
        ("generator_commit", GENERATOR_COMMIT_PATTERN),
        ("uv_lock_sha256", r"[0-9a-f]{64}"),
    ):
        value = manifest.get(field)
        if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
            raise ValueError(f"invalid manifest {field}")
    parse_utc_timestamp(manifest.get("created_at_utc"))
    for field in ("release_id", "generator_commit"):
        if manifest[field] != pin[field]:
            raise ValueError(f"{field} differs from the external pin")

    if not allow_fixture and manifest.get("fixture_only", False) is not False:
        raise ValueError("fixture_only release cannot be used for research")

    mode = manifest.get("generation_mode")
    if not isinstance(mode, str) or mode not in PAYLOADS:
        raise ValueError(f"unknown generation_mode: {mode!r}")
    if load_replay and mode != "exogenous_pretrain":
        raise ValueError("training requires an exogenous_pretrain release with replay paths")
    expected = PAYLOADS[mode]
    listed = {entry["path"]: entry for entry in manifest["files"]}
    if listed.keys() != expected or len(listed) != len(manifest["files"]):
        raise ValueError("manifest files must match the generation mode without duplicates")
    if entries.keys() != expected | {"manifest.json"}:
        raise ValueError("downloaded files differ from the manifest")
    for filename, entry in listed.items():
        path = entries[filename]
        if (
            type(entry["size_bytes"]) is not int
            or path.stat().st_size != entry["size_bytes"]
            or sha256_file(path) != entry["sha256"]
        ):
            raise ValueError(f"{filename}: size or SHA256 differs from the manifest")

    if (
        manifest["calibration_file"] != "calibration.json"
        or manifest["simulation_config_file"] != "simulation-config.json"
        or manifest["splits"].keys() != {"train", "validation"}
    ):
        raise ValueError("manifest references must match the schema v1 file names and splits")

    for name in ("calibration.json", "simulation-config.json", "DATA_CARD.md"):
        text = entries[name].read_text(encoding="utf-8")
        if not text.strip() or "REPLACE_WITH" in text:
            raise ValueError(f"{name}: empty content or template placeholder")
        if name.endswith(".json"):
            data = parse_finite_json(text, source=name)
            if not isinstance(data, dict) or not data:
                raise ValueError(f"{name}: expected a populated JSON object")
            if name == "calibration.json" and not allow_fixture:
                if data.get("status") == "uncalibrated_fixture":
                    raise ValueError("uncalibrated_fixture calibration cannot be used for research")
                if mode == "exogenous_pretrain":
                    verify_replay_calibration(
                        data, listed["simulation-config.json"]["sha256"], fixture=False
                    )

    seeds = {}
    horizons = set()
    paths = {}
    for name, split in manifest["splits"].items():
        filename = f"{name}-seeds.json"
        if split["seeds_file"] != filename:
            raise ValueError(f"{name}: expected seed file {filename}")
        ordered_seeds = read_seeds(entries[filename])
        seeds[name] = set(ordered_seeds)
        if type(split["episode_count"]) is not int or len(ordered_seeds) != split["episode_count"]:
            raise ValueError(f"{name}: seed count differs from the manifest")
        if mode == "exogenous_pretrain":
            split_paths = _read_replay_paths(entries[f"{name}-paths.npz"], ordered_seeds)
            horizons.add(split_paths.horizon)
            if load_replay:
                paths[name] = split_paths
            del split_paths
    if len(horizons) > 1:
        raise ValueError("train and validation episode horizons differ")
    if seeds["train"] & seeds["validation"]:
        raise ValueError("train and validation seeds overlap")
    return paths


def _read_replay_paths(path: Path, seeds: list[int]) -> ReplayPaths:
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("exogenous release verification requires the uv release group") from error

    try:
        with np.load(path, allow_pickle=False) as arrays:
            fields = {"episode_seed", "spot", "vol_observed", "strike"}
            if set(arrays.files) != fields or len(arrays.files) != len(fields):
                raise ValueError("expected exactly episode_seed, spot, vol_observed and strike")
            actual_seeds = arrays["episode_seed"]
            if actual_seeds.dtype.kind != "u" or actual_seeds.dtype.itemsize != 8:
                raise ValueError("episode_seed must have dtype uint64")
            if not np.array_equal(actual_seeds, np.asarray(seeds, dtype=np.uint64)):
                raise ValueError("episode_seed differs from the ordered JSON split")
            spot, vol, strike = (arrays[name] for name in ("spot", "vol_observed", "strike"))
            if (
                spot.ndim != 2
                or spot.shape[0] != len(seeds)
                or spot.shape[1] < 2
                or vol.shape != spot.shape
                or strike.shape != (len(seeds),)
            ):
                raise ValueError("invalid spot, volatility or strike shapes")
            for values in (spot, vol, strike):
                if (
                    values.dtype.kind != "f"
                    or values.dtype.itemsize != 8
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("spot, volatility and strike must be finite float64 arrays")
            if (spot <= 0).any() or (strike <= 0).any() or (vol < 0).any():
                raise ValueError("prices and strikes must be positive and volatility nonnegative")
            return ReplayPaths(actual_seeds, spot, vol, strike)
    except (BadZipFile, EOFError, TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pin", type=Path)
    args = parser.parse_args()
    try:
        verify_release(args.directory, args.pin)
    except (KeyError, AttributeError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Release verification failed: {error}\n")
    print(f"Verified release in {args.directory}")


if __name__ == "__main__":
    main()
