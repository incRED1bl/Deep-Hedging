"""Paired classical replay and checkpoint selection on a pinned training release.

AI assistance: OpenAI Codex. Covered by continuous accounting and static artifact tests.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Set
from dataclasses import asdict, replace
from itertools import product
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from finmath.data_release import parse_seeds, sha256_file
from finmath.strategies.classical import CallObservation, ClassicalPolicy, Observation
from finmath.training.preflight import (
    REPLAY_HORIZON,
    TRAIN_SEEDS,
    preflight_training_release,
)
from finmath.training.replay import ReplayConfig, ReplayEpisode, replay_target_episode
from finmath.training.replay import ReplayResult as EpisodeResult
from finmath.training_artifacts import _check_destination, _json_bytes, _object, _sha256
from finmath.validation_selection import (
    BAND_WIDTHS,
    FEES_BPS,
    TIE_TOLERANCE,
    Episode,
    ReplayResult,
    _evaluate,
    select_replay,
)

if TYPE_CHECKING:
    from finmath.validation_jobs import CandidateRegistry

FILL_MODEL = "continuous_lot_full_fill_next_close"
BASELINES = ("bs", "leland")
POLICIES = tuple((method, None) for method in BASELINES) + tuple(("band", w) for w in BAND_WIDTHS)
type ClassicalCandidate = tuple[str, float | None, int]
CANDIDATES = tuple((method, width, fee) for (method, width), fee in product(POLICIES, FEES_BPS))
RELEASE_FILES = {
    "calibration_sha256": "calibration.json",
    "simulation_config_sha256": "simulation-config.json",
    "validation_paths_sha256": "validation-paths.npz",
}
SEED_FILES = {"train": "train-seeds.json", "validation": "validation-seeds.json"}
REPLAY_SOURCES = (
    "data_release.py",
    "finance/__init__.py",
    "finance/_extended_black_scholes.py",
    "finance/accounting.py",
    "finance/black_scholes.py",
    "strategies/classical/__init__.py",
    "training/preflight.py",
    "training/replay.py",
    "training_input.py",
    "validation_replay.py",
    "validation_selection.py",
)


def replay_classical_episode(
    episode: ReplayEpisode, config: ReplayConfig, policy: ClassicalPolicy
) -> EpisodeResult:
    """Observe the issue-to-expiry path and execute on the following close."""
    if (policy.days_per_year, policy.annual_funding_rate) != (
        config.days_per_year,
        config.annual_funding_rate,
    ):
        raise ValueError("classical policy and replay must share day count and funding")

    def target(day: int, shares_held: float) -> float:
        return policy.target(
            Observation(
                shares_held=shares_held,
                annualized_volatility=episode.vol_observed[day],
                commission=config.commission,
                call=CallObservation(
                    moneyness=episode.spot[day] / episode.strike,
                    remaining_days=len(episode.spot) - 1 - day,
                    size_shares=config.size_shares,
                ),
            )
        )

    return replay_target_episode(episode, config, target)


def _classical_rows(episodes: Mapping[Episode, ReplayEpisode], config: ReplayConfig) -> list[dict]:
    rows = []
    for method, width, fee in CANDIDATES:
        terms = replace(config, commission=fee / 10_000)
        policy = ClassicalPolicy(
            method,
            days_per_year=terms.days_per_year,
            annual_funding_rate=terms.annual_funding_rate,
            band_width=0.0 if width is None else width,
        )
        results = []
        for (seed, episode_id), episode in episodes.items():
            try:
                pnl = replay_classical_episode(episode, terms, policy).normalized_pnl
                value = {"normalized_pnl": pnl}
            except (ArithmeticError, ValueError) as error:
                value = {"failure": f"{type(error).__name__}: {error}"}
            results.append({"seed": seed, "episode_id": episode_id, **value})
        rows.append({"policy": method, "band_width": width, "fee_bps": fee, "episodes": results})
    return rows


def _manifest_hashes(manifest: str, dataset_pin: dict) -> dict[str, str]:
    data = manifest.encode("utf-8")
    if _sha256(data) != dataset_pin["manifest_sha256"]:
        raise ValueError("classical replay release manifest differs from the dataset pin")
    payload = _object(data, "manifest.json")
    try:
        hashes = {entry["path"]: entry["sha256"] for entry in payload["files"]}
        return {field: hashes[filename] for field, filename in (RELEASE_FILES | SEED_FILES).items()}
    except (KeyError, TypeError) as error:
        raise ValueError("classical replay release manifest is missing pinned files") from error


def _replay_code() -> dict[str, str]:
    source = Path(__file__).parent
    return {name: sha256_file(source / name) for name in REPLAY_SOURCES}


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _publish(output: Path, report: dict) -> dict:
    sidecar = _sidecar(output)
    if any(path.exists() or path.is_symlink() for path in (output, sidecar)):
        raise ValueError(f"destination or its SHA256 sidecar already exists: {output}")
    payload = _json_bytes(report)
    digest = _sha256(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        report_file = Path(temp) / "report.json"
        digest_file = Path(temp) / "report.sha256"
        report_file.write_bytes(payload)
        digest_file.write_text(digest + "\n", encoding="ascii")
        os.link(report_file, output)
        try:
            os.link(digest_file, sidecar)
        except OSError:
            if output.exists() and output.samefile(report_file):
                output.unlink()
            raise
    return {"output": str(output), "sha256": digest, "sha256_file": str(sidecar)}


def run_classical_replay(release: Path, pin: Path, output: Path) -> dict:
    """Write all 40 BS, Leland and band evaluations for the #61 validation release."""
    _check_destination(release, output)
    verified = preflight_training_release(release, pin)
    validation = verified.data.validation
    episodes = {
        (int(seed), "0"): ReplayEpisode(
            tuple(map(float, spot)), tuple(map(float, vol)), float(strike), premium
        )
        for seed, spot, vol, strike, premium in zip(
            validation.episode_seed,
            validation.spot,
            validation.vol_observed,
            validation.strike,
            verified.validation_premiums,
            strict=True,
        )
    }
    manifest = (release / "manifest.json").read_bytes().decode("utf-8")
    release_hashes = _manifest_hashes(manifest, verified.pin)
    for field, filename in RELEASE_FILES.items():
        if sha256_file(release / filename) != release_hashes[field]:
            raise ValueError(f"{filename} changed during release verification")
    release_seeds = {
        split: (release / filename).read_bytes().decode("utf-8")
        for split, filename in SEED_FILES.items()
    }
    for split, paths in (("train", verified.data.train), ("validation", validation)):
        if _pinned_seeds(release_seeds, split, release_hashes) != list(
            map(int, paths.episode_seed)
        ):
            raise ValueError(f"{split} seed order changed during release verification")
    provenance = {
        "dataset_pin": verified.pin,
        **{field: release_hashes[field] for field in RELEASE_FILES},
        "replay_code_sha256": _replay_code(),
        "fill_model": FILL_MODEL,
        "horizon": validation.horizon,
        "replay_terms": asdict(verified.terms),
        "replay_instrument": verified.data.instrument,
        "validation_seeds": list(map(int, validation.episode_seed)),
    }
    report = {
        "schema_version": 1,
        "split": "validation",
        "provenance": provenance,
        "release_manifest": manifest,
        "release_seeds": release_seeds,
        "candidates": _classical_rows(episodes, verified.terms),
    }
    return _publish(output, report)


def _read_replay(path: Path, pin: str | None) -> tuple[dict, str]:
    if pin is None:
        sidecar = _sidecar(path)
        if sidecar.is_symlink() or not sidecar.is_file():
            raise ValueError(f"expected a regular classical replay SHA256 sidecar: {sidecar}")
        pin = sidecar.read_text(encoding="ascii").strip()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular classical replay file: {path}")
    data = path.read_bytes()
    digest = _sha256(data)
    if digest != pin:
        raise ValueError("classical replay SHA256 differs from its pin")
    report = _object(data, path.name)
    if (
        type(report.get("schema_version")) is not int
        or report["schema_version"] != 1
        or report.get("split") != "validation"
        or not isinstance(report.get("provenance"), dict)
        or not isinstance(report.get("release_manifest"), str)
        or not isinstance(report.get("release_seeds"), dict)
        or not isinstance(report.get("candidates"), list)
    ):
        raise ValueError("expected a schema v1 classical validation replay")
    return report, digest


def _pinned_seeds(release_seeds: dict, split: str, hashes: dict) -> list[int]:
    text = release_seeds.get(split)
    if not isinstance(text, str) or _sha256(text.encode("utf-8")) != hashes[split]:
        raise ValueError(f"classical replay {split} seed file differs from the release manifest")
    return parse_seeds(json.loads(text), source=SEED_FILES[split])


def _check_pairing(classical: dict, registry: CandidateRegistry) -> None:
    provenance = classical["provenance"]
    if provenance.get("dataset_pin") != registry.dataset_pin:
        raise ValueError("classical replay dataset pin differs from the candidate registry")
    pinned_hashes = _manifest_hashes(classical["release_manifest"], registry.dataset_pin)
    release_seeds = classical["release_seeds"]
    train_seeds = _pinned_seeds(release_seeds, "train", pinned_hashes)
    seeds = _pinned_seeds(release_seeds, "validation", pinned_hashes)
    if (
        seeds != provenance.get("validation_seeds")
        or {(seed, "0") for seed in seeds} != registry.episodes
        or (registry.validation_seeds is not None and tuple(seeds) != registry.validation_seeds)
    ):
        raise ValueError("classical replay validation episodes differ from the candidate registry")
    if set(train_seeds) != TRAIN_SEEDS:
        raise ValueError("classical replay release does not cover the protocol train seeds")
    training = next((job.verified for job in registry.jobs if job.verified is not None), None)
    if training is not None:
        run = next(iter(training.checkpoints.values())).run
        if list(map(str, train_seeds)) != run["train_seeds"]:
            raise ValueError(
                "classical replay train seed order differs from the candidate registry"
            )
    if (
        provenance.get("fill_model") != FILL_MODEL
        or type(provenance.get("horizon")) is not int
        or provenance["horizon"] != REPLAY_HORIZON
    ):
        raise ValueError("classical replay differs from the required price-taking fill model")
    for field in ("replay_terms", "replay_instrument", "fill_model", "horizon"):
        expected = getattr(registry, field)
        if expected is not None and provenance.get(field) != expected:
            raise ValueError(f"classical replay {field} differs from the candidate registry")
    for field in RELEASE_FILES:
        if provenance.get(field) != pinned_hashes[field]:
            raise ValueError(f"classical replay {field} differs from the release manifest")
    if provenance.get("replay_code_sha256") != _replay_code():
        raise ValueError(
            "classical replay source files differ from the local replay implementation"
        )


def _decode_candidate(row: dict) -> tuple[ClassicalCandidate, ReplayResult, list[dict]]:
    method, width, fee = (row.get(field) for field in ("policy", "band_width", "fee_bps"))
    if (
        row.keys() != {"policy", "band_width", "fee_bps", "episodes"}
        or not isinstance(method, str)
        or (width is not None and type(width) not in (int, float))
        or type(fee) is not int
        or (method, width, fee) not in CANDIDATES
        or not isinstance(row.get("episodes"), list)
    ):
        raise ValueError("invalid classical replay candidate")
    episode_keys = set()
    pnl = {}
    failures = []
    for record in row["episodes"]:
        if (
            not isinstance(record, dict)
            or type(record.get("seed")) is not int
            or not isinstance(record.get("episode_id"), str)
        ):
            raise ValueError("invalid classical replay episode key")
        key = record["seed"], record["episode_id"]
        if key in episode_keys:
            raise ValueError(f"duplicate classical replay episode {key}")
        episode_keys.add(key)
        outcome = record.keys() - {"seed", "episode_id"}
        if outcome == {"normalized_pnl"}:
            value = record["normalized_pnl"]
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("classical replay P&L must be finite")
            pnl[key] = value
        elif (
            outcome == {"failure"}
            and isinstance(record["failure"], str)
            and record["failure"].strip()
        ):
            failures.append(record)
        else:
            raise ValueError("classical replay episode must record P&L or a failure reason")

    reason = f"replay failed for {len(failures)} episode(s)" if failures else None
    return (method, width, fee), ReplayResult({fee: pnl}, failure=reason), failures


def _coverage(result: ReplayResult | None, fees: tuple[int, ...], episodes: Set[Episode]) -> dict:
    return {
        str(fee): {
            "expected": len(episodes),
            "finite_pnl": sum(
                episode in episodes and isfinite(value)
                for episode, value in (result.pnl_by_fee_bps.get(fee, {}) if result else {}).items()
            ),
        }
        for fee in fees
    }


def _selection_report(registry: CandidateRegistry, classical: dict, digest: str) -> dict:
    provenance = classical["provenance"]
    _check_pairing(classical, registry)
    episodes = registry.episodes
    results = {}
    failures = {}
    missing_episodes = {}
    for row in classical["candidates"]:
        if not isinstance(row, dict):
            raise ValueError("invalid classical replay candidate")
        key, result, failed = _decode_candidate(row)
        if key in results:
            raise ValueError(f"duplicate classical replay candidate {key}")
        failed_keys = {(item["seed"], item["episode_id"]) for item in failed}
        reported_episodes = result.pnl_by_fee_bps[key[2]].keys() | failed_keys
        if reported_episodes - episodes:
            raise ValueError(f"classical replay refers to an unexpected episode: {key}")
        if missing := episodes - reported_episodes:
            missing_episodes[key] = sorted(missing)
        results[key] = result
        failures[key] = failed

    report = select_replay(
        split="validation",
        episodes=episodes,
        checkpoints=registry.checkpoints,
        bands={
            (fee, width): result
            for (method, width, fee), result in results.items()
            if method == "band" and (method, width, fee) not in missing_episodes
        },
    )
    for row in report["model_candidates"]:
        key = row["width"], row["learning_rate"], row["epoch"]
        row["episode_coverage_by_fee_bps"] = _coverage(
            registry.checkpoints.get(key), FEES_BPS, episodes
        )

    def audit(row: dict, key: ClassicalCandidate) -> None:
        row["episode_coverage_by_fee_bps"] = _coverage(results.get(key), (key[2],), episodes)
        if failures.get(key):
            row["failed_episodes"] = failures[key]
        if key in missing_episodes:
            row["unreported_episodes"] = missing_episodes[key]

    for fee in FEES_BPS:
        for row in report["band_candidates_by_fee_bps"][str(fee)]:
            audit(row, ("band", row["width"], fee))

    baselines = {}
    comparison_blockers = []
    for method in BASELINES:
        by_fee = {}
        for fee in FEES_BPS:
            key = method, None, fee
            result = None if key in missing_episodes else results.get(key)
            row = _evaluate(result, (fee,), episodes)
            audit(row, key)
            by_fee[str(fee)] = row
        incomplete = [fee for fee, row in by_fee.items() if row["status"] != "eligible"]
        if incomplete:
            mean = None
            comparison_blockers.append(
                f"incomplete {method} baseline at {', '.join(incomplete)} bps"
            )
        else:
            mean = fsum(row["risk"] / len(FEES_BPS) for row in by_fee.values())
        baselines[method] = {"risk": mean, "by_fee_bps": by_fee}

    return report | {
        "comparison_status": "incomplete" if comparison_blockers else "complete",
        "status": "blocked" if comparison_blockers else report["status"],
        "blockers": report["blockers"] + comparison_blockers,
        "provenance": provenance
        | {
            "registry_sha256": registry.sha256,
            "classical_replay_sha256": digest,
            "training_source_commit": registry.source_commit,
            "normalization_sha256": registry.normalization_sha256,
        },
        "expected_episode_keys": sorted(episodes),
        "tie_break": {
            "absolute_risk_tolerance": TIE_TOLERANCE,
            "model_order": ["width", "learning_rate", "epoch"],
            "band_order": ["width"],
        },
        "classical_baselines": baselines,
    }


def select_validation(
    registry_path: Path,
    classical_path: Path,
    output: Path,
    *,
    classical_sha256: str | None = None,
) -> dict:
    """Reverify the result registry and write the #61-compatible selection and digest."""
    from finmath.validation_jobs import load_registry

    classical, digest = _read_replay(classical_path, classical_sha256)
    registry = load_registry(registry_path)
    registry.check_output_path(output)
    registry.check_output_path(_sidecar(output))
    report = _selection_report(registry, classical, digest)
    return _publish(output, report) | {
        "status": report["status"],
        "comparison_status": report["comparison_status"],
        "blockers": report["blockers"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    classical = commands.add_parser("classical", help="evaluate classical policies on fixed paths")
    classical.add_argument("--release", required=True, type=Path)
    classical.add_argument("--pin", required=True, type=Path)
    classical.add_argument("--output", required=True, type=Path)
    select = commands.add_parser("select", help="select from the verified registry and replay")
    select.add_argument("--registry", required=True, type=Path)
    select.add_argument("--classical", required=True, type=Path)
    select.add_argument("--classical-sha256", help="override the adjacent replay SHA256 sidecar")
    select.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "classical":
            result = run_classical_replay(args.release, args.pin, args.output)
        else:
            result = select_validation(
                args.registry,
                args.classical,
                args.output,
                classical_sha256=args.classical_sha256,
            )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Validation replay failed: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result.get("status") == "blocked")


if __name__ == "__main__":
    raise SystemExit(main())
