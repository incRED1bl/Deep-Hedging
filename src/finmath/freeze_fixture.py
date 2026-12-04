"""Load and verify the #17 freeze bundle against an external SHA256."""

# AI assistance: OpenAI ChatGPT, 2026-11-28. Freeze profiles, artifact binding and inference checks.

import argparse
import hashlib
import json
import math
import re
from operator import itemgetter
from pathlib import Path

from finmath.market_source import CELL_DIRECTORY
from finmath.mlp_checkpoint import FEATURES, MlpCheckpoint
from finmath.research_protocol import (
    BAND_WIDTHS,
    CHECKPOINT_EPOCHS,
    CHECKPOINTS,
    CRITERION,
    FEES_BPS,
    MAX_EPOCHS,
    TIE_TOLERANCE,
    TRAINING_SEED,
    seed_range,
)
from finmath.training.preflight import (
    preflight_training_release,
    validate_recorded_training_config,
)

FIXTURE_FILES = {"actions.json", "checkpoint.json", "run.json", "selection.json"}
FEE_KEYS = tuple(str(fee) for fee in FEES_BPS)
VALIDATION_SEEDS = tuple(seed_range("validation"))
CHECKPOINT_GRID = set(CHECKPOINTS)
ACTION_TOLERANCE = 1e-10
RISK_TIE_TOLERANCE = TIE_TOLERANCE
RISK_MEAN_TOLERANCE = 1e-12
SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
KAGGLE_SLUG = re.compile(r"[A-Za-z0-9_-]+/[a-z0-9-]+")
FIGURE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\.(?:png|svg)")
RESEARCH_FILES = FIXTURE_FILES | {
    "dataset-pin.json",
    "interactive-validation.json",
    "market-config.json",
    "market-plan.json",
    "market-source.json",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalization_sha256(normalization: dict) -> str:
    """Hash the embedded normalization in the canonical freeze representation."""
    canonical = json.dumps(normalization, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _sha256(canonical.encode("utf-8"))


def _read_pinned(path: Path, expected_sha256: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: expected a regular file")
    data = path.read_bytes()
    if _sha256(data) != expected_sha256:
        raise ValueError(f"{path.name}: SHA256 differs from its pin")
    return data


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _verify_actions(
    actions: dict,
    checkpoint_bytes: bytes,
    model: MlpCheckpoint,
    split: str,
    scenarios: set[str],
) -> None:
    if actions["schema_version"] != 1 or actions["split"] != split:
        raise ValueError(f"expected schema v1 action vectors for split {split}")
    rows = []
    reference_fractions = []
    seen_fees = set()
    seen_scenarios = set()
    for record in actions["records"]:
        fee_bps = record["fee_bps"]
        features = record["features"]
        target_fraction = record["target_fraction"]
        if (
            type(fee_bps) is not int
            or fee_bps not in FEES_BPS
            or not isinstance(features, list)
            or len(features) != len(FEATURES)
            or not all(_finite_number(value) for value in features)
            or features[-1] != fee_bps / 10_000
            or not _finite_number(target_fraction)
            or not 0 <= target_fraction <= 1
        ):
            raise ValueError("invalid action vector, fee, or target fraction")
        rows.append(features)
        reference_fractions.append(target_fraction)
        seen_fees.add(fee_bps)
        if scenarios:
            seen_scenarios.add(record["scenario_id"])
    if seen_fees != set(FEES_BPS):
        raise ValueError("action coverage must include all five fee levels")

    if seen_scenarios != scenarios:
        raise ValueError("action vectors must cover the declared interactive scenarios")

    fractions = model.target_fractions(rows)
    if fractions != MlpCheckpoint.loads(checkpoint_bytes).target_fractions(rows):
        raise ValueError("reloading the checkpoint changed batched inference")
    for actual, reference in zip(fractions, reference_fractions, strict=True):
        if not 0 <= actual <= 1 or not math.isclose(
            actual, reference, rel_tol=0, abs_tol=ACTION_TOLERANCE
        ):
            raise ValueError("inference does not reproduce the pinned reference actions")


def _load(directory: Path, manifest_sha256: str, release: Path | None) -> MlpCheckpoint:
    fixture = release is None
    purpose = "synthetic_fixture" if fixture else "research_freeze"
    split = "fixture" if fixture else "validation"
    manifest = json.loads(_read_pinned(directory / "manifest.json", manifest_sha256))
    if (
        manifest["schema_version"] != 1
        or manifest["purpose"] != purpose
        or manifest["final_test_included"] is not False
        or (manifest["kaggle"] is None) != fixture
    ):
        raise ValueError(f"expected schema v1 {purpose} without final-test inputs")
    if not COMMIT.fullmatch(manifest["source_commit"]):
        raise ValueError("source_commit must be a full Git SHA")
    if manifest["fees_bps"] != list(FEES_BPS):
        raise ValueError("manifest must declare the protocol's five fee levels")
    required = FIXTURE_FILES if fixture else RESEARCH_FILES
    listed = manifest["files"].keys()
    if missing := required - listed:
        raise ValueError(f"missing {purpose} artifacts: {', '.join(sorted(missing))}")
    if any(fixture or not FIGURE_NAME.fullmatch(name) for name in listed - required):
        raise ValueError(f"manifest payload differs from the {purpose} schema")
    inventory = {entry.name for entry in directory.iterdir()}
    if not fixture:
        # The pinned market source declares and authenticates this directory in v2.
        inventory.discard(CELL_DIRECTORY)
    if inventory != listed | {"manifest.json"}:
        raise ValueError("bundle files differ from the manifest")
    files = {
        name: _read_pinned(directory / name, expected)
        for name, expected in manifest["files"].items()
    }

    checkpoint = json.loads(files["checkpoint.json"])
    if normalization_sha256(checkpoint["normalization"]) != manifest["normalization_sha256"]:
        raise ValueError("normalization SHA256 differs from the manifest")

    run = json.loads(files["run.json"])
    selection = json.loads(files["selection.json"])
    selected = selection["model"]
    config = run["config"]
    runtime = run["runtime"]
    checkpoint_sha256 = manifest["files"]["checkpoint.json"]
    checkpoint_epoch = config["epochs"] if fixture else run.get("checkpoint_epoch")
    band_widths = selection["band_width_by_fee_bps"]
    if (
        run["purpose"] != ("synthetic_fixture" if fixture else "train_validation")
        or run["checkpoint_sha256"] != checkpoint_sha256
        or not {"python", "pytorch", "cuda", "device"} <= runtime.keys()
        or not all(isinstance(runtime[key], str) and runtime[key] for key in ("python", "device"))
        or config["commissions"] != [fee / 10_000 for fee in FEES_BPS]
        or selection["schema_version"] != 1
        or selection["split"] != split
        or selection["status"] != "selected"
        or selection["criterion"] != CRITERION
        or not isinstance(selected, dict)
        or selected["checkpoint_sha256"] != checkpoint_sha256
        or selected["training_seed"] != run["seed"]
        or selected["width"] != config["width"]
        or selected["width"] != len(checkpoint["layers"][0]["bias"])
        or selected["learning_rate"] != config["learning_rate"]
        or type(checkpoint_epoch) is not int
        or selected["epoch"] != checkpoint_epoch
        or not 0 < checkpoint_epoch <= config["epochs"]
        or not _finite_number(selected["risk"])
        or band_widths.keys() != {str(fee) for fee in FEES_BPS}
        or any(
            type(width) not in (int, float) or width not in BAND_WIDTHS
            for width in band_widths.values()
        )
    ):
        raise ValueError("run metadata and selection must match the checkpoint and protocol")

    scenarios = set()
    if release is not None:
        verify_validation_selection(selection, run)
        _verify_provenance(directory, release, manifest, files, run, selection)
        scenarios = _interactive_scenarios(files, manifest, checkpoint_sha256)

    model = MlpCheckpoint.loads(files["checkpoint.json"])
    _verify_actions(
        json.loads(files["actions.json"]), files["checkpoint.json"], model, split, scenarios
    )
    if release is not None:
        from finmath.market_handoff import verify_interactive_transfer

        verify_interactive_transfer(
            files, manifest, release, cell_directory=directory / CELL_DIRECTORY
        )
    return model


def _verify_provenance(
    directory: Path, release: Path, manifest: dict, files: dict, run: dict, selection: dict
) -> None:
    kaggle = manifest["kaggle"]
    pin = json.loads(files["dataset-pin.json"])
    if (
        not KAGGLE_SLUG.fullmatch(pin["dataset"])
        or type(pin["dataset_version"]) is not int
        or pin["dataset_version"] <= 0
        or not SHA256.fullmatch(pin["manifest_sha256"])
        or not COMMIT.fullmatch(pin["generator_commit"])
        or not KAGGLE_SLUG.fullmatch(kaggle["kernel"])
        or type(kaggle["kernel_version"]) is not int
        or kaggle["kernel_version"] <= 0
        or not COMMIT.fullmatch(run["source_commit"])
        or run["kaggle"] != kaggle
        or run["dataset_manifest_sha256"] != pin["manifest_sha256"]
        or not isinstance(run["runtime"]["pytorch"], str)
        or not run["runtime"]["pytorch"]
        or (run["runtime"]["cuda"] is not None and not isinstance(run["runtime"]["cuda"], str))
    ):
        raise ValueError("Kaggle, source or runtime provenance differs from the training run")
    config = run["config"]
    validate_recorded_training_config(config, run["seed"])
    if config["epochs"] != CHECKPOINT_EPOCHS[-1]:
        raise ValueError("research freeze requires the full validation grid's training epochs")

    verified = preflight_training_release(release, directory / "dataset-pin.json")
    if any(value != pin[key] for key, value in verified.pin.items()):
        raise ValueError("dataset pin differs from the frozen bundle")
    data = verified.data
    _read_pinned(release / "calibration.json", manifest["calibration_sha256"])
    for split, seeds in (
        ("train", data.train.episode_seed),
        ("validation", data.validation.episode_seed),
    ):
        if run[f"{split}_seeds"] != [str(seed) for seed in seeds]:
            raise ValueError(f"training run {split} seeds differ from the pinned dataset")
    if selection["validation_seeds"] != sorted(data.validation.episode_seed):
        raise ValueError("selection validation seeds differ from the pinned dataset")
    for field, expected in (
        ("replay_terms", data.replay_config),
        ("replay_instrument", data.instrument),
    ):
        recorded = config.get(field)
        if recorded != expected or any(
            type(recorded[key]) not in ((int,) if type(value) is int else (int, float))
            for key, value in expected.items()
        ):
            raise ValueError(f"{field} differs from the pinned training release")


def _selection_winner(ordered_rows: list[dict], fee_keys: tuple[str, ...]) -> dict | None:
    eligible = [row for row in ordered_rows if row["status"] == "eligible"]
    if not eligible:
        return None
    expected_fees = set(fee_keys)
    recomputed: list[tuple[dict, float]] = []
    for row in eligible:
        risk = row.get("risk")
        risk_by_fee = row.get("risk_by_fee_bps")
        if (
            not _finite_number(risk)
            or not isinstance(risk_by_fee, dict)
            or risk_by_fee.keys() != expected_fees
            or any(not _finite_number(value) for value in risk_by_fee.values())
        ):
            raise ValueError("eligible selection candidates must declare finite risk")
        mean_risk = math.fsum(risk_by_fee[fee] / len(fee_keys) for fee in fee_keys)
        if not math.isclose(
            risk, mean_risk, rel_tol=RISK_MEAN_TOLERANCE, abs_tol=RISK_MEAN_TOLERANCE
        ):
            raise ValueError(
                "eligible selection candidate risk differs from mean of risk_by_fee_bps"
            )
        recomputed.append((row, mean_risk))
    minimum = min(mean_risk for _, mean_risk in recomputed)
    # §7.2 applies the tolerance to the global minimum before breaking ties.
    return next(row for row, mean_risk in recomputed if mean_risk - minimum <= RISK_TIE_TOLERANCE)


def verify_validation_selection(selection: dict, run: dict) -> dict:
    """Return the #16 winning row after checking its full audit and checkpoint binding."""
    selected = selection.get("model")
    config = run["config"]
    band_widths = selection.get("band_width_by_fee_bps")
    if (
        type(selection.get("schema_version")) is not int
        or selection["schema_version"] != 1
        or selection.get("split") != "validation"
        or selection.get("status") != "selected"
        or selection.get("criterion") != CRITERION
        or not isinstance(selected, dict)
        or selected.keys()
        != {
            "training_seed",
            "width",
            "learning_rate",
            "epoch",
            "checkpoint_sha256",
            "risk",
        }
        or selected["training_seed"] != run["seed"]
        or selected["width"] != config["width"]
        or selected["learning_rate"] != config["learning_rate"]
        or type(selected["epoch"]) is not int
        or selected["epoch"] != run["checkpoint_epoch"]
        or not 0 < selected["epoch"] <= config["epochs"]
        or selected["checkpoint_sha256"] != run["checkpoint_sha256"]
        or not _finite_number(selected["risk"])
        or not isinstance(band_widths, dict)
        or band_widths.keys() != set(FEE_KEYS)
        or any(
            type(width) not in (int, float) or width not in BAND_WIDTHS
            for width in band_widths.values()
        )
    ):
        raise ValueError("run metadata and selection must match the checkpoint and protocol")
    if (
        selection["validation_seeds"] != list(VALIDATION_SEEDS)
        or selection["blockers"] != []
        or type(selection["episode_count"]) is not int
        or selection["episode_count"] < len(VALIDATION_SEEDS)
        or run["seed"] != TRAINING_SEED
        or not 0 < run["config"]["epochs"] <= MAX_EPOCHS
    ):
        raise ValueError("selection does not cover the protocol validation scope")

    models = selection["model_candidates"]
    model_key = itemgetter("width", "learning_rate", "epoch")
    model_grid = {model_key(row) for row in models}
    model_winners = [row for row in models if row.get("decision") == "selected"]
    if (
        len(models) != len(CHECKPOINT_GRID)
        or model_grid != CHECKPOINT_GRID
        or any(row["status"] not in {"eligible", "failed"} for row in models)
        or len(model_winners) != 1
        or model_winners[0] is not _selection_winner(sorted(models, key=model_key), FEE_KEYS)
        or any(model_winners[0][key] != value for key, value in selected.items())
    ):
        raise ValueError("selected checkpoint does not match the complete #16 model audit")

    bands = selection["band_candidates_by_fee_bps"]
    if bands.keys() != band_widths.keys():
        raise ValueError("band audit does not cover all five fee levels")
    for fee, rows in bands.items():
        winners = [row for row in rows if row.get("decision") == "selected"]
        if (
            len(rows) != len(BAND_WIDTHS)
            or {row["width"] for row in rows} != set(BAND_WIDTHS)
            or any(row["status"] not in {"eligible", "failed"} for row in rows)
            or len(winners) != 1
            or winners[0] is not _selection_winner(sorted(rows, key=itemgetter("width")), (fee,))
            or winners[0]["width"] != band_widths[fee]
        ):
            raise ValueError(f"selected band at {fee} bps does not match the complete #16 audit")
    return model_winners[0]


def _interactive_scenarios(files: dict, manifest: dict, checkpoint_sha256: str) -> set[str]:
    evidence = json.loads(files["interactive-validation.json"])
    scenario_ids = evidence["scenario_ids"]
    figures = evidence["figures"]
    if (
        evidence["schema_version"] != 1
        or evidence["split"] != "validation"
        or evidence["status"] != "passed"
        or evidence["source_commit"] != manifest["source_commit"]
        or evidence["checkpoint_sha256"] != checkpoint_sha256
        or not isinstance(evidence["limitations"], str)
        or not evidence["limitations"].strip()
        or not isinstance(scenario_ids, list)
        or not scenario_ids
        or any(
            not isinstance(identifier, str) or not identifier.strip() for identifier in scenario_ids
        )
        or len(set(scenario_ids)) != len(scenario_ids)
        or not isinstance(figures, list)
        or not figures
        or len(set(figures)) != len(figures)
        or set(figures) != files.keys() - RESEARCH_FILES
    ):
        raise ValueError("interactive validation evidence does not match the frozen bundle")
    return set(scenario_ids)


def load_fixture(directory: Path, manifest_sha256: str) -> MlpCheckpoint:
    """Return the inference-only model from a verified synthetic bundle."""
    return _load(directory, manifest_sha256, release=None)


def load_frozen(directory: Path, manifest_sha256: str, release: Path) -> MlpCheckpoint:
    """Load a research checkpoint, verifying its pinned local train/validation release."""
    return _load(directory, manifest_sha256, release=release)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest_sha256", help="SHA256 obtained independently from the bundle")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true", help="verify a synthetic fixture bundle")
    mode.add_argument("--release", type=Path, help="local pinned #21 train/validation release")
    args = parser.parse_args()
    try:
        if args.fixture:
            load_fixture(args.directory, args.manifest_sha256)
        else:
            load_frozen(args.directory, args.manifest_sha256, args.release)
    except (LookupError, AttributeError, TypeError, ValueError, OSError, ArithmeticError) as error:
        parser.exit(1, f"Freeze verification failed: {error}\n")
    profile = "synthetic fixture" if args.fixture else "research bundle"
    fees = ", ".join(map(str, FEES_BPS[:-1])) + f" and {FEES_BPS[-1]}"
    print(f"Verified {profile} across {fees} bps.")


if __name__ == "__main__":
    main()
