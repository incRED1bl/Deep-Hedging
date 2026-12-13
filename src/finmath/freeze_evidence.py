"""Read and verify schema v1 fixture and research freeze bundles."""

# Freeze profiles, artifact binding and inference checks.
# Extracted the reader used by finalization and verification.

import json
import math
from pathlib import Path

from finmath.market_evidence import verify_interactive_transfer
from finmath.market_source import CELL_DIRECTORY
from finmath.mlp_checkpoint import FEATURES, MlpCheckpoint
from finmath.research_protocol import MAX_EPOCHS
from finmath.training.preflight import (
    preflight_training_release,
    validate_recorded_training_config,
)
from finmath.validation_evidence import (
    ACTION_TOLERANCE,
    BAND_WIDTHS,
    COMMIT,
    CRITERION,
    FEES_BPS,
    FIGURE_NAME,
    KAGGLE_SLUG,
    SHA256,
    is_finite_number,
    normalization_sha256,
    sha256_bytes,
    verify_validation_selection,
)

FIXTURE_FILES = {"actions.json", "checkpoint.json", "run.json", "selection.json"}
RESEARCH_FILES = FIXTURE_FILES | {
    "dataset-pin.json",
    "interactive-validation.json",
    "market-config.json",
    "market-plan.json",
    "market-source.json",
}


def _read_pinned(path: Path, expected_sha256: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: expected a regular file")
    data = path.read_bytes()
    if sha256_bytes(data) != expected_sha256:
        raise ValueError(f"{path.name}: SHA256 differs from its pin")
    return data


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
            or not all(is_finite_number(value) for value in features)
            or features[-1] != fee_bps / 10_000
            or not is_finite_number(target_fraction)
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

    return verify_payload(
        files, manifest, release, candidate=directory, cell_directory=directory / CELL_DIRECTORY
    )


def verify_payload(
    files: dict[str, bytes],
    manifest: dict,
    release: Path | None,
    *,
    candidate: Path,
    cell_directory: Path,
) -> MlpCheckpoint:
    """Check pinned payload bytes during report production and again on freeze intake."""
    fixture = release is None
    split = "fixture" if fixture else "validation"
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
        or not is_finite_number(selected["risk"])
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
        _verify_provenance(candidate, release, manifest, files, run, selection)
        scenarios = _interactive_scenarios(files, manifest, checkpoint_sha256)

    model = MlpCheckpoint.loads(files["checkpoint.json"])
    _verify_actions(
        json.loads(files["actions.json"]), files["checkpoint.json"], model, split, scenarios
    )
    if release is not None:
        verify_interactive_transfer(files, manifest, release, cell_directory=cell_directory)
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
    if config["epochs"] != MAX_EPOCHS:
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
