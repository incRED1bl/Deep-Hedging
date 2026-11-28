"""Load and verify the #17 synthetic freeze fixture against an external SHA256."""

# AI assistance: OpenAI ChatGPT, 2026-11-28. Synthetic bundle and inference checks.

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from finmath.mlp_checkpoint import FEATURES, MlpCheckpoint

FIXTURE_FILES = {"actions.json", "checkpoint.json", "run.json", "selection.json"}
FEES_BPS = (0, 5, 10, 20, 40)
BAND_WIDTHS = (0, 0.01, 0.025, 0.05, 0.10, 0.20)
CRITERION = "mean-of-five-per-cost-entropic-risks"
ACTION_TOLERANCE = 1e-10


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_pinned(path: Path, expected_sha256: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: expected a regular file")
    data = path.read_bytes()
    if _sha256(data) != expected_sha256:
        raise ValueError(f"{path.name}: SHA256 differs from its pin")
    return data


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _verify_actions(actions: dict, checkpoint_bytes: bytes, model: MlpCheckpoint) -> None:
    if actions["schema_version"] != 1 or actions["split"] != "fixture":
        raise ValueError("expected schema v1 synthetic action vectors")
    rows = []
    reference_fractions = []
    seen_fees = set()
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
    if seen_fees != set(FEES_BPS):
        raise ValueError("action coverage must include all five fee levels")

    fractions = model.target_fractions(rows)
    if fractions != MlpCheckpoint.loads(checkpoint_bytes).target_fractions(rows):
        raise ValueError("reloading the checkpoint changed batched inference")
    for actual, reference in zip(fractions, reference_fractions, strict=True):
        if not 0 <= actual <= 1 or not math.isclose(
            actual, reference, rel_tol=0, abs_tol=ACTION_TOLERANCE
        ):
            raise ValueError("inference does not reproduce the pinned reference actions")


def load_fixture(directory: Path, manifest_sha256: str) -> MlpCheckpoint:
    """Return the inference-only model from a verified synthetic bundle."""
    manifest = json.loads(_read_pinned(directory / "manifest.json", manifest_sha256))
    if (
        manifest["schema_version"] != 1
        or manifest["purpose"] != "synthetic_fixture"
        or manifest["final_test_included"] is not False
        or manifest["kaggle"] is not None
    ):
        raise ValueError(
            "only synthetic schema v1 bundles without Kaggle or final test are supported"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["source_commit"]):
        raise ValueError("source_commit must be a full Git SHA")
    if manifest["fees_bps"] != list(FEES_BPS):
        raise ValueError("manifest must declare the protocol's five fee levels")
    if manifest["files"].keys() != FIXTURE_FILES:
        raise ValueError("manifest payload differs from the synthetic schema")
    if {entry.name for entry in directory.iterdir()} != FIXTURE_FILES | {"manifest.json"}:
        raise ValueError("bundle files differ from the manifest")
    files = {
        name: _read_pinned(directory / name, expected)
        for name, expected in manifest["files"].items()
    }

    checkpoint = json.loads(files["checkpoint.json"])
    normalization = json.dumps(
        checkpoint["normalization"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if _sha256(normalization) != manifest["normalization_sha256"]:
        raise ValueError("normalization SHA256 differs from the manifest")

    run = json.loads(files["run.json"])
    selection = json.loads(files["selection.json"])
    selected = selection["model"]
    config = run["config"]
    runtime = run["runtime"]
    checkpoint_sha256 = manifest["files"]["checkpoint.json"]
    band_widths = selection["band_width_by_fee_bps"]
    if (
        run["purpose"] != "synthetic_fixture"
        or run["checkpoint_sha256"] != checkpoint_sha256
        or not {"python", "pytorch", "cuda", "device"} <= runtime.keys()
        or not all(isinstance(runtime[key], str) and runtime[key] for key in ("python", "device"))
        or config["commissions"] != [fee / 10_000 for fee in FEES_BPS]
        or selection["schema_version"] != 1
        or selection["split"] != "fixture"
        or selection["status"] != "selected"
        or selection["criterion"] != CRITERION
        or not isinstance(selected, dict)
        or selected["checkpoint_sha256"] != checkpoint_sha256
        or selected["training_seed"] != run["seed"]
        or selected["width"] != config["width"]
        or selected["width"] != len(checkpoint["layers"][0]["bias"])
        or selected["learning_rate"] != config["learning_rate"]
        or selected["epoch"] != config["epochs"]
        or not _finite_number(selected["risk"])
        or band_widths.keys() != {str(fee) for fee in FEES_BPS}
        or any(
            type(width) not in (int, float) or width not in BAND_WIDTHS
            for width in band_widths.values()
        )
    ):
        raise ValueError(
            "run metadata and selection must match the synthetic checkpoint and protocol"
        )

    model = MlpCheckpoint.loads(files["checkpoint.json"])
    _verify_actions(json.loads(files["actions.json"]), files["checkpoint.json"], model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest_sha256", help="SHA256 obtained independently from the bundle")
    args = parser.parse_args()
    try:
        load_fixture(args.directory, args.manifest_sha256)
    except (KeyError, AttributeError, TypeError, ValueError, OSError, ArithmeticError) as error:
        parser.exit(1, f"Synthetic freeze verification failed: {error}\n")
    print("Verified synthetic freeze fixture across 0, 5, 10, 20 and 40 bps.")


if __name__ == "__main__":
    main()
