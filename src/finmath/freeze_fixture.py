"""Load and verify the #17 freeze bundle against an external SHA256."""

import argparse
from pathlib import Path

from finmath.freeze_evidence import FIXTURE_FILES, RESEARCH_FILES, load_fixture, load_frozen
from finmath.validation_evidence import (
    ACTION_TOLERANCE,
    BAND_WIDTHS,
    CHECKPOINT_GRID,
    COMMIT,
    CRITERION,
    FEE_KEYS,
    FEES_BPS,
    FIGURE_NAME,
    KAGGLE_SLUG,
    RISK_MEAN_TOLERANCE,
    RISK_TIE_TOLERANCE,
    SHA256,
    VALIDATION_SEEDS,
    normalization_sha256,
    verify_validation_selection,
)

__all__ = [
    "ACTION_TOLERANCE",
    "BAND_WIDTHS",
    "CHECKPOINT_GRID",
    "COMMIT",
    "CRITERION",
    "FEES_BPS",
    "FEE_KEYS",
    "FIGURE_NAME",
    "FIXTURE_FILES",
    "KAGGLE_SLUG",
    "RESEARCH_FILES",
    "RISK_MEAN_TOLERANCE",
    "RISK_TIE_TOLERANCE",
    "SHA256",
    "VALIDATION_SEEDS",
    "load_fixture",
    "load_frozen",
    "normalization_sha256",
    "verify_validation_selection",
]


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
