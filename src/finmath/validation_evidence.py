"""Shared v1 evidence constants, normalization hash and training selection audit."""

# AI assistance: OpenAI Codex. Extracted the validation evidence contract.

import hashlib
import json
import math
import re
from operator import itemgetter

from finmath.research_protocol import (
    BAND_WIDTHS as BAND_WIDTHS,
)
from finmath.research_protocol import (
    CHECKPOINTS,
    MAX_EPOCHS,
    TIE_TOLERANCE,
    TRAINING_SEED,
    seed_range,
)
from finmath.research_protocol import (
    CRITERION as CRITERION,
)
from finmath.research_protocol import (
    FEES_BPS as FEES_BPS,
)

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


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA256 of the exact evidence bytes."""
    return hashlib.sha256(data).hexdigest()


def normalization_sha256(normalization: dict) -> str:
    """Hash the embedded normalization in the canonical freeze representation."""
    canonical = json.dumps(normalization, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(canonical.encode("utf-8"))


def is_finite_number(value: object) -> bool:
    """Check a finite JSON number, excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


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
            not is_finite_number(risk)
            or not isinstance(risk_by_fee, dict)
            or risk_by_fee.keys() != expected_fees
            or any(not is_finite_number(value) for value in risk_by_fee.values())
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
        or not is_finite_number(selected["risk"])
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
