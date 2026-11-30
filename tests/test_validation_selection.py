"""AI assistance: OpenAI ChatGPT, 2026-11-28. Синтетические проверки §7.2."""

import json
import math
from hashlib import sha256

import pytest

from finmath.validation_selection import (
    BAND_WIDTHS,
    CHECKPOINTS,
    FEES_BPS,
    ReplayResult,
    select_fixture,
    select_replay,
)

EPISODES = {(1000, "a"), (1001, "a")}


def replay(fees=FEES_BPS, pnl=0.0):
    return ReplayResult({fee: dict.fromkeys(EPISODES, pnl) for fee in fees})


def failed_search():
    failed = ReplayResult(failure="fixture: accounting check failed")
    return {
        "episodes": EPISODES,
        "checkpoints": dict.fromkeys(CHECKPOINTS, failed),
        "bands": {(fee, width): failed for fee in FEES_BPS for width in BAND_WIDTHS},
    }


def test_selects_model_and_per_fee_bands_with_all_tie_breaks():
    search = failed_search()
    search["checkpoints"].update(
        {
            (32, 0.0003, 5): replay(pnl=-5e-9),
            (32, 0.0003, 10): replay(),
            (32, 0.001, 5): replay(),
            (64, 0.0003, 5): replay(),
        }
    )
    for fee in FEES_BPS:
        search["bands"][fee, 0.025] = replay((fee,), pnl=-5e-9)
        search["bands"][fee, 0.05] = replay((fee,), pnl=0.001 if fee == 20 else 0.0)

    report = json.loads(json.dumps(select_fixture(**search), allow_nan=False))
    assert report["split"] == "fixture"
    assert report["status"] == "selected"
    assert report["model"] == {
        "width": 32,
        "learning_rate": 0.0003,
        "epoch": 5,
        "training_seed": 40000,
        "checkpoint_sha256": None,
        "risk": pytest.approx(5e-9),
    }
    assert report["band_width_by_fee_bps"] == {
        "0": 0.025,
        "5": 0.025,
        "10": 0.025,
        "20": 0.05,
        "40": 0.025,
    }
    assert len(report["model_candidates"]) == 80
    assert report["model_candidates"][1]["decision"] == "lost tie-break"


def test_entropic_risks_are_computed_by_fee_before_averaging():
    search = failed_search()
    pnl_by_fee = {fee: {(1000, "a"): -0.04, (1001, "a"): 0.02} for fee in FEES_BPS}
    pnl_by_fee[40] = {(1000, "a"): -100.0, (1001, "a"): 100.0}
    search["checkpoints"][32, 0.0003, 5] = ReplayResult(pnl_by_fee)
    report = select_fixture(**search)
    normal = math.log((math.exp(2) + math.exp(-1)) / 2) / 50
    stress = 100 + math.log(0.5) / 50
    assert report["model"]["risk"] == pytest.approx((4 * normal + stress) / 5)


def test_missing_nonfinite_and_unexpected_episodes_are_reported():
    search = failed_search()
    broken = {fee: dict.fromkeys(EPISODES, 0.0) for fee in FEES_BPS}
    broken[10] = {(1000, "a"): math.nan, (1001, "b"): 0.0}
    search["checkpoints"][32, 0.0003, 5] = ReplayResult(broken)
    search["checkpoints"][32, 0.0003, 10] = replay(FEES_BPS[:-1])
    del search["checkpoints"][32, 0.0003, 15]

    report = select_fixture(**search)
    assert report["status"] == "blocked"
    assert report["model"] is None
    assert report["blockers"] == [
        "no eligible MLP checkpoint",
        "no eligible band width for at least one fee",
        "unreported candidates",
    ]
    first, second, third, *_ = report["model_candidates"]
    assert first["errors_by_fee_bps"]["10"] == {
        "missing_episodes": [(1001, "a")],
        "unexpected_episodes": [(1001, "b")],
        "nonfinite_episodes": [(1000, "a")],
    }
    assert second["missing_fee_bps"] == [40]
    assert third["status"] == "unreported"


def test_invalid_fixture_seed_or_unregistered_candidate_is_rejected():
    search = failed_search()
    with pytest.raises(ValueError, match="fixture episodes"):
        select_fixture(**(search | {"episodes": {(30000, "a")}}))
    search["checkpoints"][128, 0.001, 5] = replay()
    with pytest.raises(ValueError, match="search grid"):
        select_fixture(**search)


def test_validation_requires_all_paired_seeds_and_pins_selected_checkpoint():
    search = failed_search()
    episodes = {(seed, "a") for seed in range(30000, 30050)}
    search["episodes"] = episodes
    digest = sha256(b"synthetic checkpoint bytes").hexdigest()

    pnl_by_fee = {fee: dict.fromkeys(episodes, 0.0) for fee in FEES_BPS}
    missing = dict(pnl_by_fee)
    missing[10] = dict(pnl_by_fee[10])
    del missing[10][30049, "a"]
    missing[10][30049, "b"] = 0.0
    search["checkpoints"][32, 0.0003, 5] = ReplayResult(pnl_by_fee, checkpoint_sha256="bad")
    search["checkpoints"][32, 0.0003, 10] = ReplayResult(missing, checkpoint_sha256=digest)
    search["checkpoints"][32, 0.0003, 15] = ReplayResult(pnl_by_fee, checkpoint_sha256=digest)
    for fee in FEES_BPS:
        search["bands"][fee, 0.0] = ReplayResult({fee: pnl_by_fee[fee]})

    report = select_replay(split="validation", **search)
    assert report["split"] == "validation"
    assert report["status"] == "selected"
    assert report["validation_seeds"] == list(range(30000, 30050))
    assert report["model"]["epoch"] == 15
    assert report["model"]["checkpoint_sha256"] == digest
    first, second, *_ = report["model_candidates"]
    assert first["reason"] == "invalid or missing checkpoint SHA256"
    assert second["errors_by_fee_bps"]["10"]["missing_episodes"] == [(30049, "a")]

    del search["checkpoints"][32, 0.0003, 15]
    assert select_replay(split="validation", **search)["model"] is None

    search["episodes"] = (episodes - {(30049, "a")}) | {(1000, "a")}
    with pytest.raises(ValueError, match=r"missing=\[30049\], unexpected=\[1000\]"):
        select_replay(split="validation", **search)
