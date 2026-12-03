"""Contract tests verifying research/protocol-v1.json against code constants."""

from __future__ import annotations

import json
import re
from pathlib import Path

from finmath.experiments.registry import POLICIES
from finmath.metrics import ALLOWED_POLICIES
from finmath.statistics import DEFAULT_COST_BPS_GRID
from finmath.training import preflight
from finmath.training.replay import COMMISSION_GRID, RISK_AVERSION
from finmath.validation_selection import BAND_WIDTHS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "research" / "protocol-v1.json"
PROTOCOL_DOC_PATH = ROOT / "docs" / "protocol.md"
MARKET_DAY_RS = ROOT / "crates" / "market-sim" / "src" / "application" / "market_day.rs"


def _load_protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def test_protocol_v1_governance_and_pending_approvals_match_docs() -> None:
    protocol = _load_protocol()
    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")

    assert protocol["protocol_version"] == "1.0-draft"
    assert protocol["status"] == "pending-team-review"
    assert protocol["team_review_completed"] is False
    assert protocol["dl_selection"]["approval"] == "issue-9-team-review-required"
    assert protocol["final_test_seed_manifest"]["used_for_runs"] is False
    assert len(protocol["revisions"]) >= 3

    team_review_match = re.search(r"^- \[([ x])\] Тим/Лев рассмотрели .*", doc_text, re.MULTILINE)
    assert team_review_match is not None
    if team_review_match.group(1) == " ":
        assert protocol["team_review_completed"] is False
        assert protocol["status"] == "pending-team-review"

    issue9_match = re.search(r"^- \[([ x])\] #9 приняла .*", doc_text, re.MULTILINE)
    assert issue9_match is not None
    if issue9_match.group(1) == " ":
        assert protocol["dl_selection"]["approval"] == "issue-9-team-review-required"


def test_protocol_v1_design_dimensions() -> None:
    protocol = _load_protocol()
    pop = protocol["population"]
    assert pop == {
        "fundamentalists": 60,
        "trend_traders": 50,
        "noise_traders": 50,
        "hedgers": 40,
    }
    assert sum(pop.values()) == 200
    assert protocol["burn_in_days"] == 500
    assert protocol["observed_days"] == 2000
    assert protocol["trading_days_per_year"] == 252
    assert protocol["expected_runs"] == 1000


def test_protocol_v1_volatility_model_matches_rust_engine() -> None:
    protocol = _load_protocol()
    model_id = protocol["observation_volatility"]["model_id"]
    assert model_id == "rolling_sample_sd_log_returns_20_v1"

    rust_source = MARKET_DAY_RS.read_text(encoding="utf-8")
    match = re.search(
        r'pub const OBSERVED_VOLATILITY_MODEL:\s*&str\s*=\s*"([^"]+)";',
        rust_source,
    )
    assert match is not None
    assert match.group(1) == model_id


def test_protocol_v1_policies_commissions_and_bands_match_python() -> None:
    protocol = _load_protocol()

    assert tuple(protocol["policies"]) == POLICIES
    assert set(protocol["policies"]) == ALLOWED_POLICIES

    commissions = tuple(float(c) for c in protocol["one_way_commissions"])
    assert commissions == COMMISSION_GRID
    assert tuple(round(c * 10_000) for c in commissions) == DEFAULT_COST_BPS_GRID

    assert tuple(float(w) for w in protocol["band_width_candidates"]) == BAND_WIDTHS


def test_protocol_v1_dl_selection_matches_preflight_and_replay() -> None:
    protocol = _load_protocol()
    dl = protocol["dl_selection"]

    assert tuple(dl["widths"]) == preflight.WIDTHS
    assert set(dl["learning_rates"]) == set(preflight.LEARNING_RATES)
    assert dl["batch_episodes_per_cost"] == preflight.BATCH_SIZE
    assert dl["training_seed"] == preflight.SEED
    assert dl["risk_aversion"] == RISK_AVERSION

    interval = dl["checkpoint_interval_epochs"]
    max_epochs = dl["max_epochs"]
    assert tuple(range(interval, max_epochs + 1, interval)) == preflight.CHECKPOINT_EPOCHS


def test_protocol_v1_seed_ranges_disjoint_and_holdout_split_valid() -> None:
    protocol = _load_protocol()
    ranges = list(protocol["seed_ranges_inclusive"].items())
    for i, (name_a, (lo_a, hi_a)) in enumerate(ranges):
        assert lo_a <= hi_a, f"{name_a} range is inverted"
        for name_b, (lo_b, hi_b) in ranges[i + 1 :]:
            assert hi_a < lo_b or hi_b < lo_a, f"{name_a} overlaps {name_b}"

    cal_lo, cal_hi = protocol["seed_ranges_inclusive"]["calibration"]
    holdout_first = protocol["calibration_holdout_first_seed"]
    assert cal_lo < holdout_first <= cal_hi

    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")
    section_match = re.search(r"### 7\.1\..*?(?=### 7\.2\.)", doc_text, re.DOTALL)
    assert section_match is not None
    section_7_1 = section_match.group(0)
    assert "10000–10049" in section_7_1
    assert "10050–10099" in section_7_1
    assert str(holdout_first) in section_7_1


def test_protocol_v1_hypotheses_and_bootstrap() -> None:
    protocol = _load_protocol()
    hypotheses = protocol["hypotheses"]
    assert [h["id"] for h in hypotheses] == ["H1", "H2", "H3"]
    assert all(h["alternative"] == "less" for h in hypotheses)
    assert protocol["alpha"] == 0.05
    assert protocol["ci_level"] == 0.95
    assert protocol["bootstrap"]["resamples"] == 20000
    assert protocol["bootstrap"]["seed"] == 71001
