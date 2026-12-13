"""Contract tests verifying research/protocol-v1.json against code constants."""

from __future__ import annotations

import copy
import json
import re
from hashlib import sha256
from pathlib import Path

import pytest

from finmath.experiments.registry import POLICIES
from finmath.metrics import ALLOWED_POLICIES
from finmath.statistics import DEFAULT_COST_BPS_GRID, cli, final_protocol
from finmath.training import preflight
from finmath.training.replay import COMMISSION_GRID, RISK_AVERSION
from finmath.validation_selection import BAND_WIDTHS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "research" / "protocol-v1.json"
PROTOCOL_DOC_PATH = ROOT / "docs" / "protocol.md"
MARKET_DAY_RS = ROOT / "crates" / "market-sim" / "src" / "application" / "market_day.rs"


def _load_protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def _assert_governance_matches_docs(protocol: dict, doc_text: str) -> None:
    team_review_match = re.search(r"^- \[([ x])\] Тим/Лев рассмотрели .*", doc_text, re.MULTILINE)
    assert team_review_match is not None
    team_checked = team_review_match.group(1) == "x"
    assert protocol["team_review_completed"] is team_checked
    assert (protocol["status"] == "approved") is team_checked

    issue9_match = re.search(r"^- \[([ x])\] #9 приняла .*", doc_text, re.MULTILINE)
    assert issue9_match is not None
    issue9_checked = issue9_match.group(1) == "x"
    issue9_approved = protocol["dl_selection"]["approval"] != "issue-9-team-review-required"
    assert issue9_approved is issue9_checked


def test_protocol_v1_governance_and_ratified_approvals_match_docs() -> None:
    protocol = _load_protocol()
    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")

    assert protocol["protocol_version"] == "1.0"
    assert protocol["status"] == "approved"
    assert protocol["team_review_completed"] is True
    assert protocol["dl_selection"]["approval"] == "approved"
    assert protocol["final_test_seed_manifest"]["used_for_runs"] is True
    assert len(protocol["revisions"]) >= 4

    expected_sha256 = sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    assert final_protocol.APPROVED_PROTOCOL_SHA256 == expected_sha256
    assert cli.APPROVED_PROTOCOL_SHA256 == expected_sha256

    _assert_governance_matches_docs(protocol, doc_text)


def test_final_release_preserves_registration_and_rejects_another_manifest(tmp_path: Path) -> None:
    released = PROTOCOL_PATH.read_bytes()
    assert final_protocol.REGISTERED_PROTOCOL.read_bytes() == released
    # Undo only the release flag and recover the exact pre-freeze registration.
    original = released.replace(b'"used_for_runs": true', b'"used_for_runs": false')
    assert sha256(original).hexdigest() == (
        "75dcf6811b8844885f39701796fefd953ba8fabd21fed16885214391a8d7282e"
    )

    other = tmp_path / "synthetic.json"
    other.write_text(json.dumps([str(i) for i in range(90000, 90050)]), encoding="utf-8")
    for load in (final_protocol.load_final_protocol, cli._verify_and_load_final_manifest):
        with pytest.raises(ValueError, match="seed manifest SHA256 differs"):
            load(other)


def test_registered_manifest_field_preserves_uint64_and_rejects_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "synthetic.json"
    values = [str(2**64 - 1 - i) for i in range(50)]
    protocol_path = tmp_path / "protocol.json"

    def register(payload: dict) -> None:
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        protocol = _load_protocol()
        protocol["final_test_seed_manifest"]["sha256"] = sha256(manifest.read_bytes()).hexdigest()
        protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
        pin = sha256(protocol_path.read_bytes()).hexdigest()
        monkeypatch.setattr(cli, "REGISTERED_PROTOCOL_PATH", protocol_path)
        monkeypatch.setattr(final_protocol, "REGISTERED_PROTOCOL", protocol_path)
        for module in (cli, final_protocol):
            monkeypatch.setattr(module, "APPROVED_PROTOCOL_SHA256", pin)

    register({"schema_version": 1, "seeds_uint64_decimal": values})
    expected = list(map(int, values))
    assert list(final_protocol.load_final_protocol(manifest).seeds) == expected
    assert cli._verify_and_load_final_manifest(manifest)[0] == expected
    assert cli.load_expected_seeds(manifest) == expected

    for bad in ({"seeds": values, "seeds_uint64_decimal": values}, {"wrong": values}):
        register(bad)
        for load in (final_protocol.load_final_protocol, cli._verify_and_load_final_manifest):
            with pytest.raises(ValueError, match="exactly one seed array"):
                load(manifest)


def test_protocol_v1_governance_mismatch_fails() -> None:
    protocol = _load_protocol()
    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")

    doc_team_unchecked = doc_text.replace(
        "- [x] Тим/Лев рассмотрели", "- [ ] Тим/Лев рассмотрели", 1
    )
    assert doc_team_unchecked != doc_text
    with pytest.raises(AssertionError):
        _assert_governance_matches_docs(protocol, doc_team_unchecked)

    doc_issue9_unchecked = doc_text.replace("- [x] #9 приняла", "- [ ] #9 приняла", 1)
    assert doc_issue9_unchecked != doc_text
    with pytest.raises(AssertionError):
        _assert_governance_matches_docs(protocol, doc_issue9_unchecked)

    json_team_pending = copy.deepcopy(protocol)
    json_team_pending["status"] = "pending-team-review"
    json_team_pending["team_review_completed"] = False
    with pytest.raises(AssertionError):
        _assert_governance_matches_docs(json_team_pending, doc_text)

    json_issue9_pending = copy.deepcopy(protocol)
    json_issue9_pending["dl_selection"]["approval"] = "issue-9-team-review-required"
    with pytest.raises(AssertionError):
        _assert_governance_matches_docs(json_issue9_pending, doc_text)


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


def _assert_calibration_split_matches_docs(protocol: dict, doc_text: str) -> None:
    cal_lo, cal_hi = protocol["seed_ranges_inclusive"]["calibration"]
    holdout_first = protocol["calibration_holdout_first_seed"]
    assert cal_lo < holdout_first <= cal_hi

    section_match = re.search(r"### 7\.1\..*?(?=### 7\.2\.)", doc_text, re.DOTALL)
    assert section_match is not None
    section_7_1 = section_match.group(0)

    fit_range = f"{cal_lo}–{holdout_first - 1}"
    holdout_range = f"{holdout_first}–{cal_hi}"
    assert f"calibration_holdout_first_seed = {holdout_first}" in section_7_1
    assert f"fit {fit_range}" in section_7_1
    assert f"holdout {holdout_range}" in section_7_1


def test_protocol_v1_seed_ranges_disjoint_and_holdout_split_valid() -> None:
    protocol = _load_protocol()
    ranges = list(protocol["seed_ranges_inclusive"].items())
    for i, (name_a, (lo_a, hi_a)) in enumerate(ranges):
        assert lo_a <= hi_a, f"{name_a} range is inverted"
        for name_b, (lo_b, hi_b) in ranges[i + 1 :]:
            assert hi_a < lo_b or hi_b < lo_a, f"{name_a} overlaps {name_b}"

    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")
    _assert_calibration_split_matches_docs(protocol, doc_text)


def test_protocol_v1_calibration_split_mismatch_fails() -> None:
    protocol = _load_protocol()
    doc_text = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")

    drifted = copy.deepcopy(protocol)
    drifted["calibration_holdout_first_seed"] = 10049
    with pytest.raises(AssertionError):
        _assert_calibration_split_matches_docs(drifted, doc_text)


def test_protocol_v1_hypotheses_and_bootstrap() -> None:
    protocol = _load_protocol()
    hypotheses = protocol["hypotheses"]
    assert [h["id"] for h in hypotheses] == ["H1", "H2", "H3"]
    assert all(h["alternative"] == "less" for h in hypotheses)
    assert protocol["alpha"] == 0.05
    assert protocol["ci_level"] == 0.95
    assert protocol["bootstrap"]["resamples"] == 20000
    assert protocol["bootstrap"]["seed"] == 71001
