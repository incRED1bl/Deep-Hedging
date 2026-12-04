"""Exercise the scorer-to-replay configuration contract at both publication boundaries."""

# AI assistance: OpenAI Codex. Scorer inputs and replay paths are synthetic.
import json
from pathlib import Path

import pytest

from finmath.calibration.objective import evaluate_holdout, rank_candidates
from finmath.data_release import sha256_file
from finmath.kaggle_package import stage_release
from finmath.market_replay_payload import generate_payload

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def research_payload(tmp_path):
    np = pytest.importorskip("numpy")
    source = tmp_path / "source"
    source.mkdir()
    config = source / "simulation-config.json"
    config.write_bytes(
        (ROOT / "crates/market-sim/tests/fixtures/integrated-scenario.json").read_bytes()
    )
    summary = {
        "config_sha256": sha256_file(config),
        "return_count": 30,
        "annualized_volatility": 0.2,
        "daily_volatility": 0.01,
        "log_return_quantiles": {"p05": -0.02, "p95": 0.02},
        "acf_absolute_log_returns": {"1": 0.4, "5": 0.3, "20": 0.2},
    }
    meta = {
        "source": {"raw_sha256": "a" * 64},
        "splits": {"calibration": summary, "holdout": summary},
    }
    selection = rank_candidates(
        meta, {"seeds": ["10000"], "candidates": {"base": {"10000": summary}}}
    )
    holdout = evaluate_holdout(
        meta,
        {"candidate": "base", "seeds": ["10050"], "simulations": {"10050": summary}},
        selection,
    )
    (source / "calibration.json").write_text(
        json.dumps({"selection": selection, "holdout": holdout})
    )
    (source / "DATA_CARD.md").write_text("# Synthetic calibration binding test\n")
    for split, seed in (("train", 20000), ("validation", 30000)):
        (source / f"{split}-seeds.json").write_text(json.dumps([str(seed)]))
        np.savez(
            source / f"{split}-paths.npz",
            episode_seed=np.array([seed], dtype=np.uint64),
            spot=np.full((1, 21), 100.0),
            strike=np.array([100.0]),
            vol_observed=np.full((1, 21), 0.2),
        )
    return source


def package(source, output, pin):
    return stage_release(
        source,
        output,
        dataset="owner/replay",
        title="Replay",
        mode="exogenous_pretrain",
        created_at="2026-12-01T00:00:00Z",
        commit="a" * 40,
        lockfile=ROOT / "uv.lock",
        protocol=ROOT / "research/protocol-v1.json",
        pin_output=pin,
    )


def test_packages_matching_scorer_reports(tmp_path, research_payload):
    output = tmp_path / "release"
    package(research_payload, output, tmp_path / "pin.json")
    assert (output / "simulation-config.json").read_bytes() == (
        research_payload / "simulation-config.json"
    ).read_bytes()


@pytest.mark.parametrize("stage", ["generate", "package"])
@pytest.mark.parametrize(
    "change, message",
    [
        ("burn-in", "selected_config_sha256"),
        ("whitespace", "selected_config_sha256"),
        ("holdout digest", "holdout.config_sha256"),
        ("selected score", "selected score"),
        ("holdout candidate", "candidate"),
        ("holdout reference", "reference_sha256"),
        ("no holdout", "selection and holdout"),
        ("fixture marker", "fixture"),
    ],
)
def test_rejects_unbound_research_replay(tmp_path, research_payload, stage, change, message):
    source = research_payload
    config = source / "simulation-config.json"
    calibration = source / "calibration.json"
    evidence = json.loads(calibration.read_bytes())
    if change == "burn-in":
        config.write_text(json.dumps(json.loads(config.read_bytes()) | {"burn_in_days": 2}))
    elif change == "whitespace":
        config.write_bytes(config.read_bytes() + b"\n")
    elif change == "holdout digest":
        evidence["holdout"]["config_sha256"] = "0" * 64
    elif change == "selected score":
        evidence["selection"]["scores"][0]["config_sha256"] = "0" * 64
    elif change == "holdout candidate":
        evidence["holdout"]["candidate"] = "other"
    elif change == "holdout reference":
        evidence["holdout"]["reference_sha256"] = "0" * 64
    elif change == "no holdout":
        del evidence["holdout"]
    else:
        evidence = {"status": "uncalibrated_fixture"}
    calibration.write_text(json.dumps(evidence))

    output, pin = tmp_path / "output", tmp_path / "existing-pin.json"
    pin.write_bytes(b"previous pin")
    with pytest.raises(ValueError, match=message):
        if stage == "generate":
            generate_payload(
                output,
                executable=tmp_path / "must-not-be-opened",
                config=config,
                calibration=calibration,
                data_card=source / "DATA_CARD.md",
                train_seeds=source / "train-seeds.json",
                validation_seeds=source / "validation-seeds.json",
            )
        else:
            package(source, output, pin)
    assert not output.exists()
    assert pin.read_bytes() == b"previous pin"
