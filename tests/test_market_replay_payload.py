# AI assistance: OpenAI Codex (synthetic export fixture).
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from finmath.data_release import read_seeds, sha256_file
from finmath.kaggle_package import stage_release
from finmath.market_replay_payload import generate_payload
from finmath.training_input import load_training_release

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "final seed",
        "missing close",
        "extra close",
        "no numpy",
        "template",
        "legacy config",
        "unknown model",
        "stale exporter",
    ],
)
def test_replay_payload_stages_verified_paths_or_rejects_bad_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str | None
) -> None:
    np = pytest.importorskip("numpy")
    config = ROOT / "crates/market-sim/tests/fixtures/integrated-scenario.json"
    if defect in {"legacy config", "unknown model"}:
        settings = json.loads(config.read_bytes())
        settings.pop("observed_volatility_model", None)
        if defect == "unknown model":
            settings["observed_volatility_model"] = "ewma_094"
        config = tmp_path / "config.json"
        config.write_text(json.dumps(settings))
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        '{"status":"REPLACE_WITH_STATUS"}'
        if defect == "template"
        else '{"status":"uncalibrated_fixture"}',
        encoding="utf-8",
    )
    card = tmp_path / "DATA_CARD.md"
    card.write_text("# Fixture\n\nSynthetic calibration-path smoke test.\n", encoding="utf-8")
    train = tmp_path / "train.json"
    train.write_text('["20001", "20000"]')
    validation = tmp_path / "validation.json"
    validation.write_text('["90000"]' if defect == "final seed" else '["30000"]')
    binary = tmp_path / "rust"
    binary.write_bytes(b"fixture Rust executable")

    calls = []
    probes = []

    def export(command, **kwargs):
        if command[1] == "--observed-volatility-model":
            probes.append(command)
            model = (
                "ewma_094" if defect == "stale exporter" else "rolling_sample_sd_log_returns_20_v1"
            )
            return subprocess.CompletedProcess(command, 0, stdout=model + "\n", stderr="")
        stdout = kwargs["stdout"]
        executable, scenario, seeds = map(Path, command)
        assert executable != binary
        assert executable.read_bytes() == binary.read_bytes()
        assert scenario.read_bytes() == config.read_bytes()
        calls.append(seeds.name)
        stdout.write(b"seed,step,close_ticks,annualized_volatility\n")
        for seed in read_seeds(seeds):
            last_close = 519 if defect == "missing close" else 521
            for step in range(500, last_close):
                stdout.write(f"{seed},{step},{seed + step},0.125\n".encode())
        if defect == "extra close":
            stdout.write(b"20000,521,10000,0.125\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", export)
    if defect == "no numpy":
        monkeypatch.setitem(sys.modules, "numpy", None)
    target = tmp_path / "payload"
    options = dict(
        fixture=True,
        executable=binary,
        config=config,
        calibration=calibration,
        data_card=card,
        train_seeds=train,
        validation_seeds=validation,
    )
    if defect and defect != "legacy config":
        message = {
            "final seed": "validation: seeds must be within",
            "missing close": "expected seed 20001, close 519",
            "extra close": "contains extra observations",
            "no numpy": "requires NumPy from the uv release group",
            "template": r"calibration\.json: template placeholder",
            "stale exporter": "observed_volatility_model",
            "unknown model": "observed_volatility_model",
        }[defect]
        with pytest.raises(ValueError, match=message):
            generate_payload(target, **options)
        assert not target.exists()
        if defect in {"final seed", "no numpy", "template", "stale exporter", "unknown model"}:
            assert not calls
            assert len(probes) == int(defect == "stale exporter")
        return

    generate_payload(target, **options)
    assert calls == ["train-seeds.json", "validation-seeds.json"]
    assert (target / "simulation-config.json").read_bytes() == config.read_bytes()
    generation = (target / "DATA_CARD.md").read_text()
    assert sha256_file(binary) in generation
    assert "rolling_sample_sd_log_returns_20_v1" in generation
    mount, pin = tmp_path / "mount", tmp_path / "pin.json"
    stage_release(
        target,
        mount,
        fixture=True,
        dataset="fixture/replay",
        title="Synthetic replay fixture",
        mode="exogenous_pretrain",
        created_at="2026-12-01T00:00:00+00:00",
        commit="a" * 40,
        lockfile=ROOT / "uv.lock",
        protocol=ROOT / "research/protocol-v1.json",
        pin_output=pin,
    )
    assert json.loads((mount / "manifest.json").read_bytes())["fixture_only"] is True
    (mount / "dataset-metadata.json").unlink()
    release = load_training_release(mount, pin)
    assert release.train.episode_seed.tolist() == [20001, 20000]
    np.testing.assert_array_equal(release.train.strike, release.train.spot[:, 0])
    assert release.train.spot[0, [0, -1]].tolist() == pytest.approx([205.01, 205.21])
    assert release.validation.vol_observed.tolist() == [[0.125] * 21]
    assert json.loads((mount / "calibration.json").read_bytes()) == {
        "status": "uncalibrated_fixture"
    }


@pytest.mark.skipif(shutil.which("cargo") is None, reason="requires the Rust replay exporter")
def test_rust_replay_volatility_matches_the_exported_closes(tmp_path: Path) -> None:
    config = json.loads(
        (ROOT / "crates/market-sim/tests/fixtures/integrated-scenario.json").read_bytes()
    )
    config.update(burn_in_days=0, trading_days_per_year=365, initial_annualized_volatility=0.37)
    config["call"]["maturity_days"] = 42
    scenario = tmp_path / "scenario.json"
    scenario.write_text(json.dumps(config))
    seeds = tmp_path / "seeds.json"
    seeds.write_text('["20001"]')
    exporter = ["cargo", "run", "--locked", "--example", "export_replay_paths", "--"]
    output = subprocess.check_output([*exporter, scenario, seeds], cwd=ROOT, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    assert [int(row["step"]) for row in rows] == list(range(43))
    closes = [int(row["close_ticks"]) for row in rows]
    returns = [math.log(current / previous) for previous, current in pairwise(closes)]
    assert len(set(returns)) > 1
    for step, row in enumerate(rows):
        expected = (
            0.37 if step < 20 else statistics.stdev(returns[step - 20 : step]) * math.sqrt(365)
        )
        assert float(row["annualized_volatility"]) == pytest.approx(expected, rel=1e-12, abs=1e-14)
    model = subprocess.check_output([*exporter, "--observed-volatility-model"], cwd=ROOT, text=True)
    assert model.strip() == config["observed_volatility_model"]
