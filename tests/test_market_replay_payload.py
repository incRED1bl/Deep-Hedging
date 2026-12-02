# AI assistance: OpenAI Codex (synthetic export fixture).
import json
import subprocess
import sys
from pathlib import Path

import pytest

from finmath.data_release import read_seeds, sha256_file
from finmath.kaggle_package import stage_release
from finmath.market_replay_payload import generate_payload
from finmath.training_input import load_training_release

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "defect", [None, "final seed", "missing close", "extra close", "no numpy", "template"]
)
def test_replay_payload_stages_verified_paths_or_rejects_bad_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str | None
) -> None:
    np = pytest.importorskip("numpy")
    config = ROOT / "crates/market-sim/tests/fixtures/integrated-scenario.json"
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

    def export(command, *, stdout, **kwargs):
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
        executable=binary,
        config=config,
        calibration=calibration,
        data_card=card,
        train_seeds=train,
        validation_seeds=validation,
    )
    if defect:
        message = {
            "final seed": "validation: seeds must be within",
            "missing close": "expected seed 20001, close 519",
            "extra close": "contains extra observations",
            "no numpy": "requires NumPy from the uv release group",
            "template": r"calibration\.json: template placeholder",
        }[defect]
        with pytest.raises(ValueError, match=message):
            generate_payload(target, **options)
        assert not target.exists()
        if defect in {"final seed", "no numpy", "template"}:
            assert not calls
        return

    generate_payload(target, **options)
    assert calls == ["train-seeds.json", "validation-seeds.json"]
    assert sha256_file(binary) in (target / "DATA_CARD.md").read_text()
    mount, pin = tmp_path / "mount", tmp_path / "pin.json"
    stage_release(
        target,
        mount,
        dataset="fixture/replay",
        title="Synthetic replay fixture",
        mode="exogenous_pretrain",
        created_at="2026-12-01T00:00:00+00:00",
        commit="a" * 40,
        lockfile=ROOT / "uv.lock",
        protocol=ROOT / "research/protocol-v1.json",
        pin_output=pin,
    )
    (mount / "dataset-metadata.json").unlink()
    release = load_training_release(mount, pin)
    assert release.train.episode_seed.tolist() == [20001, 20000]
    np.testing.assert_array_equal(release.train.strike, release.train.spot[:, 0])
    assert release.train.spot[0, [0, -1]].tolist() == pytest.approx([205.01, 205.21])
    assert release.validation.vol_observed.tolist() == [[0.125] * 21]
    assert json.loads((mount / "calibration.json").read_bytes()) == {
        "status": "uncalibrated_fixture"
    }
