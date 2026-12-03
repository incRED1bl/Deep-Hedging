# AI assistance: OpenAI Codex, 2026-11-28 (offline tracking tests).
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from finmath.training.tracking import offline_tracking

RUN_CONFIG = {
    "seed": 40000,
    "epochs": 10,
    "learning_rate": 0.001,
    "fee_bps": (0, 5, 10, 20, 40),
    "width": 32,
    "dataset": "team/synthetic-replay",
    "release_id": "synthetic-replay",
    "release_version": 7,
    "dataset_manifest_sha256": "b" * 64,
    "source_commit": "c" * 40,
    "staged_run_id": "d" * 32,
}


def test_tracking_disabled_without_sdk(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with offline_tracking(tmp_path, **RUN_CONFIG) as tracker:
        tracker.log_epoch(epoch=1, train_loss=0.4, validation_risk_by_fee_bps={0: 0.3})
        tracker.log_checkpoint(epoch=1, sha256="a" * 64)
    assert tracker.run_file is None
    assert list(tmp_path.iterdir()) == []


def test_tracking_enabled_without_sdk(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with (
        pytest.raises(RuntimeError, match="wandb SDK in the selected runtime image"),
        offline_tracking(tmp_path, enabled=True, **RUN_CONFIG),
    ):
        pytest.fail("expected initialization to stop before training")


def test_offline_tracking_logs_aggregates_and_checkpoint_hash(monkeypatch, tmp_path):
    run_file = tmp_path / "wandb" / "offline-run-example" / "run-example.wandb"
    run_file.parent.mkdir(parents=True)
    run = MagicMock()
    run.__enter__.return_value = run

    def finish(*_):
        run_file.write_bytes(b"test offline record")

    run.__exit__.side_effect = finish
    run.settings = SimpleNamespace(sync_file=str(run_file))
    run.summary = {}
    wandb = SimpleNamespace(init=Mock(return_value=run), Settings=Mock(side_effect=dict))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_MODE", "online")

    with offline_tracking(tmp_path, enabled=True, **RUN_CONFIG) as tracker:
        tracker.log_epoch(
            epoch=5,
            train_loss=0.4,
            validation_risk_by_fee_bps={0: 0.2, 5: 0.3, 10: 0.4, 20: 0.5, 40: 0.6},
        )
        with pytest.raises(ValueError, match="SHA-256"):
            tracker.log_checkpoint(epoch=5, sha256="/local/checkpoint")
        tracker.log_checkpoint(epoch=5, sha256="a" * 64)
        assert tracker.run_file is None

    kwargs = wandb.init.call_args.kwargs
    assert kwargs["mode"] == "offline"
    assert kwargs["dir"] == tmp_path
    assert kwargs["save_code"] is False
    assert kwargs["name"] == "MLP 32×32 · LR 0.001"
    assert kwargs["group"] == "Train synthetic-replay v7 · seed 40000"
    assert kwargs["id"] != RUN_CONFIG["staged_run_id"]
    assert kwargs["config"] == dict(
        RUN_CONFIG,
        optimizer="Adam",
        layers=2,
        protocol="1.0-draft §7.2",
        fee_bps=[0, 5, 10, 20, 40],
    )
    assert kwargs["settings"] == {
        "console": "off",
        "disable_code": True,
        "disable_git": True,
        "disable_job_creation": True,
        "host": "finmath-offline",
        "x_disable_machine_info": True,
        "x_disable_meta": True,
        "x_disable_stats": True,
        "x_save_requirements": False,
    }
    assert [call.args[0] for call in run.log.call_args_list] == [
        {
            "epoch": 5,
            "train/loss": 0.4,
            "validation/mean_risk": 0.4,
            "validation/risk_0bps": 0.2,
            "validation/risk_5bps": 0.3,
            "validation/risk_10bps": 0.4,
            "validation/risk_20bps": 0.5,
            "validation/risk_40bps": 0.6,
        },
    ]
    assert run.summary == {"checkpoint/epoch": 5, "checkpoint/sha256": "a" * 64}
    assert tracker.run_file == run_file
