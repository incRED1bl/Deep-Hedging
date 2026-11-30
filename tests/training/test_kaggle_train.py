import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from finmath.data_release import sha256_file
from finmath.finance import european_call, funding_to_continuous_rate
from finmath.kaggle_package import stage_release
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.replay import COMMISSION_GRID, ReplayConfig, ReplayEpisode, replay_episode
from finmath.training_input import load_training_release

pytest.importorskip("torch")

from finmath.training.kaggle_train import main, run_training  # noqa: E402


@pytest.fixture
def path_dtype() -> np.dtype:
    return np.dtype(np.float64)


@pytest.fixture
def pinned_release(
    tmp_path: Path, request: pytest.FixtureRequest, path_dtype: np.dtype
) -> tuple[Path, Path]:
    validation_count = getattr(request, "param", 50)
    source = tmp_path / "source"
    source.mkdir()
    config_fixture = (
        Path(__file__).resolve().parents[2]
        / "crates/market-sim/tests/fixtures/simulation-config.json"
    )
    config = json.loads(config_fixture.read_bytes())
    config["call"]["maturity_days"] = 20
    config["annual_funding_rate"] = 0.02
    (source / "simulation-config.json").write_text(json.dumps(config))
    (source / "calibration.json").write_text('{"purpose":"fixture"}')
    (source / "DATA_CARD.md").write_text("# Synthetic fixture\n")
    (source / "train-seeds.json").write_text('["20000","20001"]')
    validation_seeds = range(30_000, 30_000 + validation_count)
    (source / "validation-seeds.json").write_text(json.dumps(list(map(str, validation_seeds))))
    for split, seeds, closes, sigma in (
        ("train", (20000, 20001), ((100,) * 20 + (104,), (100,) * 20 + (97,)), 0.2),
        (
            "validation",
            validation_seeds,
            tuple((101,) * 20 + (110 - index / 4,) for index in range(validation_count)),
            0.35,
        ),
    ):
        np.savez(
            source / f"{split}-paths.npz",
            episode_seed=np.asarray(seeds, dtype=np.uint64),
            spot=np.asarray(closes, dtype=path_dtype),
            vol_observed=np.full((len(seeds), 21), sigma, dtype=path_dtype),
            strike=np.full(len(seeds), 100, dtype=path_dtype),
        )
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        '{"seed_ranges_inclusive":{"train":[20000,29999],"validation":[30000,30049]}}'
    )
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n")
    mount, pin = tmp_path / "mounted", tmp_path / "external-pin.json"
    stage_release(
        source,
        mount,
        dataset="owner/fixture",
        title="Synthetic training fixture",
        mode="exogenous_pretrain",
        created_at="2026-11-27T21:00:00Z",
        commit="a" * 40,
        lockfile=lockfile,
        protocol=protocol,
        pin_output=pin,
    )
    (mount / "dataset-metadata.json").unlink()
    pin.write_text(json.dumps(json.loads(pin.read_bytes()) | {"dataset_version": 1}))
    return mount, pin


def test_training_requires_verified_pin_before_adam(
    tmp_path: Path, pinned_release: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, pin = pinned_release
    pin.write_text(json.dumps(json.loads(pin.read_bytes()) | {"manifest_sha256": "0" * 64}))
    output = tmp_path / "unverified"

    def fail_adam(*args, **kwargs):
        pytest.fail("optimizer created before release verification")

    monkeypatch.setattr("torch.optim.Adam", fail_adam)
    with pytest.raises(ValueError, match="manifest SHA256"):
        run_training(mount, pin, output, source_commit="b" * 40, kernel="owner/fixture")
    assert not output.exists()


@pytest.mark.parametrize("pinned_release", [49], indirect=True)
def test_training_requires_full_validation_split_before_adam(
    tmp_path: Path, pinned_release: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, pin = pinned_release
    output = tmp_path / "invalid-validation"

    def fail_adam(*args, **kwargs):
        pytest.fail("optimizer created before protocol verification")

    monkeypatch.setattr("torch.optim.Adam", fail_adam)
    with pytest.raises(ValueError, match="all 50 seeds"):
        run_training(mount, pin, output, source_commit="b" * 40, kernel="owner/fixture")
    assert not output.exists()


@pytest.mark.parametrize(
    "path_dtype",
    [np.dtype(np.float64), np.dtype(np.float64).newbyteorder("S")],
    ids=["native", "non-native"],
)
def test_trains_and_exports_reproducible_checkpoint_and_validation_pnl(
    tmp_path: Path, pinned_release: tuple[Path, Path], path_dtype: np.dtype
) -> None:
    mount, pin = pinned_release
    data = load_training_release(mount, pin)
    for paths in (data.train, data.validation):
        assert paths.spot.dtype == paths.vol_observed.dtype == paths.strike.dtype == path_dtype
    settings = {
        "source_commit": "b" * 40,
        "kernel": "owner/fixture",
        "run_id": "c" * 32,
        "epochs": 10,
        "device": "cpu",
    }
    for output in (tmp_path / "first", tmp_path / "second"):
        run_training(mount, pin, output, **settings)
    first = tmp_path / "first"
    second = tmp_path / "second"
    summary = json.loads((first / "training-summary.json").read_bytes())
    assert [row["epoch"] for row in summary["checkpoints"]] == [5, 10]
    assert summary["checkpoints"][0]["sha256"] != summary["checkpoints"][1]["sha256"]
    assert summary["runtime"]["device"] == "cpu"
    checkpoint_dir = first / "epoch-005"
    checkpoint = checkpoint_dir / "checkpoint.json"
    assert checkpoint.read_bytes() == (second / "epoch-005" / "checkpoint.json").read_bytes()
    model = MlpCheckpoint.load(checkpoint)

    run = json.loads((checkpoint_dir / "run.json").read_bytes())
    report = json.loads((checkpoint_dir / "validation-pnl.json").read_bytes())
    assert run["purpose"] == "train_validation"
    assert run["train_seeds"] == ["20000", "20001"]
    assert run["validation_seeds"] == list(map(str, range(30_000, 30_050)))
    assert run["checkpoint_epoch"] == 5
    assert run["config"]["epochs"] == 10
    assert run["kaggle"] == {"kernel": "owner/fixture", "kernel_version": None}
    assert run["run_id"] == "c" * 32
    assert run["dataset_manifest_sha256"] == sha256_file(mount / "manifest.json")
    assert report["checkpoint_sha256"] == run["checkpoint_sha256"] == sha256_file(checkpoint)

    normalization = json.loads(checkpoint.read_bytes())["normalization"]
    assert normalization["mean"][2] == pytest.approx(0.2)
    terms = ReplayConfig(**data.replay_config)
    paths = data.validation
    rate = funding_to_continuous_rate(terms.annual_funding_rate, terms.days_per_year)
    for index, record in enumerate(report["episodes"]):
        spot = tuple(map(float, paths.spot[index]))
        vol = tuple(map(float, paths.vol_observed[index]))
        strike = float(paths.strike[index])
        premium = european_call(spot[0], strike, paths.horizon / terms.days_per_year, vol[0], rate)
        episode = ReplayEpisode(spot, vol, strike, premium.price)
        assert record["seed"] == str(paths.episode_seed[index])
        assert record["episode_id"] == "0"
        for fee in COMMISSION_GRID:
            result = replay_episode(
                episode,
                replace(terms, commission=fee),
                lambda features: model.target_fractions([features])[0],
            )
            fee_key = str(round(fee * 10_000))
            assert record["normalized_pnl_by_fee_bps"][fee_key] == pytest.approx(
                result.normalized_pnl
            )


def test_local_training_cannot_assign_kernel_version(
    tmp_path: Path,
    pinned_release: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mount, pin = pinned_release
    rejected_api = tmp_path / "rejected-api"
    with pytest.raises(TypeError, match="kernel_version"):
        run_training(
            mount,
            pin,
            rejected_api,
            source_commit="b" * 40,
            kernel="owner/fixture",
            kernel_version=999999,
            epochs=5,
            device="cpu",
        )
    assert not rejected_api.exists()

    rejected_cli = tmp_path / "rejected-cli"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kaggle_train",
            "--release",
            str(mount),
            "--pin",
            str(pin),
            "--output",
            str(rejected_cli),
            "--source-commit",
            "b" * 40,
            "--kernel",
            "owner/fixture",
            "--kernel-version",
            "999999",
            "--epochs",
            "5",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code != 0
    assert "--kernel-version" in capsys.readouterr().err
    assert not rejected_cli.exists()

    local_output = tmp_path / "local-run"
    run_training(
        mount,
        pin,
        local_output,
        source_commit="b" * 40,
        kernel="owner/fixture",
        epochs=5,
        device="cpu",
    )
    run = json.loads((local_output / "epoch-005" / "run.json").read_bytes())
    summary = json.loads((local_output / "training-summary.json").read_bytes())
    assert run["purpose"] == "train_validation"
    assert run["kaggle"] == {"kernel": "owner/fixture", "kernel_version": None}
    assert summary["kaggle"] == {"kernel": "owner/fixture", "kernel_version": None}
