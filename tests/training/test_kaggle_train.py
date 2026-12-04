"""Runtime compatibility and static-checkpoint replay checks without training."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from finmath.data_release import ReplayPaths
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.training.replay import (
    COMMISSION_GRID,
    ReplayConfig,
    ReplayEpisode,
    entropic_risk,
    replay_episode,
)

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from finmath.training.core import (  # noqa: E402
    HedgePolicy,
    normalized_pnl,
    risk_by_commission,
)
from finmath.training.kaggle_train import _batch, _runtime, run_training  # noqa: E402

RUNTIME_PINS = {
    "expected_python": "3.13.16",
    "expected_torch": "2.11.0+cu130",
    "expected_numpy": "2.1.3",
    "expected_cuda": "13.0",
}


def test_cuda_runtime_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA was requested but is unavailable"):
        _runtime("cuda", **RUNTIME_PINS)


@pytest.fixture
def compatible_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _target: "Synthetic GPU")
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(np, "__version__", "2.1.3")
    monkeypatch.setattr("platform.python_version", lambda: "3.13.16")


def test_cuda_runtime_records_pinned_versions(compatible_gpu: None) -> None:
    device, runtime = _runtime("cuda", **RUNTIME_PINS)
    versions = {"python": "3.13.16", "pytorch": "2.11.0+cu130", "numpy": "2.1.3", "cuda": "13.0"}
    assert device.type == "cuda"
    assert runtime == versions | {
        "device": "cuda",
        "device_name": "Synthetic GPU",
        "expected": versions,
    }


@pytest.mark.parametrize(
    ("field", "value", "name"),
    [
        ("expected_python", "3.12.14", "python"),
        ("expected_torch", "2.11.0", "pytorch"),
        ("expected_numpy", "2.5.5", "numpy"),
        ("expected_cuda", "12.8", "cuda"),
    ],
)
def test_cuda_runtime_rejects_mismatched_versions(
    compatible_gpu: None, field: str, value: str, name: str
) -> None:
    with pytest.raises(ValueError, match=rf"runtime {name} mismatch"):
        _runtime("cuda", **(RUNTIME_PINS | {field: value}))


def test_runtime_mismatch_precedes_release_and_optimizer(
    compatible_gpu: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("runtime mismatch must stop before release preflight and optimizer")

    monkeypatch.setattr("finmath.training.kaggle_train.preflight_training_release", unexpected_call)
    monkeypatch.setattr(torch.optim, "Adam", unexpected_call)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="runtime numpy mismatch"):
        run_training(
            tmp_path / "release",
            tmp_path / "pin.json",
            output,
            source_commit="a" * 40,
            kernel="test/runtime-mismatch",
            device="cuda",
            **(RUNTIME_PINS | {"expected_numpy": "2.5.5"}),
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "dtype",
    [np.dtype(np.float64), np.dtype(np.float64).newbyteorder("S")],
    ids=["native", "swapped"],
)
def test_static_torch_replay_matches_scalar_accounting_and_risk(dtype: np.dtype) -> None:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "crates/market-sim/tests/fixtures/checkpoint-order-parity.json"
    )
    static_model = json.loads(fixture.read_bytes())["cases"][1]["model"]
    checkpoint = MlpCheckpoint.loads(static_model)
    paths = ReplayPaths(
        episode_seed=np.asarray([30000, 30001], dtype=np.uint64),
        spot=np.asarray([[100, 103, 99, 98], [100, 97, 104, 106]], dtype=dtype),
        vol_observed=np.asarray([[0.2, 0.3, 0.1, 0.0], [0.35, 0.25, 0.15, 0.0]], dtype=dtype),
        strike=np.asarray([100, 101], dtype=dtype),
    )
    premiums = (1.5, 1.1)
    terms = ReplayConfig(
        commission=0,
        size_shares=10,
        max_order_shares=2,
        max_position_shares=8,
        annual_funding_rate=0.02,
    )
    commission_tensor = torch.tensor(COMMISSION_GRID, dtype=torch.float64)
    fill_fractions = [0.0, 0.5, 1.0]
    batch = _batch(paths, premiums, torch.device("cpu"))
    with torch.inference_mode():
        model = HedgePolicy(batch, terms, commission_tensor, width=len(checkpoint.layers[0].bias))
        for key in ("mean", "scale"):
            getattr(model, key).copy_(torch.tensor(getattr(checkpoint, key), dtype=torch.float64))
        for layer, static in zip(model.layers, checkpoint.layers, strict=True):
            layer.weight.copy_(torch.tensor(static.weights, dtype=torch.float64))
            layer.bias.copy_(torch.tensor(static.bias, dtype=torch.float64))
        assert MlpCheckpoint.loads(json.dumps(model.checkpoint())) == checkpoint
        tensor_pnl = normalized_pnl(
            model,
            batch,
            terms,
            commission_tensor,
            fill_fractions=torch.tensor(fill_fractions, dtype=torch.float64),
            opening_cash=-20,
            opening_position=2,
        )

    scalar = {}
    for commission in COMMISSION_GRID:
        episodes = (
            ReplayEpisode(tuple(spot), tuple(vol), strike, premium)
            for spot, vol, strike, premium in zip(
                paths.spot.tolist(),
                paths.vol_observed.tolist(),
                paths.strike.tolist(),
                premiums,
                strict=True,
            )
        )
        scalar[commission] = [
            replay_episode(
                episode,
                replace(terms, commission=commission),
                lambda row: checkpoint.target_fractions([row])[0],
                opening_cash=-20,
                opening_position=2,
                fill_fractions=fill_fractions,
            ).normalized_pnl
            for episode in episodes
        ]
    torch.testing.assert_close(
        tensor_pnl, torch.tensor(list(scalar.values()), dtype=torch.float64), atol=1e-12, rtol=0
    )
    assert float(risk_by_commission(tensor_pnl).mean()) == pytest.approx(
        entropic_risk(scalar), abs=1e-12, rel=0
    )


def test_production_training_can_import_without_the_synthetic_fixture(monkeypatch):
    import importlib
    import sys

    from finmath.training import kaggle_train

    with monkeypatch.context() as blocked:
        blocked.setitem(sys.modules, "finmath.training.mlp_fixture", None)
        importlib.reload(kaggle_train)
    from finmath.training import mlp_fixture

    assert kaggle_train.fit_batch is mlp_fixture.fit_batch
    assert kaggle_train.normalized_pnl is mlp_fixture.normalized_pnl
    assert kaggle_train.fit_batch.__module__ != mlp_fixture.__name__
