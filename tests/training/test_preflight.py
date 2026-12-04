"""These checks verify staged data and configuration without importing the trainer."""

import json
import sys
from math import erf, sqrt
from pathlib import Path

import pytest
from validation_fixtures import write_synthetic_calibration

from finmath.data_release import sha256_file, verify_release
from finmath.kaggle_package import stage_release
from finmath.training.preflight import (
    BATCH_SIZE,
    SEED,
    preflight_training_release,
    validate_runtime_pins,
    validate_training_config,
)
from finmath.training.replay import COMMISSION_GRID, RISK_AVERSION
from finmath.training_input import load_training_release

np = pytest.importorskip("numpy")

CANDIDATE = {
    "seed": SEED,
    "width": 32,
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": BATCH_SIZE,
    "risk_aversion": RISK_AVERSION,
    "commissions": COMMISSION_GRID,
}


def _stage_pinned_release(
    tmp_path: Path,
    *,
    train_count: int = 10_000,
    validation_count: int = 50,
    horizon: int = 20,
    days: int = 252,
    annual_funding_rate: float = 0.0,
    non_atm_split: str | None = None,
    fixture_only: bool = False,
) -> tuple[Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    config_fixture = (
        Path(__file__).resolve().parents[2]
        / "crates/market-sim/tests/fixtures/simulation-config.json"
    )
    config = json.loads(config_fixture.read_bytes())
    config["call"]["maturity_days"] = horizon
    config["trading_days_per_year"] = days
    config["annual_funding_rate"] = annual_funding_rate
    scenario = source / "simulation-config.json"
    scenario.write_text(json.dumps(config))
    if fixture_only:
        (source / "calibration.json").write_text('{"status":"uncalibrated_fixture"}')
    else:
        write_synthetic_calibration(scenario)
    (source / "DATA_CARD.md").write_text("# Synthetic checks\n")
    for split, first, count in (
        ("train", 20_000, train_count),
        ("validation", 30_000, validation_count),
    ):
        seeds = range(first, first + count)
        (source / f"{split}-seeds.json").write_text(json.dumps(list(map(str, seeds))))
        spot = np.full((count, horizon + 1), 1_000_000, dtype=np.float64)
        spot[:, 0] += np.arange(count)
        strike = spot[:, 0].copy()
        if split == non_atm_split:
            strike[2:4] += 0.01
        np.savez(
            source / f"{split}-paths.npz",
            episode_seed=np.asarray(seeds, dtype=np.uint64),
            spot=spot,
            vol_observed=np.full_like(spot, 0.2),
            strike=strike,
        )
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        '{"seed_ranges_inclusive":{"train":[20000,29999],"validation":[30000,30049]}}'
    )
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n")
    mount, pin = tmp_path / "mounted", tmp_path / "external-pin.json"
    payload = stage_release(
        source,
        mount,
        dataset="owner/fixture",
        title="Synthetic release verification fixture",
        mode="exogenous_pretrain",
        fixture=fixture_only,
        created_at="2026-11-27T21:00:00Z",
        commit="a" * 40,
        lockfile=lockfile,
        protocol=protocol,
        pin_output=pin,
    )
    (mount / "dataset-metadata.json").unlink()
    pin.write_text(json.dumps(payload | {"dataset_version": 1, "local_path": str(mount)}))
    return mount, pin


@pytest.fixture
def fixture_only() -> bool:
    return False


@pytest.fixture
def pinned_release(tmp_path: Path, fixture_only: bool) -> tuple[Path, Path]:
    return _stage_pinned_release(tmp_path, fixture_only=fixture_only)


def test_preflight_validates_full_release_and_issue_premiums_without_torch(
    pinned_release: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    mount, pin = pinned_release
    result = preflight_training_release(
        mount, pin, expected_dataset="owner/fixture", expected_version=1
    )
    assert len(result.data.train.episode_seed) == len(result.train_premiums) == 10_000
    assert len(result.data.validation.episode_seed) == len(result.validation_premiums) == 50
    assert result.pin == {
        name: value for name, value in json.loads(pin.read_bytes()).items() if name != "local_path"
    }
    expected_atm_fraction = erf(0.2 * sqrt(20 / (252 * 8)))
    assert result.train_premiums[0] == pytest.approx(1_000_000 * expected_atm_fraction, abs=5e-10)
    assert result.validation_premiums[-1] == pytest.approx(
        1_000_049 * expected_atm_fraction, abs=5e-10
    )


@pytest.mark.parametrize("fixture_only", [True])
def test_research_preflight_rejects_complete_fixture_release(
    pinned_release: tuple[Path, Path],
) -> None:
    mount, pin = pinned_release
    assert json.loads((mount / "manifest.json").read_bytes())["fixture_only"] is True
    fixture_data = load_training_release(mount, pin)
    assert len(fixture_data.train.episode_seed) == 10_000
    assert len(fixture_data.validation.episode_seed) == 50
    with pytest.raises(ValueError, match="fixture_only"):
        preflight_training_release(mount, pin)


@pytest.mark.parametrize(
    ("filename", "replacement", "message"),
    [
        ("calibration.json", '{"status":"synthetic"}', "selection and holdout reports"),
        ("simulation-config.json", None, "selected_config_sha256 differs"),
    ],
)
def test_research_preflight_checks_calibration_after_repinning(
    pinned_release, filename, replacement, message
):
    mount, pin = pinned_release
    changed = mount / filename
    changed.write_text(replacement if replacement is not None else changed.read_text() + "\n")
    manifest = mount / "manifest.json"
    payload = json.loads(manifest.read_bytes())
    for entry in payload["files"]:
        if entry["path"] == filename:
            entry.update(size_bytes=changed.stat().st_size, sha256=sha256_file(changed))
    manifest.write_text(json.dumps(payload))
    pin.write_text(
        json.dumps(json.loads(pin.read_bytes()) | {"manifest_sha256": sha256_file(manifest)})
    )

    verify_release(mount, pin)
    with pytest.raises(ValueError, match=message):
        verify_release(mount, pin, allow_fixture=False)
    with pytest.raises(ValueError, match=message):
        preflight_training_release(mount, pin)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"train_count": 9_999}, "all 10000 seeds"),
        ({"validation_count": 49}, "all 50 seeds"),
        ({"horizon": 19}, "20-day episode"),
        ({"days": 365}, "252 days/year"),
    ],
)
def test_incomplete_or_incompatible_release_rejected(
    tmp_path: Path, config: dict, message: str
) -> None:
    release, pin = _stage_pinned_release(tmp_path, **config)
    with pytest.raises(ValueError, match=message):
        preflight_training_release(release, pin)


@pytest.mark.parametrize(("split", "first_seed"), [("train", 20_002), ("validation", 30_002)])
def test_preflight_rejects_non_atm_issuance(tmp_path: Path, split: str, first_seed: int) -> None:
    release, pin = _stage_pinned_release(tmp_path, non_atm_split=split)
    with pytest.raises(ValueError, match=rf"{split}: seed {first_seed}.*strike.*opening spot"):
        preflight_training_release(release, pin)


@pytest.mark.parametrize("rate", [0.06, -1e-12])
def test_preflight_rejects_nonzero_funding(tmp_path: Path, rate: float) -> None:
    release, pin = _stage_pinned_release(tmp_path, annual_funding_rate=rate)
    with pytest.raises(ValueError, match="annual_funding_rate.*zero"):
        preflight_training_release(release, pin)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"dataset_version": None}, "positive integer"),
        ({"dataset_version": True}, "positive integer"),
        ({"dataset_version": 2}, "configured dataset version"),
        ({"dataset": "owner/unrelated"}, "configured dataset"),
        ({"manifest_sha256": "0" * 64}, "manifest SHA256 differs"),
        ({"generator_commit": "0" * 40}, "generator_commit differs"),
    ],
)
def test_preflight_rejects_mismatched_pin(
    pinned_release: tuple[Path, Path], update: dict, message: str
) -> None:
    mount, pin = pinned_release
    pin.write_text(json.dumps(json.loads(pin.read_bytes()) | update))
    with pytest.raises(ValueError, match=message):
        preflight_training_release(mount, pin, expected_dataset="owner/fixture", expected_version=1)


def test_preflight_rejects_modified_paths(pinned_release: tuple[Path, Path]) -> None:
    mount, pin = pinned_release
    path = mount / "validation-paths.npz"
    with path.open("ab") as file:
        file.write(b"bytes not covered by the pin")
    with pytest.raises(ValueError, match="validation-paths.npz: size or SHA256"):
        preflight_training_release(mount, pin)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 40_001),
        ("width", 16),
        ("learning_rate", 0.1),
        ("epochs", 1),
        ("batch_size", 128),
        ("risk_aversion", 1),
        ("commissions", (0.0,)),
    ],
)
def test_protocol_config_rejects_other_candidates(field: str, value: object) -> None:
    validate_training_config(**CANDIDATE)
    with pytest.raises(ValueError, match=field.replace("learning_rate", "learning rate")):
        validate_training_config(**(CANDIDATE | {field: value}))


@pytest.mark.parametrize(
    ("field", "value", "name"),
    [
        ("python", "3.11.9", "Python"),
        ("pytorch", "2.11.*", "PyTorch"),
        ("numpy", "2.1", "NumPy"),
        ("cuda", None, "CUDA"),
    ],
)
def test_gpu_requires_exact_supported_runtime_pins(
    field: str, value: str | None, name: str
) -> None:
    versions = {"python": "3.12.12", "pytorch": "2.11.0+cu130", "numpy": "2.1.3", "cuda": "13.0"}
    validate_runtime_pins(**versions, require_cuda=True)
    with pytest.raises(ValueError, match=name):
        validate_runtime_pins(**(versions | {field: value}), require_cuda=True)
