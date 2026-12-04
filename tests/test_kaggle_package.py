# AI assistance: OpenAI ChatGPT. All input files are synthetic fixtures.
import json
import sys
from pathlib import Path

import pytest

from finmath.data_release import sha256_file, verify_release
from finmath.kaggle_package import stage_release
from finmath.training_input import load_training_release, main


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, dict]:
    source = tmp_path / "source"
    source.mkdir()
    files = {
        "calibration.json": '{"status":"uncalibrated_fixture"}',
        "simulation-config.json": '{"schema_version":1}',
        "train-seeds.json": '["20000","20001"]',
        "validation-seeds.json": '["30000"]',
        "DATA_CARD.md": "# Synthetic fixture\n",
    }
    for name, text in files.items():
        (source / name).write_text(text)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        '{"seed_ranges_inclusive":{"train":[20000,29999],"validation":[30000,30049]}}'
    )
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("version = 1\n")
    return source, {
        "dataset": "owner/fixture-v1",
        "title": "Synthetic fixture",
        "mode": "interactive_seeded",
        "created_at": "2026-11-27T21:00:00Z",
        "commit": "a" * 40,
        "lockfile": lockfile,
        "protocol": protocol,
    }


def test_reproducible_package_and_external_pin(tmp_path: Path, inputs: tuple[Path, dict]) -> None:
    source, args = inputs
    output = tmp_path / "upload"
    pin = stage_release(source, output, **args)
    repeated = tmp_path / "repeated"
    assert stage_release(source, repeated, **args) == pin
    assert all(
        (repeated / file.name).read_bytes() == file.read_bytes() for file in output.iterdir()
    )
    assert not (output / "artifact-pin.json").exists()
    metadata = json.loads((output / "dataset-metadata.json").read_text())
    assert metadata["id"] == "owner/fixture-v1"
    assert metadata["licenses"] == [{"name": "copyright-authors"}]
    external_pin = tmp_path / "artifact-pin.json"
    external_pin.write_text(json.dumps(pin))
    (output / "dataset-metadata.json").unlink()  # Kaggle does not distribute upload metadata.
    verify_release(output, external_pin)


@pytest.mark.parametrize("extra", ["sp500.csv", "final-test-seeds.json", "kaggle.json"])
def test_rejects_unexpected_files(tmp_path: Path, inputs: tuple[Path, dict], extra: str) -> None:
    source, args = inputs
    (source / extra).write_text("not part of the package")
    output = tmp_path / "upload"
    with pytest.raises(ValueError, match="exactly the regular payload files"):
        stage_release(source, output, **args)
    assert not output.exists()


def test_rejects_seeds_from_a_different_split(tmp_path: Path, inputs: tuple[Path, dict]) -> None:
    source, args = inputs
    (source / "validation-seeds.json").write_text('["20000"]')
    output = tmp_path / "upload"
    with pytest.raises(ValueError, match="validation: seed outside"):
        stage_release(source, output, **args)
    assert not output.exists()


def test_rejects_placeholders_and_preserves_existing_release(
    tmp_path: Path, inputs: tuple[Path, dict]
) -> None:
    source, args = inputs
    output = tmp_path / "upload"
    stage_release(source, output, **args)
    saved = (output / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        stage_release(source, output, **args)
    assert (output / "manifest.json").read_bytes() == saved

    (source / "DATA_CARD.md").write_text("REPLACE_WITH_PROVENANCE")
    with pytest.raises(ValueError, match="template placeholder"):
        stage_release(source, tmp_path / "new-release", **args)


def test_failed_repeat_preserves_the_external_pin(
    tmp_path: Path, inputs: tuple[Path, dict]
) -> None:
    source, args = inputs
    output = tmp_path / "upload"
    pin_path = tmp_path / "external.json"
    pin = stage_release(source, output, pin_output=pin_path, **args)
    assert json.loads(pin_path.read_text()) == pin
    saved = pin_path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        stage_release(source, output, pin_output=pin_path, **args)
    assert pin_path.read_bytes() == saved


def test_pin_publication_failure_allows_retry(tmp_path: Path, inputs: tuple[Path, dict]) -> None:
    source, args = inputs
    output = tmp_path / "upload"
    pin_path = tmp_path / "external.json"
    pin_path.mkdir()
    with pytest.raises(OSError):
        stage_release(source, output, pin_output=pin_path, **args)
    assert pin_path.is_dir()
    assert not output.exists()
    pin_path.rmdir()
    stage_release(source, output, pin_output=pin_path, **args)
    assert pin_path.is_file()


def save_paths(
    path: Path, seeds, *, dtype="uint64", horizon: int = 2, price: float = 100, strike: float = 100
) -> None:
    np = pytest.importorskip("numpy")
    np.savez(
        path,
        episode_seed=np.asarray(seeds, dtype=dtype),
        spot=np.full((len(seeds), horizon + 1), price, dtype=np.float64),
        vol_observed=np.full((len(seeds), horizon + 1), 0.2, dtype=np.float64),
        strike=np.full(len(seeds), strike, dtype=np.float64),
    )


def test_exogenous_checks_seed_order_before_publishing(
    tmp_path: Path, inputs: tuple[Path, dict]
) -> None:
    source, args = inputs
    args.update(mode="exogenous_pretrain", fixture=True)
    train, validation = (source / f"{name}-paths.npz" for name in ("train", "validation"))
    save_paths(validation, [30000])
    output = tmp_path / "upload"
    pin = tmp_path / "external.json"
    for seeds in ([20001, 20000], [20000, 2**64 - 1], [30000]):
        save_paths(train, seeds)
        with pytest.raises(ValueError, match="train-paths.npz: episode_seed differs"):
            stage_release(source, output, pin_output=pin, **args)
        assert not output.exists()
        assert not pin.exists()

    save_paths(train, [20000, 20001], dtype="int64")
    with pytest.raises(ValueError, match="dtype uint64"):
        stage_release(source, output, pin_output=pin, **args)
    save_paths(train, [20000, 20001], price=float("nan"))
    with pytest.raises(ValueError, match="finite float64 arrays"):
        stage_release(source, output, pin_output=pin, **args)
    save_paths(train, [20000, 20001], horizon=3)
    with pytest.raises(ValueError, match="episode horizons differ"):
        stage_release(source, output, pin_output=pin, **args)

    save_paths(train, [20000, 20001])
    stage_release(source, output, pin_output=pin, **args)
    (output / "dataset-metadata.json").unlink()
    verify_release(output, pin)


@pytest.mark.parametrize("target", ["lockfile", "protocol", "payload", "symlink", "hardlink"])
def test_pin_output_cannot_replace_inputs(
    tmp_path: Path, inputs: tuple[Path, dict], target: str
) -> None:
    source, args = inputs
    payload = source / "train-seeds.json"
    lockfile = args["lockfile"]
    protocol = args["protocol"]
    if target in {"symlink", "hardlink"}:
        pin = tmp_path / "alias.json"
        if target == "symlink":
            pin.symlink_to(protocol)
        else:
            pin.hardlink_to(lockfile)
    else:
        pin = {"lockfile": lockfile, "protocol": protocol, "payload": payload}[target]
    original = {path: path.read_bytes() for path in (pin, payload, lockfile, protocol)}
    destination = tmp_path / "new-parent" / "upload"
    with pytest.raises(ValueError, match="separate from the release inputs"):
        stage_release(source, destination, pin_output=pin, **args)
    assert not destination.parent.exists()
    assert all(path.read_bytes() == contents for path, contents in original.items())


@pytest.fixture
def replay_inputs(inputs: tuple[Path, dict]) -> tuple[Path, dict]:
    source, args = inputs
    config_fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/market-sim/tests/fixtures/simulation-config.json"
    )
    config = json.loads(config_fixture.read_bytes())
    config["call"]["maturity_days"] = 2
    config["instrument"]["lot_size_micros"] = 250_000
    (source / "simulation-config.json").write_text(json.dumps(config))
    args.update(mode="exogenous_pretrain", fixture=True)
    save_paths(source / "train-paths.npz", [20000, 20001])
    save_paths(source / "validation-paths.npz", [30000], price=105)
    return source, args


def mount_release(tmp_path: Path, inputs: tuple[Path, dict]) -> tuple[Path, Path]:
    source, args = inputs
    mount, pin = tmp_path / "mounted", tmp_path / "external.json"
    stage_release(source, mount, pin_output=pin, **args)
    (mount / "dataset-metadata.json").unlink()
    return mount, pin


def repin_manifest(mount: Path, pin: Path, manifest: dict) -> None:
    manifest_path = mount / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    external = json.loads(pin.read_bytes())
    external["manifest_sha256"] = sha256_file(manifest_path)
    pin.write_text(json.dumps(external), encoding="utf-8")


@pytest.mark.parametrize("release_inputs", ["inputs", "replay_inputs"])
@pytest.mark.parametrize(
    "filename,contents,error",
    [
        ("calibration.json", "null", "populated JSON object"),
        ("simulation-config.json", "[]", "populated JSON object"),
        ("calibration.json", "{}", "populated JSON object"),
        ("simulation-config.json", '{"value":"REPLACE_WITH_VALUE"}', "template placeholder"),
        ("DATA_CARD.md", "  \n", "empty content"),
        ("DATA_CARD.md", "# REPLACE_WITH_PROVENANCE", "template placeholder"),
    ],
)
def test_rejects_rehashed_unusable_payload(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    release_inputs: str,
    filename: str,
    contents: str,
    error: str,
) -> None:
    inputs = request.getfixturevalue(release_inputs)
    mount, pin = mount_release(tmp_path, inputs)
    path = mount / filename
    path.write_text(contents, encoding="utf-8")
    manifest = json.loads((mount / "manifest.json").read_bytes())
    entry = next(entry for entry in manifest["files"] if entry["path"] == filename)
    entry.update(size_bytes=path.stat().st_size, sha256=sha256_file(path))
    repin_manifest(mount, pin, manifest)

    with pytest.raises(ValueError, match=rf"{filename}: .*{error}"):
        verify_release(mount, pin)


@pytest.mark.parametrize(
    "field,value",
    [
        ("uv_lock_sha256", None),
        ("uv_lock_sha256", "z" * 64),
        ("created_at_utc", None),
        ("created_at_utc", "2026-11-27T21:00:00+01:00"),
        ("created_at_utc", "not-a-date"),
        ("generation_mode", "unknown"),
        ("generator_commit", "short"),
        ("release_id", ""),
    ],
)
def test_rejects_repinned_invalid_provenance(
    tmp_path: Path, inputs: tuple[Path, dict], field: str, value: str | None
) -> None:
    mount, pin = mount_release(tmp_path, inputs)
    manifest = json.loads((mount / "manifest.json").read_bytes())
    if value is None:
        del manifest[field]
    else:
        manifest[field] = value
    if field in {"generator_commit", "release_id"}:
        external = json.loads(pin.read_bytes())
        pin.write_text(json.dumps({**external, field: value}), encoding="utf-8")
    repin_manifest(mount, pin, manifest)

    with pytest.raises(ValueError, match=field):
        verify_release(mount, pin)


@pytest.mark.parametrize(
    "field,error",
    [
        ("schema_version", "schema v1"),
        ("size_bytes", "size or SHA256"),
        ("episode_count", "validation: seed count"),
    ],
)
def test_manifest_requires_integer_counts_and_version(
    tmp_path: Path, inputs: tuple[Path, dict], field: str, error: str
) -> None:
    mount, pin = mount_release(tmp_path, inputs)
    manifest = json.loads((mount / "manifest.json").read_bytes())
    if field == "schema_version":
        manifest[field] = True
    elif field == "size_bytes":
        entry = manifest["files"][0]
        entry[field] = float(entry[field])
    else:
        manifest["splits"]["validation"][field] = True
    repin_manifest(mount, pin, manifest)
    with pytest.raises(ValueError, match=error):
        verify_release(mount, pin)


def test_training_preflight_hands_off_verified_paths_and_financial_terms(
    tmp_path: Path,
    replay_inputs: tuple[Path, dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    mount, pin = mount_release(tmp_path, replay_inputs)
    release = load_training_release(mount, pin)
    assert release.train.episode_seed.tolist() == [20000, 20001]
    assert release.validation.episode_seed.tolist() == [30000]
    assert release.train.spot.shape == (2, 3)
    assert release.validation.spot.tolist() == [[105, 105, 105]]
    assert release.train.vol_observed[0].tolist() == [0.2, 0.2, 0.2]
    assert release.train.strike.tolist() == [100, 100]
    assert release.replay_config == {
        "commission": 0.001,
        "days_per_year": 252,
        "annual_funding_rate": 0.0,
        "size_shares": 1,
        "max_order_shares": 25.0,
        "max_position_shares": 250.0,
    }
    assert release.instrument == {
        "cash_decimal_places": 2,
        "tick_value_per_share": 1,
        "lot_size_micros": 250_000,
    }
    monkeypatch.setattr(sys, "argv", ["training_input", str(mount), str(pin)])
    main()
    assert "train=2, validation=1, horizon=2" in capsys.readouterr().out


def test_training_preflight_rejects_changed_pin_and_payload(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    mount, pin = mount_release(tmp_path, replay_inputs)
    saved_pin = pin.read_bytes()
    pin.write_text(json.dumps({**json.loads(saved_pin), "manifest_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="manifest SHA256"):
        load_training_release(mount, pin)

    pin.write_bytes(saved_pin)
    save_paths(mount / "train-paths.npz", [20000, 20001], price=1)
    with pytest.raises(ValueError, match="train-paths.npz: size or SHA256"):
        load_training_release(mount, pin)


@pytest.mark.parametrize(
    "split,seeds",
    [
        ("train", [19_999, 20_000]),
        ("train", [30_001, 30_002]),
        ("validation", [29_999, 30_000]),
        ("validation", [30_049, 30_050]),
    ],
)
def test_training_preflight_rejects_seeds_outside_protocol_ranges(
    tmp_path: Path, replay_inputs: tuple[Path, dict], split: str, seeds: list[int]
) -> None:
    source, args = replay_inputs
    protocol = json.loads(args["protocol"].read_text())
    protocol["seed_ranges_inclusive"][split] = [min(seeds), max(seeds)]
    args["protocol"].write_text(json.dumps(protocol))
    (source / f"{split}-seeds.json").write_text(json.dumps(list(map(str, seeds))))
    save_paths(source / f"{split}-paths.npz", seeds)
    mount, pin = mount_release(tmp_path, replay_inputs)
    verify_release(mount, pin)
    with pytest.raises(ValueError, match=rf"{split}: seed outside protocol range"):
        load_training_release(mount, pin)


def test_training_preflight_accepts_inclusive_seed_bounds(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    for split, seeds in (("train", [20_000, 29_999]), ("validation", [30_000, 30_049])):
        (source / f"{split}-seeds.json").write_text(json.dumps(list(map(str, seeds))))
        save_paths(source / f"{split}-paths.npz", seeds)
    mount, pin = mount_release(tmp_path, replay_inputs)
    release = load_training_release(mount, pin)
    assert release.train.episode_seed.tolist() == [20_000, 29_999]
    assert release.validation.episode_seed.tolist() == [30_000, 30_049]


def test_training_preflight_rejects_pinned_config_horizon_mismatch(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    for split, seeds in (("train", [20000, 20001]), ("validation", [30000])):
        save_paths(source / f"{split}-paths.npz", seeds, horizon=3)
    mount, pin = mount_release(tmp_path, replay_inputs)
    with pytest.raises(ValueError, match="maturity_days differs"):
        load_training_release(mount, pin)


def test_training_preflight_rejects_interactive_mode(tmp_path: Path, inputs: tuple[Path, dict]):
    mount, pin = mount_release(tmp_path, inputs)
    with pytest.raises(ValueError, match="requires an exogenous_pretrain release"):
        load_training_release(mount, pin)


@pytest.mark.parametrize("split,seeds", [("train", [20000, 20001]), ("validation", [30000])])
def test_training_preflight_rejects_off_grid_path(
    tmp_path: Path, replay_inputs: tuple[Path, dict], split: str, seeds: list[int]
) -> None:
    source, _ = replay_inputs
    save_paths(source / f"{split}-paths.npz", seeds, price=100.005)
    mount, pin = mount_release(tmp_path, replay_inputs)
    with pytest.raises(
        ValueError, match=rf"{split}-paths.npz: spot must be on the configured tick"
    ):
        load_training_release(mount, pin)


def test_training_preflight_accepts_fine_grid_float_rounding_from_packer(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["instrument"]["cash_decimal_places"] = 7
    config["instrument"]["tick_value_per_share"] = 1
    config_path.write_text(json.dumps(config))
    fine_price = 1_000_000_002 * 1e-7
    save_paths(source / "train-paths.npz", [20000, 20001], price=fine_price, strike=fine_price)
    mount, pin = mount_release(tmp_path, replay_inputs)
    release = load_training_release(mount, pin)
    assert release.instrument["cash_decimal_places"] == 7
    assert release.instrument["tick_value_per_share"] == 1
    np = pytest.importorskip("numpy")
    assert np.array_equal(release.train.spot, np.full((2, 3), fine_price, dtype=np.float64))
    assert np.array_equal(release.train.strike, np.full(2, fine_price, dtype=np.float64))


def test_training_preflight_rejects_half_tick_on_fine_grid(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["instrument"]["cash_decimal_places"] = 7
    config["instrument"]["tick_value_per_share"] = 1
    config_path.write_text(json.dumps(config))
    save_paths(source / "train-paths.npz", [20000, 20001], price=1_000_000_002.5 * 1e-7)
    mount, pin = mount_release(tmp_path, replay_inputs)
    with pytest.raises(ValueError, match=r"train-paths\.npz: spot must be on the configured tick"):
        load_training_release(mount, pin)


def test_training_preflight_accepts_adjacent_tick_on_nanotick_grid(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["instrument"]["cash_decimal_places"] = 9
    config["instrument"]["tick_value_per_share"] = 1
    config_path.write_text(json.dumps(config))
    price = 4_200_000_000_000_001 * 1e-9
    save_paths(source / "train-paths.npz", [20000, 20001], price=price, strike=price)
    mount, pin = mount_release(tmp_path, replay_inputs)
    release = load_training_release(mount, pin)
    assert release.instrument["cash_decimal_places"] == 9
    assert release.instrument["tick_value_per_share"] == 1
    np = pytest.importorskip("numpy")
    assert np.array_equal(release.train.spot, np.full((2, 3), price, dtype=np.float64))
    assert np.array_equal(release.train.strike, np.full(2, price, dtype=np.float64))


def test_training_preflight_rejects_half_tick_on_nanotick_grid(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["instrument"]["cash_decimal_places"] = 9
    config["instrument"]["tick_value_per_share"] = 1
    config_path.write_text(json.dumps(config))
    save_paths(source / "train-paths.npz", [20000, 20001], price=(1_000_000_000_000 + 0.5) * 1e-9)
    mount, pin = mount_release(tmp_path, replay_inputs)
    with pytest.raises(ValueError, match=r"train-paths\.npz: spot must be on the configured tick"):
        load_training_release(mount, pin)


@pytest.mark.parametrize(
    "days_per_year,annual_funding_rate",
    [(1, -0.9999999996), (252, -251.9999999996)],
)
def test_training_preflight_rejects_nonpositive_quantized_daily_funding_factor(
    tmp_path: Path,
    replay_inputs: tuple[Path, dict],
    days_per_year: int,
    annual_funding_rate: float,
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["trading_days_per_year"] = days_per_year
    config["annual_funding_rate"] = annual_funding_rate
    config_path.write_text(json.dumps(config))
    mount, pin = mount_release(tmp_path, replay_inputs)
    with pytest.raises(ValueError, match="daily funding factor"):
        load_training_release(mount, pin)


def test_training_preflight_accepts_positive_quantized_daily_funding_factor(
    tmp_path: Path, replay_inputs: tuple[Path, dict]
) -> None:
    source, _ = replay_inputs
    config_path = source / "simulation-config.json"
    config = json.loads(config_path.read_text())
    config["trading_days_per_year"] = 1
    config["annual_funding_rate"] = -0.9999999994
    config_path.write_text(json.dumps(config))
    mount, pin = mount_release(tmp_path, replay_inputs)
    release = load_training_release(mount, pin)
    assert release.replay_config["days_per_year"] == 1
    assert release.replay_config["annual_funding_rate"] == -0.9999999994


@pytest.mark.parametrize("filename", ["calibration.json", "simulation-config.json"])
@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_nonfinite_payload_json_preserves_existing_pin(
    tmp_path: Path, inputs: tuple[Path, dict], filename: str, number: str
) -> None:
    source, args = inputs
    pin = tmp_path / "external.json"
    stage_release(source, tmp_path / "previous", pin_output=pin, **args)
    previous_pin = pin.read_bytes()
    (source / filename).write_text('{"metadata":{"rate":' + number + "}}", encoding="utf-8")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=rf"{filename}: non-finite JSON number"):
        stage_release(source, output, pin_output=pin, **args)
    assert pin.read_bytes() == previous_pin
    assert not output.exists()
