# AI assistance: OpenAI ChatGPT, 2026-11-28. Pin tampering and inference regression cases.

import hashlib
import io
import json
import math
import platform
import struct
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest

from finmath.freeze_fixture import load_fixture, load_frozen


def _write_json(path, data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def bundle(tmp_path):
    first_layer = [[0.0] * 6 for _ in range(32)]
    first_layer[0][0] = 1.5
    first_layer[0][-1] = 1.0
    second_layer = [[0.0] * 32 for _ in range(32)]
    second_layer[0][0] = 1.0
    output_layer = [[1.0] + [0.0] * 31]
    normalization = {
        "mean": [0.1, 0, 0, 0, 0, 0],
        "scale": [2.0, 1, 1, 1, 1, 0.004],
    }
    checkpoint_hash = _write_json(
        tmp_path / "checkpoint.json",
        {
            "schema_version": 2,
            "normalization": normalization,
            "layers": [
                {"weights": first_layer, "bias": [0.0] * 32},
                {"weights": second_layer, "bias": [0.0] * 32},
                {"weights": output_layer, "bias": [-0.2]},
            ],
        },
    )
    fees = [0, 5, 10, 20, 40]
    manifest = {
        "schema_version": 1,
        "purpose": "synthetic_fixture",
        "source_commit": "a" * 40,
        "final_test_included": False,
        "kaggle": None,
        "fees_bps": fees,
        "normalization_sha256": hashlib.sha256(
            json.dumps(normalization, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "files": {"checkpoint.json": checkpoint_hash},
    }
    records = []
    for fee in fees:
        for log_moneyness in (-0.1, 0.3):
            commission = fee / 10_000
            hidden = math.tanh(0.75 * (log_moneyness - 0.1) + fee / 40)
            reference_fraction = 1 / (1 + math.exp(0.2 - math.tanh(hidden)))
            records.append(
                {
                    "fee_bps": fee,
                    "features": [log_moneyness, 10 / 252, 0.2, 0.3, 1, commission],
                    "target_fraction": reference_fraction,
                }
            )
    payload = {
        "actions.json": {"schema_version": 1, "split": "fixture", "records": records},
        "run.json": {
            "purpose": "synthetic_fixture",
            "seed": 40000,
            "runtime": {
                "python": platform.python_version(),
                "pytorch": None,
                "cuda": None,
                "device": "cpu",
            },
            "config": {
                "width": 32,
                "learning_rate": 0.0003,
                "epochs": 5,
                "commissions": [fee / 10_000 for fee in fees],
            },
            "checkpoint_sha256": checkpoint_hash,
        },
        "selection.json": {
            "schema_version": 1,
            "split": "fixture",
            "status": "selected",
            "criterion": "mean-of-five-per-cost-entropic-risks",
            "model": {
                "training_seed": 40000,
                "width": 32,
                "learning_rate": 0.0003,
                "epoch": 5,
                "risk": 0.001,
                "checkpoint_sha256": checkpoint_hash,
            },
            "band_width_by_fee_bps": dict.fromkeys(map(str, fees), 0.025),
        },
    }
    for name, data in payload.items():
        manifest["files"][name] = _write_json(tmp_path / name, data)
    return tmp_path, manifest


def _load_bundle(bundle):
    directory, manifest = bundle
    pin = _write_json(directory / "manifest.json", manifest)
    return load_fixture(directory, pin)


def test_reproduces_pinned_synthetic_checkpoint(bundle):
    model = _load_bundle(bundle)
    rows = [[0.1, 10 / 252, 0.2, 0.3, 1, commission] for commission in (0.0, 0.004)]
    low, high = model.target_fractions(rows)
    assert 0 < low < high < 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("purpose", "final_evaluation"),
        ("final_test_included", True),
        ("kaggle", {"kernel": "example/test"}),
    ],
)
def test_rejects_non_fixture_bundle(bundle, field, value):
    _, manifest = bundle
    manifest[field] = value
    with pytest.raises(ValueError, match="expected schema v1 synthetic_fixture"):
        _load_bundle(bundle)


def test_needs_external_manifest_pin(bundle):
    directory, manifest = bundle
    _write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest.json: SHA256"):
        load_fixture(directory, "0" * 64)


def test_rejects_modified_payload(bundle):
    directory, _ = bundle
    (directory / "checkpoint.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint.json: SHA256"):
        _load_bundle(bundle)


def test_rejects_modified_normalization_even_with_recomputed_checkpoint_pin(bundle):
    directory, manifest = bundle
    checkpoint = directory / "checkpoint.json"
    data = json.loads(checkpoint.read_bytes())
    data["normalization"]["mean"][0] = 0.5
    manifest["files"]["checkpoint.json"] = _write_json(checkpoint, data)
    with pytest.raises(ValueError, match="normalization SHA256"):
        _load_bundle(bundle)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", {"checkpoint_sha256": "0" * 64}),
        ("split", "validation"),
        ("status", "blocked"),
    ],
)
def test_rejects_incompatible_selection_even_with_recomputed_pin(bundle, field, value):
    directory, manifest = bundle
    report = directory / "selection.json"
    data = json.loads(report.read_bytes())
    data[field] = value
    manifest["files"]["selection.json"] = _write_json(report, data)
    with pytest.raises(ValueError, match="selection must match"):
        _load_bundle(bundle)


@pytest.mark.parametrize(("field", "value"), [("epochs", 10), ("learning_rate", 0.001)])
def test_rejects_run_config_that_differs_from_selected_checkpoint(bundle, field, value):
    directory, manifest = bundle
    path = directory / "run.json"
    run = json.loads(path.read_bytes())
    run["config"][field] = value
    manifest["files"]["run.json"] = _write_json(path, run)
    with pytest.raises(ValueError, match="selection must match"):
        _load_bundle(bundle)


@pytest.mark.parametrize(
    ("modify", "match"),
    [
        (lambda records: records.__delitem__(slice(-2, None)), "all five fee levels"),
        (lambda records: records[0].update(target_fraction=0.9), "reference actions"),
    ],
)
def test_rejects_incomplete_or_incorrect_reference_actions(bundle, modify, match):
    directory, manifest = bundle
    actions = directory / "actions.json"
    data = json.loads(actions.read_bytes())
    modify(data["records"])
    manifest["files"]["actions.json"] = _write_json(actions, data)
    with pytest.raises(ValueError, match=match):
        _load_bundle(bundle)


def _replay_paths(seeds):
    """Encode the four tiny replay arrays without requiring the optional release group."""
    episode_count = len(seeds)
    sample_count = episode_count * 21
    arrays = {
        "episode_seed": ("<u8", "Q", (episode_count,), seeds),
        "spot": ("<f8", "d", (episode_count, 21), [100.0] * sample_count),
        "vol_observed": ("<f8", "d", (episode_count, 21), [0.2] * sample_count),
        "strike": ("<f8", "d", (episode_count,), [100.0] * episode_count),
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, mode="w") as archive:
        for name, (dtype, format_code, shape, values) in arrays.items():
            header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode()
            padding = -(10 + len(header) + 1) % 64
            header += b" " * padding + b"\n"
            archive.writestr(
                f"{name}.npy",
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + struct.pack(f"<{len(values)}{format_code}", *values),
            )
    return buffer.getvalue()


@pytest.fixture
def research_bundle(bundle, tmp_path_factory, request):
    directory, manifest = bundle
    release = tmp_path_factory.mktemp("release")
    generation_mode = getattr(request, "param", "exogenous_pretrain")
    validation_seeds = list(reversed(range(30000, 30050)))
    config_fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/market-sim/tests/fixtures/simulation-config.json"
    )
    payloads = {
        "calibration.json": b"{}",
        "simulation-config.json": config_fixture.read_bytes(),
        "train-seeds.json": b'["20000","20001"]',
        "validation-seeds.json": json.dumps(list(map(str, validation_seeds))).encode(),
        "DATA_CARD.md": b"Synthetic provenance fixture",
    }
    if generation_mode == "exogenous_pretrain":
        payloads["train-paths.npz"] = _replay_paths([20000, 20001])
        payloads["validation-paths.npz"] = _replay_paths(validation_seeds)
    for name, payload in payloads.items():
        (release / name).write_bytes(payload)
    release_manifest = _write_json(
        release / "manifest.json",
        {
            "schema_version": 1,
            "purpose": "train_validation",
            "final_test_included": False,
            "raw_market_data_included": False,
            "release_id": "synthetic-test",
            "generator_commit": "b" * 40,
            "generation_mode": generation_mode,
            "calibration_file": "calibration.json",
            "simulation_config_file": "simulation-config.json",
            "splits": {
                split: {
                    "seeds_file": f"{split}-seeds.json",
                    "episode_count": 2 if split == "train" else len(validation_seeds),
                }
                for split in ("train", "validation")
            },
            "files": [
                {
                    "path": name,
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                for name, payload in payloads.items()
            ],
        },
    )
    manifest.update(
        purpose="research_freeze",
        kaggle={"kernel": "example-user/example-kernel", "kernel_version": 2},
        calibration_sha256=hashlib.sha256(payloads["calibration.json"]).hexdigest(),
    )
    checkpoint_hash = manifest["files"]["checkpoint.json"]
    for name, updates in (
        (
            "run.json",
            {
                "purpose": "train_validation",
                "source_commit": "c" * 40,
                "kaggle": manifest["kaggle"],
                "dataset_manifest_sha256": release_manifest,
                "checkpoint_epoch": 15,
                "train_seeds": ["20000", "20001"],
                "validation_seeds": list(map(str, validation_seeds)),
            },
        ),
        (
            "selection.json",
            {
                "split": "validation",
                "validation_seeds": sorted(validation_seeds),
                "episode_count": len(validation_seeds),
                "blockers": [],
            },
        ),
        ("actions.json", {"split": "validation"}),
    ):
        path = directory / name
        payload = json.loads(path.read_bytes()) | updates
        if name == "run.json":
            payload["runtime"]["pytorch"] = "0.0.0-mock"
            payload["config"]["epochs"] = 100
        if name == "selection.json":
            model = payload["model"]
            model["epoch"] = 15
            fee_keys = [str(fee) for fee in manifest["fees_bps"]]
            candidates = product((32, 64), (0.0003, 0.001), range(5, 101, 5))
            payload["model_candidates"] = [
                dict(
                    model,
                    status="eligible",
                    decision="selected",
                    risk_by_fee_bps=dict.fromkeys(fee_keys, model["risk"]),
                )
                if (width, rate, epoch) == (model["width"], model["learning_rate"], model["epoch"])
                else {
                    "width": width,
                    "learning_rate": rate,
                    "epoch": epoch,
                    "status": "failed",
                }
                for width, rate, epoch in candidates
            ]
            payload["band_candidates_by_fee_bps"] = {
                fee: [
                    {
                        "width": width,
                        "status": "eligible",
                        "risk": 0.001,
                        "risk_by_fee_bps": {fee: 0.001},
                        "decision": "selected",
                    }
                    if width == selected
                    else {"width": width, "status": "failed"}
                    for width in (0.0, 0.01, 0.025, 0.05, 0.10, 0.20)
                ]
                for fee, selected in payload["band_width_by_fee_bps"].items()
            }
        if name == "actions.json":
            for record in payload["records"]:
                record["scenario_id"] = "synthetic-market-window"
        manifest["files"][name] = _write_json(path, payload)

    figure = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
    (directory / "positions-and-trades.svg").write_bytes(figure)
    manifest["files"]["positions-and-trades.svg"] = hashlib.sha256(figure).hexdigest()
    manifest["files"]["dataset-pin.json"] = _write_json(
        directory / "dataset-pin.json",
        {
            "dataset": "example-user/example-dataset",
            "dataset_version": 3,
            "release_id": "synthetic-test",
            "manifest_sha256": release_manifest,
            "generator_commit": "b" * 40,
        },
    )
    manifest["files"]["interactive-validation.json"] = _write_json(
        directory / "interactive-validation.json",
        {
            "schema_version": 1,
            "split": "validation",
            "status": "passed",
            "source_commit": manifest["source_commit"],
            "checkpoint_sha256": checkpoint_hash,
            "scenario_ids": ["synthetic-market-window"],
            "figures": ["positions-and-trades.svg"],
            "limitations": "Mock evidence to exercise the parser.",
        },
    )
    return directory, manifest, release


def _load_research(research_bundle):
    directory, manifest, release = research_bundle
    pin = _write_json(directory / "manifest.json", manifest)
    return load_frozen(directory, pin, release)


def test_loads_research_contract_with_mock_provenance(research_bundle):
    model = _load_research(research_bundle)
    [fraction] = model.target_fractions([[0.1, 10 / 252, 0.2, 0.3, 1, 0.004]])
    assert 0 < fraction < 1


@pytest.mark.parametrize("research_bundle", ["interactive_seeded"], indirect=True)
def test_research_requires_exogenous_replay_paths(research_bundle):
    with pytest.raises(ValueError, match="requires an exogenous_pretrain release"):
        _load_research(research_bundle)


@pytest.mark.parametrize(
    ("candidate", "risk", "reason"),
    [
        ((64, 0.001, 100), -0.099, "complete #16 model audit"),
        ((32, 0.0003, 10), 0.001 + 5e-9, "complete #16 model audit"),
        ((64, 0.001, 100), math.nan, "must declare finite risk"),
    ],
)
def test_research_rechecks_model_winner(research_bundle, candidate, risk, reason):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == candidate:
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps=dict.fromkeys(fee_keys, risk),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


def test_research_rejects_mismatched_mlp_risk_vs_per_fee_mean(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    for row in selection["model_candidates"]:
        key = (row["width"], row["learning_rate"], row["epoch"])
        if key == (32, 0.0003, 15):
            row.update(risk=0.001, risk_by_fee_bps=dict.fromkeys(fee_keys, 0.1))
        elif key == (32, 0.0003, 20):
            row.update(
                status="eligible",
                risk=0.02,
                risk_by_fee_bps=dict.fromkeys(fee_keys, 0.02),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)


def test_research_rejects_mismatched_runner_up_and_band_risk_by_fee(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    original = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]

    selection = json.loads(json.dumps(original))
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 20):
            row.update(
                status="eligible",
                risk=0.02,
                risk_by_fee_bps=dict.fromkeys(fee_keys, 0.0001),
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)

    selection = json.loads(json.dumps(original))
    for row in selection["band_candidates_by_fee_bps"]["20"]:
        if row["width"] == 0.025:
            row["risk_by_fee_bps"] = {"20": 0.1}
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="mean of risk_by_fee_bps"):
        _load_research(research_bundle)


def test_research_accepts_mlp_risk_matching_mean_of_varying_fee_risks(research_bundle):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    risk_by_fee = {"0": -0.013, "5": 0.007, "10": 0.019, "20": 0.041, "40": 0.111}
    reported_mean = sum(risk_by_fee.values()) / 5
    selection["model"]["risk"] = reported_mean
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 15):
            row.update(risk=reported_mean, risk_by_fee_bps=risk_by_fee)
    manifest["files"][path.name] = _write_json(path, selection)
    _load_research(research_bundle)


@pytest.mark.parametrize(
    "risk_by_fee",
    [
        None,
        [0.001] * 5,
        {"0": 0.001, "5": 0.001, "10": 0.001, "20": 0.001},
        {"0": 0.001, "5": 0.001, "10": 0.001, "20": 0.001, "40": 0.001, "80": 0.001},
        {"0": 0.001, "5": 0.001, "10": math.nan, "20": 0.001, "40": 0.001},
        {"0": False, "5": 0.0, "10": 0.0, "20": 0.0, "40": 0.0},
    ],
)
def test_research_rejects_invalid_risk_by_fee_bps(research_bundle, risk_by_fee):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    for row in selection["model_candidates"]:
        if (row["width"], row["learning_rate"], row["epoch"]) == (32, 0.0003, 15):
            if risk_by_fee is None:
                row.pop("risk_by_fee_bps")
            else:
                row["risk_by_fee_bps"] = risk_by_fee
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="must declare finite risk"):
        _load_research(research_bundle)


@pytest.mark.parametrize(("width", "risk"), [(0.20, -0.099), (0.01, 0.001 + 5e-9)])
def test_research_rechecks_band_winner_for_each_fee(research_bundle, width, risk):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    for row in selection["band_candidates_by_fee_bps"]["20"]:
        if row["width"] == width:
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps={"20": risk},
                decision="higher risk",
            )
    manifest["files"][path.name] = _write_json(path, selection)
    with pytest.raises(ValueError, match="selected band at 20 bps"):
        _load_research(research_bundle)


def test_research_breaks_ties_against_global_minimum_independent_of_row_order(
    research_bundle,
):
    directory, manifest, _ = research_bundle
    path = directory / "selection.json"
    selection = json.loads(path.read_bytes())
    fee_keys = [str(fee) for fee in manifest["fees_bps"]]
    model_risks = {
        (32, 0.0003, 5): 0.001 + 5e-9,
        (32, 0.0003, 20): 0.001 - 5e-9,
        (32, 0.001, 5): 0.001 - 5e-9,
        (64, 0.0003, 5): 0.001 - 8e-9,
    }
    for row in selection["model_candidates"]:
        key = (row["width"], row["learning_rate"], row["epoch"])
        if key in model_risks:
            risk = model_risks[key]
            row.update(
                status="eligible",
                risk=risk,
                risk_by_fee_bps=dict.fromkeys(fee_keys, risk),
            )
    selection["model_candidates"].reverse()
    band_risks = {0.01: 0.001 + 5e-9, 0.05: 0.001 - 8e-9}
    for fee, rows in selection["band_candidates_by_fee_bps"].items():
        for row in rows:
            if row["width"] in band_risks:
                risk = band_risks[row["width"]]
                row.update(status="eligible", risk=risk, risk_by_fee_bps={fee: risk})
        rows.reverse()
    manifest["files"][path.name] = _write_json(path, selection)
    _load_research(research_bundle)


def test_research_requires_own_profile(bundle):
    directory, manifest = bundle
    pin = _write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="expected schema v1 research_freeze"):
        load_frozen(directory, pin, directory)


@pytest.mark.parametrize(
    ("name", "field", "value", "reason"),
    [
        ("selection.json", "split", "fixture", "selection must match"),
        ("selection.json", "validation_seeds", list(range(1000, 1050)), "validation scope"),
        ("selection.json", "blockers", ["unreported candidates"], "validation scope"),
        ("selection.json", "model_candidates", [], "complete #16 model audit"),
        ("run.json", "checkpoint_epoch", 100, "selection must match"),
        ("run.json", "train_seeds", [20000, 20001], "train seeds differ"),
        ("run.json", "kaggle", {"kernel_version": 99}, "Kaggle, source or runtime"),
        ("interactive-validation.json", "status", "blocked", "interactive validation evidence"),
        ("interactive-validation.json", "checkpoint_sha256", "0" * 64, "interactive validation"),
        ("interactive-validation.json", "scenario_ids", ["another"], "declared interactive"),
    ],
)
def test_rejects_inconsistent_research_evidence(research_bundle, name, field, value, reason):
    directory, manifest, _ = research_bundle
    path = directory / name
    payload = json.loads(path.read_bytes())
    payload[field] = value
    manifest["files"][name] = _write_json(path, payload)
    with pytest.raises(ValueError, match=reason):
        _load_research(research_bundle)


def test_research_requires_the_pinned_calibration(research_bundle):
    _, manifest, _ = research_bundle
    manifest["calibration_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="calibration.json: SHA256"):
        _load_research(research_bundle)
