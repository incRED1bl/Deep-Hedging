# AI assistance: OpenAI ChatGPT, 2026-11-28. Pin tampering and inference regression cases.

import hashlib
import json
import math
import platform

import pytest

from finmath.freeze_fixture import load_fixture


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
    with pytest.raises(ValueError, match="only synthetic"):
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
