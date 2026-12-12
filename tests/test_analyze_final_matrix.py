"""Verify the publication handoff without reading private seeds or running the simulator."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from finmath.data_release import sha256_file
from finmath.market_evidence import build_market_cells, encode_evidence, sha256_bytes
from finmath.statistics import final_protocol

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CONFIG = ROOT / "research/calibration/bs-reference-2026-12-06/simulation-config.json"
SEEDS = range(90_000, 90_050)


def write_json(path, value):
    path.write_bytes(encode_evidence(value))
    return sha256_file(path)


def commit_protocol(path, message):
    subprocess.run(["git", "add", str(path)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            message,
        ],
        check=True,
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def register_experiment(repo, manifest, monkeypatch):
    # The shared statistics fixture uses seeds reserved for fixtures by the market runner.
    registered = final_protocol.REGISTERED_PROTOCOL
    protocol = json.loads(registered.read_bytes())
    protocol["final_test_seed_manifest"]["sha256"] = write_json(manifest, list(map(str, SEEDS)))
    monkeypatch.setattr(
        final_protocol, "APPROVED_PROTOCOL_SHA256", write_json(registered, protocol)
    )
    path = repo / "research/protocol-v1.json"
    path.parent.mkdir()
    subprocess.run(["git", "init", "-q"], check=True)
    # The simulator can predate approval of the final-test seed manifest.
    protocol["final_test_seed_manifest"]["used_for_runs"] = False
    write_json(path, protocol)
    source = commit_protocol(path, "Synthetic simulator source")
    shutil.copyfile(registered, path)
    return source, commit_protocol(path, "Synthetic experiment protocol")


def frozen_inputs(freeze, release, commit):
    freeze.mkdir()
    release.mkdir()
    dataset = {
        "dataset": "private/synthetic-training",
        "dataset_version": 7,
        "release_id": "synthetic-release",
        "manifest_sha256": write_json(release / "manifest.json", {"synthetic": True}),
        "generator_commit": commit,
    }
    checkpoint = write_json(freeze / "checkpoint.json", {"synthetic": True, "width": 32})
    selection = {
        "model": {"checkpoint_sha256": checkpoint},
        "band_width_by_fee_bps": dict.fromkeys(("0", "5", "10", "20", "40"), 0.025),
    }
    shutil.copyfile(CONFIG, freeze / "market-config.json")
    pins = {
        "market-config.json": sha256_file(freeze / "market-config.json"),
        "selection.json": write_json(freeze / "selection.json", selection),
        "dataset-pin.json": write_json(freeze / "dataset-pin.json", dataset),
        "checkpoint.json": checkpoint,
    }
    freeze_sha = write_json(
        freeze / "manifest.json",
        {
            "schema_version": 1,
            "purpose": "research_freeze",
            "final_test_included": False,
            "files": pins,
            "source_commit": commit,
            "kaggle": {"kernel": "private/synthetic-run", "kernel_version": 3},
        },
    )
    return pins, selection, freeze_sha


def metrics_row(cell):
    from test_analysis import _make_row

    seed = int(cell["seed"])
    fee = cell["cost_bps"]
    # Differences are linear in cost/c0 with an independently known mean slope.
    effect = seed - SEEDS.start + 1 if cell["policy"] == "dl" else 0
    return _make_row(
        policy=cell["policy"],
        cost_bps=fee,
        seed=seed,
        vol=0.2 - effect * (1 + fee / 10) / 10_000,
        turnover=500 - effect,
        net_pnl=-1.0 if fee else 1.0,
    ).to_dict()


@pytest.fixture
def experiment(tmp_path, monkeypatch, synthetic_final_inputs):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.syspath_prepend(str(ROOT / "tests/statistics"))
    import analyze_final_matrix as cli
    from run_market_validation import source_header

    manifest = synthetic_final_inputs["seed_manifest"]
    source_commit, experiment_commit = register_experiment(tmp_path, manifest, monkeypatch)
    matrix, freeze, release, output = (
        tmp_path / name for name in ("matrix", "freeze", "release", "out")
    )
    pins, selection, freeze_sha = frozen_inputs(freeze, release, source_commit)
    verify_freeze = Mock()
    monkeypatch.setattr(cli, "load_frozen", verify_freeze)
    cells = build_market_cells(
        json.loads(CONFIG.read_bytes()), selection, pins["checkpoint.json"], SEEDS, "final-test"
    )
    (matrix / "source").mkdir(parents=True)
    # Pair by seed, policy and cost, even if metrics arrive in a different order.
    rows = [metrics_row(cell) for cell in reversed(cells)]
    executable = tmp_path / "synthetic-simulator"
    executable.write_bytes(b"synthetic release binary")
    provenance = {
        "split": "final-test",
        "experiment_commit": experiment_commit,
        "source_commit": source_commit,
        "plan_sha256": sha256_bytes(encode_evidence(cells)),
        "freeze_sha256": freeze_sha,
        "protocol_sha256": sha256_file(final_protocol.REGISTERED_PROTOCOL),
        "seed_manifest_sha256": sha256_file(manifest),
        "market_config_sha256": pins["market-config.json"],
        "checkpoint_sha256": pins["checkpoint.json"],
        "selection_sha256": pins["selection.json"],
        "dataset_pin_sha256": pins["dataset-pin.json"],
        "executable_sha256": sha256_file(executable),
        "build": {
            "target": "aarch64-apple-darwin",
            "rustc_version": "rustc 1.100.1",
            "profile": {
                "base": "release",
                "debug_assertions": False,
                "debug_info": False,
                "opt_level": "3",
            },
        },
        "cells": len(rows),
        "negative_pnl_cells": sum(row["net_pnl_per_hedger"] < 0 for row in rows),
        "metrics_sha256": write_json(matrix / "metrics.json", rows),
    }
    index = source_header(provenance) | {
        "schema_version": 2,
        "runs": [
            {"scenario_id": cell["scenario_id"], "sha256": sha256_bytes(encode_evidence(cell))}
            for cell in cells
        ],
    }
    provenance["market_source_sha256"] = write_json(matrix / "source/market-source.json", index)
    provenance_sha = write_json(matrix / "provenance.json", provenance)

    def run(pin=provenance_sha, destination=output):
        return cli.main(
            [
                "--matrix",
                str(matrix),
                "--provenance-sha256",
                pin,
                "--freeze",
                str(freeze),
                "--freeze-sha256",
                freeze_sha,
                "--release",
                str(release),
                "--seed-manifest",
                str(manifest),
                "--output",
                str(destination),
            ]
        )

    return SimpleNamespace(
        run=run,
        verify_freeze=verify_freeze,
        matrix=matrix,
        freeze=freeze,
        release=release,
        output=output,
        provenance=provenance,
        pin=provenance_sha,
    )


def test_final_analysis_matches_registered_effects_and_release_export(experiment, capsys, tmp_path):
    from package_research_release import export_results

    case = experiment
    case.run()
    assert isinstance(json.loads(capsys.readouterr().out), dict)
    provenance = case.provenance
    case.verify_freeze.assert_called_once_with(
        case.freeze, provenance["freeze_sha256"], case.release
    )
    out = case.output
    assert {path.name for path in out.iterdir()} == {
        "analysis.json",
        "scenario.json",
        "provenance.json",
        "results.csv",
    }
    analysis = json.loads((out / "analysis.json").read_bytes())
    assert analysis["analysis_mode"] == "final"
    assert analysis["n_seeds"] == 50
    assert [row["estimate"] for row in analysis["hypotheses"]] == pytest.approx(
        [-0.0051, -25.5, -0.00255]
    )
    assert analysis["matrix_provenance"]["provenance_sha256"] == case.pin
    for key in ("metrics_sha256", "market_source_sha256", "freeze_sha256", "experiment_commit"):
        assert analysis["matrix_provenance"][key] == provenance[key]
    assert (out / "scenario.json").read_bytes() == CONFIG.read_bytes()
    public = json.loads((out / "provenance.json").read_bytes())
    assert public["experiment_commit"] == provenance["experiment_commit"]
    assert public["dataset"] == {
        "id": "synthetic-release",
        "version": "7",
        "sha256": sha256_file(case.release / "manifest.json"),
    }
    checkpoint = provenance["checkpoint_sha256"]
    assert public["model"] == {"id": "mlp", "version": checkpoint, "sha256": checkpoint}
    assert all(b"private/" not in path.read_bytes() for path in out.iterdir())
    exported = tmp_path / "export.csv"
    export_results(out, exported)
    assert (out / "results.csv").read_bytes() == exported.read_bytes()


def assert_rejected(case, *, destination=None, repin=False):
    kwargs = {}
    if repin:
        kwargs["pin"] = write_json(case.matrix / "provenance.json", case.provenance)
    if destination is not None:
        kwargs["destination"] = destination
    with pytest.raises(SystemExit) as exc:
        case.run(**kwargs)
    assert exc.value.code == 1
    assert not case.output.exists()


@pytest.mark.parametrize(
    "filename",
    [
        "matrix/provenance.json",
        "matrix/metrics.json",
        "matrix/source/market-source.json",
        "freeze/manifest.json",
        "freeze/market-config.json",
        "freeze/dataset-pin.json",
        "freeze/selection.json",
        "registration/synthetic-seeds.json",
    ],
)
def test_changed_bytes_fail_before_publication(experiment, tmp_path, filename):
    path = tmp_path / filename
    path.write_bytes(path.read_bytes() + b"\n")
    assert_rejected(experiment)


@pytest.mark.parametrize("defect", ["duplicate", "missing", "fixture"])
def test_rejects_repinned_invalid_metrics(experiment, defect):
    path = experiment.matrix / "metrics.json"
    rows = json.loads(path.read_bytes())
    if defect == "duplicate":
        rows[1] = rows[0]
    elif defect == "missing":
        rows.pop()
    else:
        rows[0]["fixture_only"] = True
    experiment.provenance["metrics_sha256"] = write_json(path, rows)
    assert_rejected(experiment, repin=True)


@pytest.mark.parametrize("defect", ["order", "split", "cell-digest"])
def test_rejects_repinned_invalid_source_index(experiment, defect):
    path = experiment.matrix / "source/market-source.json"
    source = json.loads(path.read_bytes())
    if defect == "order":
        source["runs"].reverse()
    elif defect == "split":
        source["split"] = "validation"
    else:
        source["runs"][0]["sha256"] = "invalid"
    experiment.provenance["market_source_sha256"] = write_json(path, source)
    assert_rejected(experiment, repin=True)


@pytest.mark.parametrize(
    "defect",
    [
        "checkpoint_sha256",
        "protocol_sha256",
        "plan_sha256",
        "negative_pnl_cells",
        "experiment_commit",
        "debug-build",
    ],
)
def test_rejects_repinned_inconsistent_identity(experiment, defect):
    provenance = experiment.provenance
    if defect == "debug-build":
        provenance["build"]["profile"]["debug_assertions"] = True
    elif defect == "negative_pnl_cells":
        provenance[defect] -= 1
    elif defect == "experiment_commit":
        provenance[defect] = provenance["source_commit"]
    else:
        provenance[defect] = "f" * 64
    assert_rejected(experiment, repin=True)


def test_refuses_unverified_freeze(experiment):
    experiment.verify_freeze.side_effect = ValueError("unverified release")
    assert_rejected(experiment)


def test_refuses_existing_or_nested_destination(experiment, tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    result = existing / "results.csv"
    result.write_bytes(b"keep")
    assert_rejected(experiment, destination=existing)
    assert list(existing.iterdir()) == [result]
    assert result.read_bytes() == b"keep"
    nested = experiment.matrix / "out"
    assert_rejected(experiment, destination=nested)
    assert not nested.exists()
