"""Drive the offline selection and market plan with static fixtures through their CLI parsers."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import pytest
from test_validation_jobs import make_planned_bundles
from test_validation_replay import _static_classical_rows
from validation_fixtures import TERMS, _synthetic_release

from finmath import market_handoff, validation_jobs, validation_replay
from finmath.data_release import sha256_file
from finmath.experiments.registry import POLICIES
from finmath.training import preflight
from finmath.training_input import load_training_release
from finmath.validation_selection import FEES_BPS


def test_market_cell_exporter_handoff_helpers_are_available():
    for name in (
        "_bytes",
        "_check_destination",
        "_execution_orders",
        "_file",
        "_object",
        "_read_handoff",
        "_sha",
        "_verify_run",
    ):
        assert callable(getattr(market_handoff, name))


@pytest.mark.parametrize("fixture_only", [False, True], ids=["research", "fixture"])
def test_planned_training_to_market_handoff(tmp_path, monkeypatch, capsys, fixture_only):
    terms = replace(TERMS, annual_funding_rate=0)
    release, pin, instrument = _synthetic_release(tmp_path, terms=terms, fixture=fixture_only)
    # Classical policy behavior is covered separately. Checkpoint replay runs in full here.
    monkeypatch.setattr(validation_replay, "_classical_rows", _static_classical_rows)
    classical = tmp_path / "classical.json"
    with monkeypatch.context() as producer:
        if fixture_only:
            # Reproduce historical evidence produced before the training intake rejected fixtures.
            producer.setattr(
                preflight,
                "load_training_release",
                lambda release, pin, **_: load_training_release(release, pin),
            )
        assert (
            validation_replay.main(
                [
                    "classical",
                    "--release",
                    str(release),
                    "--pin",
                    str(pin),
                    "--output",
                    str(classical),
                ]
            )
            == 0
        )
        plan = make_planned_bundles(
            tmp_path,
            dataset_pin=json.loads(pin.read_bytes()),
            replay_terms=asdict(terms),
            replay_instrument={
                k: instrument[k]
                for k in ("cash_decimal_places", "tick_value_per_share", "lot_size_micros")
            },
            validation_seeds=range(30049, 29999, -1),
        )
        registry = tmp_path / "registry.json"
        validation_jobs.main(["collect", "--plan", str(plan), "--output", str(registry)])
        selection = tmp_path / "selection.json"
        assert (
            validation_replay.main(
                [
                    "select",
                    "--registry",
                    str(registry),
                    "--classical",
                    str(classical),
                    "--output",
                    str(selection),
                ]
            )
            == 0
        )
    capsys.readouterr()
    config = release / "simulation-config.json"
    output = tmp_path / "handoff"
    prepare = [
        "prepare",
        "--classical",
        str(classical),
        "--classical-sha256",
        sha256_file(classical),
        "--registry",
        str(registry),
        "--selection",
        str(selection),
        "--selection-sha256",
        sha256_file(selection),
        "--release",
        str(release),
        "--market-config",
        str(config),
        "--market-config-sha256",
        sha256_file(config),
        "--market-commit",
        "c" * 40,
        "--output",
        str(output),
    ]
    if fixture_only:
        with pytest.raises(SystemExit) as blocked:
            market_handoff.main(prepare)
        assert blocked.value.code != 0
        assert "fixture_only" in capsys.readouterr().err
        assert not output.exists()
        return

    market_handoff.main(prepare)
    handoff = json.loads(capsys.readouterr().out)
    assert handoff["handoff_sha256"] == sha256_file(output / "handoff.json")
    market = json.loads((output / "market-plan.json").read_bytes())
    assert market["status"] == "planned"
    cells = market["cells"]
    assert len(cells) == 1000
    assert {(int(r["seed"]), r["policy"], r["cost_bps"]) for r in cells} == set(
        product(range(30000, 30050), POLICIES, FEES_BPS)
    )
    selected = json.loads(selection.read_bytes())
    assert (
        sha256_file(output / "candidate/checkpoint.json") == selected["model"]["checkpoint_sha256"]
    )
    assert all(
        r["requested"]["band_half_width"] == selected["band_width_by_fee_bps"][str(r["cost_bps"])]
        for r in cells
        if r["policy"] == "band"
    )
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_market_cell.py"
    launch_cell_without_handoff = (
        'import runpy, sys; sys.modules["finmath.market_handoff"] = None; '
        'sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name="__main__")'
    )
    for policy in ("dl", "band"):
        scenario_id = f"validation-30017-{policy}-10bps"
        cell = next(cell for cell in cells if cell["scenario_id"] == scenario_id)
        destination = tmp_path / scenario_id
        argv = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    launch_cell_without_handoff,
                    str(script),
                    "--handoff",
                    str(output),
                    "--handoff-sha256",
                    handoff["handoff_sha256"],
                    "--scenario-id",
                    scenario_id,
                    "--output-dir",
                    str(destination),
                ]
            )
        )
        assert sha256_file(Path(argv[0])) == cell["effective_config_sha256"]
        assert not Path(argv[2]).exists()
        assert "--chunked-journal" in argv
        if policy == "dl":
            assert argv[1] == "neural"
            assert argv[3] == "--checkpoint"
            assert sha256_file(Path(argv[4])) == selected["model"]["checkpoint_sha256"]
        else:
            assert argv[1] == "band"
            assert argv[3] == "--band-width"
            assert float(argv[4]) == selected["band_width_by_fee_bps"]["10"]
        assert "--hedge-orders" in argv[3:]
    assert not (output / "interactive-validation.json").exists()

    with pytest.raises(SystemExit) as blocked:
        market_handoff.main(
            [
                "finalize",
                "--handoff",
                str(output),
                "--handoff-sha256",
                handoff["handoff_sha256"],
                "--release",
                str(release),
                "--evidence",
                str(tmp_path / "future-evidence"),
                "--output",
                str(tmp_path / "freeze"),
            ]
        )
    assert blocked.value.code != 0
    missing = capsys.readouterr().err
    assert all(
        name in missing
        for name in (
            "interactive-validation.json",
            "actions.json",
            "market-source.json",
            "figures",
        )
    )
    assert not (tmp_path / "freeze").exists()

    # Withhold an independent runner-up bundle. A previously selected model is insufficient.
    unreported = plan.parent / "w64-lr-001" / "result"
    unreported.rename(tmp_path / "withheld-raw-bundle")
    partial = tmp_path / "partial-registry.json"
    assert validation_jobs.collect_results(plan, partial)["unreported"] == 20
    with pytest.raises(ValueError, match="20 model candidates are unreported"):
        market_handoff.prepare_handoff(
            partial,
            selection,
            sha256_file(selection),
            release,
            config,
            sha256_file(config),
            "c" * 40,
            tmp_path / "incomplete-handoff",
            classical_path=classical,
            classical_sha256=sha256_file(classical),
        )
    assert not (tmp_path / "incomplete-handoff").exists()
