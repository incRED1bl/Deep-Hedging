"""Drive the offline selection and market plan with static fixtures through their CLI parsers."""

import json
from dataclasses import asdict, replace
from itertools import product

import pytest
from test_validation_jobs import make_planned_bundles
from test_validation_replay import TERMS, _static_classical_rows, _synthetic_release

from finmath import market_handoff, validation_jobs, validation_replay
from finmath.data_release import sha256_file
from finmath.experiments.registry import POLICIES
from finmath.validation_selection import FEES_BPS


def test_planned_training_to_market_handoff(tmp_path, monkeypatch, capsys):
    terms = replace(TERMS, annual_funding_rate=0)
    release, pin, instrument = _synthetic_release(tmp_path, terms=terms)
    # The producer's artifacts are static. Only the small policy-specific tests calculate paths.
    monkeypatch.setattr(validation_replay, "_classical_rows", _static_classical_rows)
    classical = tmp_path / "classical.json"
    assert (
        validation_replay.main(
            ["classical", "--release", str(release), "--pin", str(pin), "--output", str(classical)]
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
    market_handoff.main(
        [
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
    )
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
