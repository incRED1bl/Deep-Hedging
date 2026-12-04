# AI assistance: OpenAI Codex, 2026-11-28 (diagnostic regression tests).

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from finmath.hedge_diagnostics import HedgeDay, main, read_hedge_trace, render_svg
from finmath.market_evidence import _figure_windows_by_cell, _verify_figures


@pytest.fixture
def journal(tmp_path: Path) -> Path:
    # Seed 1702, agent 160, steps 0–8 at ef22727, before the observation-volatility
    # change. This excerpt preserves the historical partial fill on step 8.
    def write(step: int, postings: list[dict], **fields) -> None:
        (tmp_path / f"{step:010d}.json").write_text(
            json.dumps({"schema_version": 1, "step": step, "postings": postings, **fields}),
            encoding="utf-8",
        )

    def fill(buyer: int, seller: int, lots: int) -> dict:
        return {"type": "fill", "buyer": buyer, "seller": seller, "lots": lots}

    write(
        0,
        [{"type": "opening", "agent": 160, "net_lots": 0}],
        metadata={
            "seed": 1702,
            "burn_in_days": 5,
            "lot_size_micros": 10000,
            "one_way_commission": 0.001,
            "population": {
                "fundamentalists": 60,
                "trend_traders": 50,
                "noise_traders": 50,
                "hedgers": 40,
            },
        },
    )
    write(1, [fill(160, 117, 35), fill(160, 136, 9)])
    write(2, [fill(160, 29, 15)])
    write(3, [fill(160, 114, 5)])
    write(4, [fill(160, 53, 5)])
    write(5, [fill(135, 160, 1)])
    write(6, [fill(114, 160, 7)])
    write(7, [])
    counterparties = [
        (128, 3),
        (34, 4),
        (116, 3),
        (27, 3),
        (56, 3),
        (1, 1),
        (10, 1),
        (24, 1),
        (22, 1),
    ]
    write(8, [fill(buyer, 160, lots) for buyer, lots in counterparties])
    return tmp_path


def test_partial_execution_and_window_carry_in(journal: Path) -> None:
    trace = read_hedge_trace(journal, agent=160, start=6, end=8)
    # Step 8 submitted a sale of 23 lots and matched 20 lots.
    assert trace.days == (HedgeDay(6, 61, 0, 7), HedgeDay(7, 61, 0, 0), HedgeDay(8, 41, 0, 20))
    assert read_hedge_trace(journal, agent=160, start=0, end=1).days == (
        HedgeDay(0, 0, 0, 0),
        HedgeDay(1, 44, 44, 0),
    )


def test_svg_is_reproducible_and_reports_executed_shares(journal: Path) -> None:
    trace = read_hedge_trace(journal, agent=160, start=6, end=8)
    svg = render_svg(trace, label="Fixture <neural>")
    regenerated = read_hedge_trace(journal, agent=160, start=6, end=8)
    assert svg == render_svg(regenerated, label="Fixture <neural>")
    root = ET.fromstring(svg)
    labels = [element.text for element in root.iter("{http://www.w3.org/2000/svg}title")]
    assert "Fixture <neural>" in labels
    assert "Step 8: 0.41 shares" in labels
    assert "Step 8: Sold 0.2 shares" in labels
    assert not any(label.startswith("Step 7: Sold") for label in labels)


def test_chunk_trace_recovers_complete_days_before_torn_suffix(journal: Path) -> None:
    expected = read_hedge_trace(journal, agent=160, start=6, end=8)
    with (journal / "0000000000.jsonl").open("wb") as stream:
        for path in sorted(journal.glob("*.json")):
            stream.write(json.dumps(json.loads(path.read_bytes())).encode() + b"\n")
            path.unlink()
        stream.write(b'{"step":9')
    assert read_hedge_trace(journal, agent=160, start=6, end=8) == expected
    with pytest.raises(ValueError, match="incomplete"):
        read_hedge_trace(journal, agent=160, start=6, end=9)


def test_missing_day_before_window_fails(journal: Path) -> None:
    (journal / "0000000005.json").unlink()
    with pytest.raises(FileNotFoundError, match="0000000005.json"):
        read_hedge_trace(journal, agent=160, start=6, end=8)


def test_handoff_cli_uses_the_opening_record_from_the_trace(journal, monkeypatch):
    opening = journal / "0000000000.json"
    original_open = Path.open
    opening_reads = 0

    def open_path(path, *args, **kwargs):
        nonlocal opening_reads
        if path == opening:
            opening_reads += 1
        return original_open(path, *args, **kwargs)

    output = journal / "handoff.svg"
    monkeypatch.setattr(Path, "open", open_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hedge_diagnostics",
            str(journal),
            "--agent",
            "160",
            "--start",
            "5",
            "--end",
            "8",
            "--label",
            "validation-1702-dl-10bps",
            "--handoff",
            "--output",
            str(output),
        ],
    )
    main()
    svg = output.read_text()
    assert opening_reads == 1
    assert "opening balance at close 5, executions from 6" in svg
    assert "Step 5: 0.68 shares" in svg
    assert "Step 5: Sold" not in svg
    assert "Step 6: Sold 0.07 shares" in svg


def test_verify_separate_panels_from_the_journal_cli(journal, monkeypatch):
    scenario = "validation-1702-dl-10bps"
    window = {"scenario_id": scenario, "first_step": 6, "last_step": 8, "hedger_id": 160}
    windows, files = {}, {}
    for kind in ("positions", "trades"):
        name = f"{kind}.svg"
        windows[name] = window | {"measurements": [kind]}
        path = journal / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hedge_diagnostics",
                str(journal),
                "--agent",
                "160",
                "--start",
                "6",
                "--end",
                "8",
                "--label",
                scenario,
                "--measurements",
                kind,
                "--handoff",
                "--output",
                str(path),
            ],
        )
        main()
        files[name] = path.read_bytes()
    assert b"Step 6: 0.61 shares" in files["positions.svg"]
    assert b"Executed trades" not in files["positions.svg"]
    assert b"Step 6: Sold 0.07 shares" in files["trades.svg"]
    assert b"Step 8: Sold 0.2 shares" in files["trades.svg"]
    assert b"Closing position" not in files["trades.svg"]

    observations = {}
    for step, opening, closing in [(5, 68, 61), (6, 61, 61), (7, 61, 41)]:
        day = json.loads((journal / f"{step + 1:010d}.json").read_bytes())
        observations[step, 160] = {
            "opening_lots": opening,
            "closing_lots": closing,
            "fills": day["postings"],
        }
    cell = {
        "scenario_id": scenario,
        "seed": "1702",
        "requested": {"one_way_commission": 0.001},
    }
    config = {"burn_in_days": 5, "observed_days": 3, "instrument": {"lot_size_micros": 10_000}}
    evidence = {"figures": list(files), "figure_windows": windows}
    by_cell = _figure_windows_by_cell(evidence, files, {scenario: cell}, config)
    args = (by_cell[scenario], files, cell, config, observations)
    _verify_figures(*args)
    observations[6, 160]["opening_lots"] = 60
    with pytest.raises(ValueError, match="discontinuous figure position at close 6"):
        _verify_figures(*args)
    del observations[6, 160]
    with pytest.raises(ValueError, match="missing figure observation"):
        _verify_figures(*args)
