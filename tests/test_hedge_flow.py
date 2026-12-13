import json
from pathlib import Path

import pytest

from finmath.hedge_flow import main, summarize_hedge_flow, summarize_work

# Each observation contains a closing price and (buyer, seller, lots) executions.
# Agents 3 and 4 hedge. The final price jump must not enter the predictor.
OBSERVATIONS = (
    (200, [(3, 0, 30), (1, 3, 10), (0, 2, 15)]),
    (100, [(4, 0, 10), (3, 4, 10)]),
    (100, [(2, 4, 10)]),
    (800, [(1, 0, 5)]),
)


def write_journal(journal: Path, observations=OBSERVATIONS, *, method="neural") -> None:
    journal.mkdir(parents=True, exist_ok=True)
    metadata = {
        "seed": 42,
        "policy": {"method": method},
        "burn_in_days": 1,
        "observed_days": len(observations),
        "one_way_commission": 0.001,
        "lot_size_micros": 10_000,
        "population": {
            "fundamentalists": 1,
            "trend_traders": 1,
            "noise_traders": 1,
            "hedgers": 2,
        },
    }
    days = [(25, []), (100, [(4, 2, 500)]), *observations]
    for step, (close, trades) in enumerate(days):
        postings = [
            {"type": "fill", "buyer": buyer, "seller": seller, "lots": lots}
            for buyer, seller, lots in trades
        ]
        if step == 0:
            postings = [{"type": "opening", "agent": i, "net_lots": 0} for i in range(5)]
        day = {
            "schema_version": 1,
            "step": step,
            "metadata": metadata if step == 0 else None,
            "included_in_metrics": step > 1,
            "close_ticks": close,
            "traded_lots": sum(lots for _, _, lots in trades),
            "postings": postings,
        }
        (journal / f"{step:010d}.json").write_text(json.dumps(day))


def test_executed_flow_and_lag_over_observed_days(tmp_path: Path) -> None:
    write_journal(tmp_path)
    row = summarize_hedge_flow(tmp_path)
    assert (row["seed"], row["policy"], row["cost_bps"]) == ("42", "dl", 10)
    assert (row["first_step"], row["last_step"], row["observed_days"]) == (2, 5, 4)
    # Signed shares: .20, .10, -.10, 0. Gross shares: .40, .30, .10, 0.
    assert row["mean_signed_flow_shares"] == pytest.approx(0.05)
    assert row["mean_volume_shares"] == pytest.approx(0.20)
    assert row["mean_active_share"] == pytest.approx(0.5)
    assert row["volume_p95_shares"] == pytest.approx(0.385)
    assert row["volume_p99_shares"] == pytest.approx(0.397)
    # Prior log returns are log(2), -log(2), 0. Neither boundary return belongs.
    assert row["lag_pairs"] == 3
    assert row["lag_return_correlation"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "observations",
    [
        OBSERVATIONS[:2],
        [(100, trades) for _, trades in OBSERVATIONS],
        [(close, [(1, 2, 1)]) for close, _ in OBSERVATIONS],
    ],
    ids=["one-pair", "constant-return", "constant-flow"],
)
def test_undefined_lag_correlation_is_null(tmp_path: Path, observations) -> None:
    write_journal(tmp_path, observations)
    row = summarize_hedge_flow(tmp_path)
    assert row["lag_pairs"] == len(observations) - 1
    assert row["lag_return_correlation"] is None


def test_quiet_auctions_count_as_zero_activity(tmp_path: Path) -> None:
    write_journal(tmp_path, [(100, [])] * 4, method="band")
    row = summarize_hedge_flow(tmp_path)
    assert row["policy"] == "band"
    assert row["mean_signed_flow_shares"] == row["mean_volume_shares"] == 0
    assert row["mean_active_share"] == row["volume_p95_shares"] == row["volume_p99_shares"] == 0
    assert row["lag_pairs"] == 3
    assert row["lag_return_correlation"] is None


@pytest.mark.parametrize(
    ("step", "change"),
    [
        (1, {"included_in_metrics": True}),
        (1, {"traded_lots": 0}),
        (2, {"included_in_metrics": False}),
        (3, {"traded_lots": 30}),
        (4, {"close_ticks": 0}),
        (5, {"postings": [], "traded_lots": 0}),
        (3, None),
        (5, None),
    ],
)
def test_invalid_or_missing_day_fails(tmp_path: Path, step: int, change: dict | None) -> None:
    write_journal(tmp_path)
    path = tmp_path / f"{step:010d}.json"
    if change is None:
        path.unlink()
    else:
        path.write_text(json.dumps(json.loads(path.read_bytes()) | change))
    with pytest.raises(ValueError):
        summarize_hedge_flow(tmp_path)


def test_cli_summarizes_daily_and_chunked_cells(tmp_path: Path, capsys) -> None:
    scenario = "final-test-42-dl-10bps"
    journal = tmp_path / "cells" / scenario / "journal"
    write_journal(journal)
    expected = summarize_hedge_flow(journal) | {"scenario_id": scenario}
    chunk = journal / "0000000000.jsonl"
    with chunk.open("wb") as stream:
        for path in sorted(journal.glob("*.json")):
            stream.write(path.read_bytes() + b"\n")
            path.unlink()
    main(["--work", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    assert report["split"] == "final-test"
    assert report["matrix_checked"] is False
    (row,) = report["runs"]
    assert row.pop("journal_sha256") != expected.pop("journal_sha256")
    assert row == expected
    chunk.write_bytes(chunk.read_bytes().rstrip(b"\n"))
    with pytest.raises(ValueError):
        summarize_work(tmp_path)


def test_matrix_requires_all_cells_and_matching_digests(tmp_path: Path) -> None:
    for method in ("bs", "leland"):
        journal = tmp_path / "cells" / f"validation-42-{method}-10bps" / "journal"
        write_journal(journal, method=method)
    rows = summarize_work(tmp_path)["runs"]
    assert len(rows) == 2
    matrix = tmp_path / "matrix" / "runs.json"
    matrix.parent.mkdir()
    matrix.write_text(json.dumps({"runs": rows}))
    assert summarize_work(tmp_path)["matrix_checked"] is True
    missing = rows[0] | {"scenario_id": "validation-42-band-10bps"}
    changed = rows[1] | {"journal_sha256": "0" * 64}
    for invalid in [rows[:1], [*rows, missing], rows * 2, [rows[0], changed]]:
        matrix.write_text(json.dumps({"runs": invalid}))
        with pytest.raises(ValueError):
            summarize_work(tmp_path)


@pytest.mark.parametrize("suffix", [None, "43-dl-10bps", "42-band-10bps", "42-dl-5bps"])
def test_empty_work_or_mislabeled_cell_fails(tmp_path: Path, suffix: str | None) -> None:
    cells = tmp_path / "cells"
    cells.mkdir()
    if suffix:
        write_journal(cells / f"validation-{suffix}" / "journal")
    with pytest.raises(ValueError):
        summarize_work(tmp_path)
