"""Public checks using synthetic blocks, without the held-out inputs."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def ag(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import final_aggregates

    return final_aggregates


def grid(ag):
    return [
        {
            "seed": i,
            "policy": p,
            "cost_bps": c,
            **dict.fromkeys(ag.METRICS, 0.0),
            ag.V: i + int(p == "dl"),
            ag.U: c - int(p == "dl"),
            "net_pnl_observed": -i,
        }
        for i, p, c in product(range(50), ag.POLICIES, ag.FEES)
    ]


def test_paired_grid(ag):
    table = ag.paired_summary(grid(ag)[::-1])
    assert len(table) == 20
    assert b"seed" not in ag.as_csv(table)
    for row in table:
        expected = 50 if row["policy"] == "dl" else 0
        assert row["n"] == 50
        assert row["higher_vol_than_bs"] == row["lower_turnover_than_bs"] == expected
        assert row["losses"] == 49
        assert row[ag.V] == 24.5 + int(row["policy"] == "dl")


def test_missing_or_duplicate(
    ag,
):
    rows = grid(ag)
    for bad in [rows[:-1], rows[:-1] + rows[:1], rows + rows[:1]]:
        with pytest.raises(ValueError, match="complete blocks"):
            ag.paired_summary(bad)


def test_diagnostics(
    ag,
):
    text = (
        "| Гипотеза | Асимметрия | Эксцесс | Минимум | Максимум | Диапазон LOO | A | B |\n"
        + "| --- " * 8
        + "|\n"
        + "".join(
            f"| H{i} | 0 | 1 | -1 (67890) | 2 (34567) | [0,1] | 67890 | 34567 |\n"
            for i in range(1, 4)
        )
        + "\nCaveat.\n"
    )
    keys = [67890, 34567]
    out = ag.strip_identifiers(text, keys).decode()
    assert "67890" not in out and "34567" not in out
    assert "-1 | 2 | [0,1]" in out and "Caveat." in out
    for bad in [text.replace("H3", "H4"), text.split("| H3")[0], text + "34567"]:
        with pytest.raises(ValueError):
            ag.strip_identifiers(bad, keys)


def test_source_pins(ag, tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        ag.pinned(p, ag.PINS[p.name])
