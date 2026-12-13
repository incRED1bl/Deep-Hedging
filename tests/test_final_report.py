"""Cross-check the report's rounded final tables against the public analysis."""

import csv
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs" / "report"
DATA = REPORT / "final-results"
TEXT = (REPORT / "final-study.md").read_text(encoding="utf-8")


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(n):
    block = TEXT.split(f"**Таблица {n}. ", 1)[1].split("\n\n", 2)[1]
    return [
        [cell.strip() for cell in line.strip("|").split("|")] for line in block.splitlines()[2:]
    ]


def fmt(x, digits=2, sign=False):
    return (
        format(x, ("+" if sign else "") + f",.{digits}f")
        .replace(",", " ")
        .replace(".", ",")
        .replace("-", "−")
    )


def pct(v):
    return fmt(100 * v) + "%"


def test_final_effects_and_intervals():
    def probability(v):
        p = float(v)
        if p == 1:
            return "≈1"
        return fmt(p, 4) if p >= 0.001 else f"{p:.3e}".replace(".", ",").replace("-", "−")

    for row, decision, interval in zip(rows("results.csv"), table(4), table(5), strict=True):
        hid = row["hypothesis_id"]
        assert decision[0].startswith(hid) and interval[0].startswith(hid)
        scale = 1 if hid == "H2" else 100
        assert row["n_seeds"] == "50" and row["alternative"] == "less"
        assert decision[1:] == [
            fmt(scale * float(row["estimate"]), 4, True),
            fmt(float(row["statistic"]), 3),
            probability(row["p_raw"]),
            probability(row["p_adjusted"]),
            "Отклоняем" if row["rejected"] == "true" else "Не отклоняем",
        ]
        for col, kind in enumerate(("t", "bootstrap"), 2):
            bounds = [
                fmt(scale * float(row[f"{kind}_ci_{side}"]), 4) for side in ("lower", "upper")
            ]
            assert interval[col] == "[" + ", ".join(bounds) + "]"


def test_final_levels_and_sensitivity():
    grid = {
        (r["policy"], int(r["cost_bps"])): {k: float(v) for k, v in r.items() if k != "policy"}
        for r in rows("means.csv")
    }
    vol = "annualized_realized_volatility"
    turnover = "executed_shares_per_day"
    rmse = "hedging_error_rmse"
    for policy, levels, risks in zip(
        ("bs", "leland", "band", "dl"), table(7), table(8), strict=True
    ):
        r = grid[policy, 10]
        assert levels[1:] == [
            pct(r[vol]),
            fmt(r[turnover], 3),
            pct(r[rmse]),
            fmt(r["total_commission_paid"]),
            fmt(r["net_pnl_observed"], 0),
        ]
        assert risks[1:] == [
            fmt(r["hedger_executed_shares_per_day"], 3),
            pct(r["unfilled_hedge_demand_share"]),
            pct(r["hedging_error_tail_loss"]),
            pct(r["max_drawdown"]),
        ]
    for c, line in zip((0, 5, 10, 20, 40), table(9), strict=True):
        d, b = grid["dl", c], grid["bs", c]
        assert line == [
            str(c),
            pct(d[vol]),
            fmt(100 * (d[vol] - b[vol]), 3, True),
            fmt(d[turnover] - b[turnover], 3),
            pct(d[rmse]),
        ]
