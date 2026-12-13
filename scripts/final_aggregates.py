"""Publish only aggregate statistics for the accepted #18 matrix (#19).

Run after analyze_final_matrix.py and the --check pass of statistics.exhibits.
Private analysis.json and the original index.md identify individual scenarios.
"""

import argparse
import csv
import hashlib
import io
import json
from itertools import product
from pathlib import Path
from statistics import fmean

ANALYSIS = "701283ed47575f0284b7e1e1329ef699fc237f37346a7c17df8ed68069fa78a7"
PINS = {
    "results.csv": "a3d27fbdf1c0bb8c9db123c309620489e3837659071950fafd02e8b0fb0ba0e0",
    "diagnostics.svg": "fb493a2088ac7ce4d2789eada2909211568ffd087f0ef47bd6eb79e52498712c",
    "index.md": "973f7a3cfbd435501651b49af106c477a105e178e6db087a603050d1090dbd3a",
    "sensitivity.svg": "71d9c45bbf521429482a766a9312704cd375db2c80afd9c0ce11d64611605196",
    "turnover-risk.svg": "0b1557a4d8f3c03ee0f7dbc70b5262ba1f0eeb51f605e444ff50a4910784f1e4",
}
FEES = (0, 5, 10, 20, 40)
POLICIES = ("bs", "leland", "band", "dl")
METRICS = (
    "annualized_realized_volatility",
    "executed_shares_per_day",
    "hedging_error_rmse",
    "total_commission_paid",
    "net_pnl_observed",
    "hedging_error_tail_loss",
    "max_drawdown",
    "unfilled_hedge_demand_share",
    "hedger_executed_shares_per_day",
    "min_hedger_equity",
    "no_trade_day_share",
    "negative_equity_days",
    "limit_hit_count",
    "mean_open_calls_shares",
)
V, U = METRICS[:2]


def paired_summary(rows):
    grid = {(int(r["seed"]), r["policy"], r["cost_bps"]): r for r in rows}
    keys = sorted({key[0] for key in grid})
    if len(keys) != 50 or len(rows) != 1000 or set(grid) != set(product(keys, POLICIES, FEES)):
        raise ValueError("Expected 50 complete blocks of 20 distinct runs")
    table = []
    for p, c in product(POLICIES, FEES):
        group = [grid[s, p, c] for s in keys]
        item = {"policy": p, "cost_bps": c, "n": len(group)}
        item.update({k: fmean(r[k] for r in group) for k in METRICS})
        item["higher_vol_than_bs"] = sum(
            r[V] > grid[s, "bs", c][V] for s, r in zip(keys, group, strict=True)
        )
        item["lower_turnover_than_bs"] = sum(
            r[U] < grid[s, "bs", c][U] for s, r in zip(keys, group, strict=True)
        )
        item["losses"] = sum(r["net_pnl_observed"] < 0 for r in group)
        table.append(item)
    return table


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def strip_identifiers(text, seeds):
    # Remove the two extrema IDs and the entire influential/outlier ID columns.
    marker = "| Гипотеза | Асимметрия"
    prefix, sep, rest = text.partition(marker)
    if not sep or not rest.startswith(" | Эксцесс | Минимум | Максимум | Диапазон LOO |"):
        raise ValueError("Unexpected diagnostics layout")
    lines = (marker + rest).splitlines()
    result = []
    for i, line in enumerate(lines[:5]):
        fields = [s.strip() for s in line.strip("|").split("|")]
        if len(fields) != 8 or (i >= 2 and fields[0] != f"H{i - 1}"):
            raise ValueError("Unexpected diagnostics row")
        if i >= 2:
            for j in (3, 4):
                fields[j] = fields[j].split(" (")[0]
        result.append("| " + " | ".join(fields[:6]) + " |")
    prefix = prefix.replace(" В скобках у экстремумов указан seed.", "")
    if len(result) != 5:
        raise ValueError("Incomplete diagnostic rows")
    output = prefix + "\n".join(result) + "\n" + "\n".join(lines[5:]) + "\n"
    if any(str(s) in output for s in seeds):
        raise ValueError("Private scenario identifier in results")
    return output.encode()


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from accepted digest")
    return data


def export(metrics, staged, exhibits):
    d = json.loads(pinned(staged / "analysis.json", ANALYSIS))
    rows = json.loads(pinned(metrics, d["matrix_provenance"]["metrics_sha256"]))
    files = {
        "means.csv": as_csv(paired_summary(rows)),
        "results.csv": pinned(staged / "results.csv", PINS["results.csv"]),
        "index.md": strip_identifiers(
            pinned(exhibits / "index.md", PINS["index.md"]).decode(), d["seeds"]
        ),
    }
    for name in ("sensitivity.svg", "turnover-risk.svg", "diagnostics.svg"):
        files[name] = pinned(exhibits / name, PINS[name])
    if any(str(seed).encode() in data for data in files.values() for seed in d["seeds"]):
        raise ValueError("Private scenario identifier")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metrics", "staged", "exhibits", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = export(args.metrics, args.staged, args.exhibits)
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        dest = args.output / name
        if args.check:
            if dest.read_bytes() != data:
                raise ValueError(f"Different aggregate output: {name}")
        else:
            dest.write_bytes(data)


if __name__ == "__main__":
    main()
