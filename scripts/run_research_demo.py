"""Run the short, CPU-only market experiment used by the README and CI."""

# AI assistance: OpenAI Codex. The example uses the fixture registry and protocol analysis.
import argparse
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from statistics import fmean
from tempfile import mkdtemp

from finmath.experiments import registry
from finmath.statistics import analyze_protocol_matrix

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates" / "market-sim" / "tests" / "fixtures"
DEMO_SEEDS = (1701, 1702)
COMMISSION_BPS = 10
POLICY_LABELS = {"bs": "Black–Scholes", "leland": "Leland", "band": "Band", "dl": "Neural"}


def comparison_table(rows: list[dict]) -> str:
    lines = [
        "# Short market experiment",
        "",
        "Mean across fixture seeds 1701 and 1702 at a one-way commission of 10 basis points.",
        "Runs use 2 burn-in days, 24 observed days and 40 hedgers. Neural uses prototype weights.",
        "",
        "| Policy | Annualized volatility | Executed shares/day | Observed hedger P&L (USD) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for policy, label in POLICY_LABELS.items():
        paired = [
            row for row in rows if row["policy"] == policy and row["cost_bps"] == COMMISSION_BPS
        ]
        volatility = fmean(row["annualized_realized_volatility"] for row in paired)
        shares = fmean(row["executed_shares_per_day"] for row in paired)
        pnl = fmean(row["net_pnl_observed"] for row in paired)
        lines.append(f"| {label} | {volatility:.2%} | {shares:.2f} | {pnl:.2f} |")
    return "\n".join(lines) + "\n"


def run_demo(output: Path) -> None:
    # Let Cargo resolve the artifact path, including custom target directories and platforms.
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "-p",
            "market-sim",
            "--example",
            "run_scenario",
            "--message-format=json-render-diagnostics",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    executable = next(
        message["executable"]
        for line in build.stdout.splitlines()
        if (message := json.loads(line)).get("executable")
        and message["target"]["name"] == "run_scenario"
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    config = json.loads((FIXTURES / "integrated-scenario.json").read_text(encoding="utf-8"))
    config.update(burn_in_days=2, observed_days=24)
    config_file = output / "scenario.json"
    config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # The registry takes a full 50-seed fixture plan. Its limit runs the first two seed blocks.
    seed_file = output / "seeds.json"
    pool = [str(seed) for seed in range(DEMO_SEEDS[0], DEMO_SEEDS[0] + 50)]
    seed_file.write_text(json.dumps(pool) + "\n", encoding="utf-8")
    database = output / "runs.sqlite"
    registry.main(
        [
            "--database",
            os.fspath(database),
            "--seeds",
            os.fspath(seed_file),
            "--config",
            os.fspath(config_file),
            "--data",
            os.fspath(seed_file),
            "--model",
            os.fspath(FIXTURES / "prototype-model.json"),
            "--commit",
            commit,
            "--market-executable",
            executable,
            "--simulator-commit",
            commit,
            "--record-build-info",
            "--hedge-orders",
            "--limit",
            str(len(DEMO_SEEDS) * len(registry.POLICIES) * len(registry.COST_BPS)),
        ]
    )
    with closing(sqlite3.connect(database)) as connection:
        rows = [
            json.loads(metrics)
            for (metrics,) in connection.execute(
                "SELECT metrics_json FROM runs WHERE status='done' ORDER BY ordinal"
            )
        ]
    if any(row["limit_hit_count"] is None for row in rows):
        raise ValueError("fixture rows are missing hedge order diagnostics")
    analysis = analyze_protocol_matrix(
        rows, mode="fixture", expected_seeds=DEMO_SEEDS, bootstrap_resamples=200
    )
    (output / "analysis.json").write_text(
        json.dumps(analysis.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    report = comparison_table(rows)
    (output / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    if args.output is None:
        artifacts = ROOT / "artifacts"
        artifacts.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="research-demo-", dir=artifacts))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error(f"output directory must be empty: {output}")
    print(f"Saving experiment files in {output}", flush=True)
    run_demo(output)


if __name__ == "__main__":
    main()
