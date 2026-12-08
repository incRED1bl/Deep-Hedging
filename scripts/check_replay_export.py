"""Verify the Rust replay export against a journal for the same market seed."""

# AI assistance: OpenAI Codex (one-seed CLI parity check).
import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from run_market_calibration import summarize_closes

from finmath.calibration.objective import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exporter", type=Path)
    parser.add_argument("simulator", type=Path)
    args = parser.parse_args()
    fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/market-sim/tests/fixtures/integrated-scenario.json"
    )
    config = json.loads(fixture.read_bytes())
    seed = 1701
    burn_in = 20
    horizon = config["call"]["maturity_days"]
    config.update(seed=seed, burn_in_days=burn_in, observed_days=horizon)

    with TemporaryDirectory(prefix="replay-export-") as temp:
        work = Path(temp)
        scenario = work / "scenario.json"
        scenario.write_text(json.dumps(config), encoding="utf-8")
        seed_file = work / "seeds.json"
        seed_file.write_text(json.dumps([str(seed)]), encoding="utf-8")
        for days, options in (
            (horizon, []),
            (2 * horizon + 1, ["--observed-days", str(2 * horizon + 1)]),
        ):
            export = subprocess.check_output(
                [args.exporter.resolve(), scenario, seed_file, *options], text=True
            )
            reader = csv.reader(export.splitlines())
            columns = next(reader, None)
            if columns != ["seed", "step", "close_ticks", "annualized_volatility"]:
                raise SystemExit(f"Unexpected replay export columns: {columns}")
            rows = list(reader)
            if len(rows) != days + 1:
                raise SystemExit(f"Expected {days + 1} replay observations, got {len(rows)}")

            journal = work / f"journal-{days}"
            effective = work / "effective.json"
            effective.write_text(json.dumps({**config, "observed_days": days}), encoding="utf-8")
            subprocess.run([args.simulator.resolve(), effective, "bs", journal], check=True)
            for step, row in enumerate(rows, burn_in):
                if len(row) != 4:
                    raise SystemExit(f"Expected four replay fields at close {step}, got {len(row)}")
                seed_field, step_field, close_field, volatility_field = row
                entry = json.loads((journal / f"{step:010d}.json").read_bytes())
                expected = (seed, step, entry["close_ticks"], entry["annualized_volatility"])
                actual = (
                    int(seed_field),
                    int(step_field),
                    int(close_field),
                    float(volatility_field),
                )
                if actual != expected:
                    raise SystemExit(
                        f"Export and journal differ at close {step}: {actual} vs {expected}"
                    )
            print(f"Verified {days + 1} observations for fixture seed {seed}")
            if options:
                summaries = summarize_closes(
                    csv.reader(export.splitlines()), [str(seed)], burn_in, days, "0" * 64
                )
                score = evaluate(summaries[str(seed)], summaries, [str(seed)])
                if score["return_count_per_seed"] != days or score["loss"] != 0:
                    raise SystemExit("Calibration scorer did not accept the fixture close export")


if __name__ == "__main__":
    main()
