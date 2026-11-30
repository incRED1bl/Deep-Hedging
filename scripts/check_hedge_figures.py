"""Reproduce the two published synthetic hedge figures and verify their SVG bytes."""

# AI assistance: OpenAI Codex. Fixture windows follow docs/research/hedge-diagnostics.md.
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.hedge_diagnostics import read_hedge_trace, render_svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path, help="Path to the built run_scenario example")
    args = parser.parse_args()
    simulator = args.simulator.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    fixtures = root / "crates/market-sim/tests/fixtures"
    config = json.loads((fixtures / "integrated-scenario.json").read_text(encoding="utf-8"))
    config.update(burn_in_days=10, observed_days=40)

    with TemporaryDirectory(prefix="hedge-figures-") as temp:
        work = Path(temp)
        scenario = work / "scenario.json"
        for seed in (1701, 1702):
            config["seed"] = seed
            scenario.write_text(json.dumps(config), encoding="utf-8")
            journal = work / f"journal-{seed}"
            subprocess.run(
                [simulator, scenario, "neural", journal, fixtures / "prototype-model.json"],
                check=True,
            )
            trace = read_hedge_trace(journal, agent=160, start=6, end=35)
            svg = render_svg(trace, label="Fixture neural").encode("utf-8")
            expected = root / f"docs/research/hedge-diagnostics/seed-{seed}.svg"
            if svg != expected.read_bytes():
                raise SystemExit(f"Figure differs from the current simulator output: {expected}")
            print(f"Verified {expected.relative_to(root)}")


if __name__ == "__main__":
    main()
