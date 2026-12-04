"""Write one pinned market input and print the Rust argv without running the scenario."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.market_evidence import check_output_destination, read_planned_market_cell


def prepare_cell(handoff: Path, handoff_sha256: str, scenario_id: str, output: Path) -> list[str]:
    check_output_destination(output, handoff)
    config_bytes, method, policy_args = read_planned_market_cell(
        handoff, handoff_sha256, scenario_id
    )
    target = output.resolve()
    argv = [str(target / "config.json"), method, str(target / "journal"), *policy_args]

    argv.append("--chunked-journal")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        draft = Path(temp) / "cell"
        draft.mkdir()
        (draft / "config.json").write_bytes(config_bytes)
        check_output_destination(target, handoff)
        draft.rename(target)
    return [*argv, "--hedge-orders"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        argv = prepare_cell(args.handoff, args.handoff_sha256, args.scenario_id, args.output_dir)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Market cell preparation failed: {error}\n")
    print(json.dumps(argv))


if __name__ == "__main__":
    main()
