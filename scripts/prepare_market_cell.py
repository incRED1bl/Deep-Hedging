"""Write one pinned market input and print the Rust argv without running the scenario."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.market_handoff import (
    CONFIG_NAME,
    PLAN_NAME,
    _bytes,
    _check_destination,
    _read_handoff,
    _sha,
)


def prepare_cell(handoff: Path, handoff_sha256: str, scenario_id: str, output: Path) -> list[str]:
    _check_destination(output, handoff)
    _, files = _read_handoff(handoff, handoff_sha256)
    plan = json.loads(files[PLAN_NAME])
    matches = [cell for cell in plan["cells"] if cell["scenario_id"] == scenario_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one planned cell for {scenario_id}")
    cell = matches[0]
    requested = cell["requested"]
    config = json.loads(files[CONFIG_NAME]) | {
        "seed": int(cell["seed"]),
        "one_way_commission": requested["one_way_commission"],
    }
    config_bytes = _bytes(config)
    if _sha(config_bytes) != cell["effective_config_sha256"]:
        raise ValueError("effective market config differs from the planned cell")

    target = output.resolve()
    argv = [str(target / "config.json"), requested["method"], str(target / "journal")]
    if cell["policy"] == "dl":
        if _sha(files["checkpoint.json"]) != requested["checkpoint_sha256"]:
            raise ValueError("the candidate differs from the planned checkpoint")
        argv.extend(["--checkpoint", str(handoff.resolve() / "candidate/checkpoint.json")])
    elif cell["policy"] == "band":
        argv.extend(["--band-width", str(requested["band_half_width"])])

    argv.append("--chunked-journal")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        draft = Path(temp) / "cell"
        draft.mkdir()
        (draft / "config.json").write_bytes(config_bytes)
        _check_destination(target, handoff)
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
