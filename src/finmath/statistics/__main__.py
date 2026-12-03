"""Run the registered final analysis on a JSON array of run metrics rows."""

import argparse
import json
from pathlib import Path

from finmath.data_release import parse_finite_json
from finmath.statistics import analyze_protocol_matrix


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, type=Path, help="JSON array of run metrics rows")
    parser.add_argument("--seed-manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rows = parse_finite_json(args.rows.read_bytes(), source="metrics rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("metrics rows must be a JSON array of objects")
        result = analyze_protocol_matrix(rows, seed_manifest=args.seed_manifest)
        output = json.dumps(result.to_dict(), indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"final analysis failed: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
