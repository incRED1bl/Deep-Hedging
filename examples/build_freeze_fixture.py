"""Build a tiny synthetic #17 bundle and print its manifest SHA256."""

# AI assistance: OpenAI ChatGPT, 2026-11-28. Synthetic fixture for the loader.

import argparse
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

FEES_BPS = [0, 5, 10, 20, 40]


def encode(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_payload(directory: Path, name: str, payload: dict) -> str:
    data = encode(payload)
    (directory / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new empty bundle directory")
    args = parser.parse_args()
    directory = args.directory
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    ).strip()
    directory.mkdir()

    norm = {"mean": [0] * 6, "scale": [1, 1, 1, 1, 1, 0.004]}
    files = {}
    files["checkpoint.json"] = write_payload(
        directory,
        "checkpoint.json",
        {
            "schema_version": 2,
            "normalization": norm,
            "layers": [
                {"weights": [[0, 0, 0, 0, 0, 1]], "bias": [0]},
                {"weights": [[1]], "bias": [0]},
                {"weights": [[1]], "bias": [0]},
            ],
        },
    )
    files["run.json"] = write_payload(
        directory,
        "run.json",
        {
            "purpose": "synthetic_fixture",
            "checkpoint_sha256": files["checkpoint.json"],
            "seed": 40000,
            "runtime": {
                "python": platform.python_version(),
                "pytorch": None,
                "cuda": None,
                "device": "cpu",
            },
            "config": {
                "commissions": [fee / 10_000 for fee in FEES_BPS],
                "width": 1,
                "learning_rate": 0.001,
                "epochs": 5,
            },
        },
    )
    files["selection.json"] = write_payload(
        directory,
        "selection.json",
        {
            "schema_version": 1,
            "split": "fixture",
            "status": "selected",
            "criterion": "mean-of-five-per-cost-entropic-risks",
            "model": {
                "checkpoint_sha256": files["checkpoint.json"],
                "training_seed": 40000,
                "width": 1,
                "learning_rate": 0.001,
                "epoch": 5,
                "risk": 0.0,
            },
            "band_width_by_fee_bps": dict.fromkeys(map(str, FEES_BPS), 0.025),
        },
    )
    files["actions.json"] = write_payload(
        directory,
        "actions.json",
        {
            "schema_version": 1,
            "split": "fixture",
            "records": [
                {
                    "fee_bps": fee,
                    "features": [0.03, 10 / 252, 0.2, 0.5, 1, fee / 10_000],
                    "target_fraction": 1 / (1 + math.exp(-math.tanh(math.tanh(fee / 40)))),
                }
                for fee in FEES_BPS
            ],
        },
    )
    print(
        write_payload(
            directory,
            "manifest.json",
            {
                "schema_version": 1,
                "purpose": "synthetic_fixture",
                "source_commit": source_commit,
                "final_test_included": False,
                "kaggle": None,
                "fees_bps": FEES_BPS,
                "normalization_sha256": hashlib.sha256(encode(norm)).hexdigest(),
                "files": files,
            },
        )
    )


if __name__ == "__main__":
    main()
