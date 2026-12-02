"""Synthetic scorer reports for research replay tests."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from finmath.data_release import sha256_file


@pytest.fixture
def write_synthetic_calibration() -> Callable[[Path], None]:
    def write(scenario: Path) -> None:
        config_sha256 = sha256_file(scenario)
        candidate = {"candidate": "base", "config_sha256": config_sha256}
        reference_sha256 = "a" * 64
        evidence = {
            "selection": {
                "selected": candidate["candidate"],
                "selected_config_sha256": config_sha256,
                "reference_sha256": reference_sha256,
                "scores": [candidate],
            },
            "holdout": candidate | {"reference_sha256": reference_sha256},
        }
        scenario.with_name("calibration.json").write_text(json.dumps(evidence), encoding="utf-8")

    return write
