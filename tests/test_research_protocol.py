"""Check each consumer against the same packaged research revision."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_revised_protocol_reaches_each_research_stage(tmp_path):
    root = Path(__file__).resolve().parents[1]
    package = tmp_path / "finmath"
    shutil.copytree(root / "src/finmath", package, ignore=shutil.ignore_patterns("__pycache__"))
    rules = json.loads((root / "research/protocol-v1.json").read_bytes())
    rules["dl_selection"].update(widths=[16, 48], training_seed=40_001)
    rules["seed_ranges_inclusive"]["validation"] = [30_010, 30_012]
    rules["band_width_candidates"] = [0.0, 0.03]
    rules["observed_days"] = 1500
    rules["one_way_commissions"][-1] = 0.005
    (package / "protocol-v1.json").write_text(json.dumps(rules))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import json
import sys
sys.path.insert(0, sys.argv[1])
from finmath import freeze_fixture, market_evidence, market_handoff, validation_selection
from finmath.strategies.classical import select_band_width
from finmath.training import preflight
from finmath.training_input import REPLAY_SEED_RANGES

preflight.validate_training_config(seed=40001, width=48, learning_rate=0.001, epochs=5,
                                  batch_size=256, risk_aversion=50,
                                  commissions=(0.0, 0.0005, 0.001, 0.002, 0.005))
assert REPLAY_SEED_RANGES["validation"] == (30010, 30012)
assert preflight.VALIDATION_SEEDS == {30010, 30011, 30012}
selection = validation_selection.select_replay(split="validation",
    episodes={(30010, "0"), (30011, "0"), (30012, "0")}, checkpoints={}, bands={})
grid = {(r["width"], r["learning_rate"], r["epoch"]) for r in selection["model_candidates"]}
assert freeze_fixture.CHECKPOINT_GRID == grid
assert {width for width, _, _ in grid} == {16, 48}
assert tuple(selection["validation_seeds"]) == freeze_fixture.VALIDATION_SEEDS
assert selection["model_candidates"][0]["training_seed"] == 40001
assert freeze_fixture.BAND_WIDTHS == (0.0, 0.03)
assert select_band_width({0.0: [-0.01], 0.03: [0.0]}, split="validation") == 0.03
assert {row["width"] for row in selection["band_candidates_by_fee_bps"]["50"]} == {0.0, 0.03}
assert market_handoff.FEES_BPS[-1] == freeze_fixture.FEES_BPS[-1] == 50
config = json.loads(sys.argv[2])
config["observed_days"] = 1500
assert market_evidence.parse_market_config(json.dumps(config).encode()) == config
""",
            str(tmp_path),
            (root / "crates/market-sim/tests/fixtures/simulation-config.json").read_text(),
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
