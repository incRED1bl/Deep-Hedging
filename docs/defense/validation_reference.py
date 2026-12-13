"""Read the pinned validation sample. Emit a reference for the Rust policy_batch test."""

import hashlib
import json
import math
import os
from pathlib import Path

from finmath.mlp_checkpoint import MlpCheckpoint

if not __debug__:
    raise SystemExit("Run without -O to enable all consistency checks.")

check = Path(os.environ["NEURAL_CHECKPOINT"])
acts = Path(os.environ["ACTIONS"])
assert (
    hashlib.sha256(check.read_bytes()).hexdigest()
    == "99dd02738f13fe15bfabb995c7a113012a3af0902d44d9f5cea363c7b286a681"
)
assert (
    hashlib.sha256(acts.read_bytes()).hexdigest()
    == "c9a68ec7f91aa2315a00405c8133698ff5b0f98b5818a273b70a62710cc94708"
)
model = MlpCheckpoint.load(check)
a = json.loads(acts.read_bytes())
assert a["split"] == "validation"
size = json.loads((check.parent / "market-config.json").read_bytes())["call"]["size_shares"]
assert size == 1
xs = a["records"]
targets = model.target_fractions([x["features"] for x in xs])
assert len(targets) == len(xs) == 769
assert len(set(x["scenario_id"] for x in xs)) == 250
rows = []
for x, target in zip(xs, targets, strict=True):
    f = x["features"]
    assert abs(x["target_fraction"] - target) <= 1e-12
    assert (
        f[4] == 1
        and abs(round(f[1] * 252) - f[1] * 252) < 1e-12
        and math.isclose(f[5], x["fee_bps"] / 10000)
    )
    rows.append(
        dict(
            moneyness=math.exp(f[0]),
            remaining=round(f[1] * 252),
            volatility=f[2],
            held=f[3] * size,
            exposure=size,
            fee=f[5],
            expected_shares=size * target,
        )
    )
print(
    "Python vs archive, max absolute error",
    max(abs(x["target_fraction"] - t) for x, t in zip(xs, targets, strict=True)),
)
with Path(os.environ["NEURAL_REFERENCE"]).open("x", encoding="utf-8") as output:
    json.dump(rows, output, allow_nan=False)
