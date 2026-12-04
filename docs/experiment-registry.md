# Fixture experiment registry

The SQLite registry tracks 1,000 combinations of four policies, five one-way commissions and 50 paired market seeds. Each row identifies its policy (`bs`, `leland`, `band` or `dl`), commission (0, 5, 10, 20 or 40 bp) and seed. The registry maps `dl` to the Rust simulator's `neural` argument.

## Run and resume from a clean checkout

This example prepares 50 synthetic seeds, builds the local simulator and executes two cells. It uses 2 burn-in days and 24 observed days per cell. The small data file identifies the fixture input in the registry's provenance. The simulator receives its market configuration and prototype checkpoint from this checkout.

Run from the repository root in a POSIX shell with Git, Rustup and uv installed.

```sh
work=$(mktemp -d)
fixtures=crates/market-sim/tests/fixtures

uv run --locked python - "$work" "$fixtures/integrated-scenario.json" <<'PY'
import json
import sys
from pathlib import Path

work, source = map(Path, sys.argv[1:])
scenario = json.loads(source.read_text())
scenario.update(burn_in_days=2, observed_days=24)
(work / "scenario.json").write_text(json.dumps(scenario))
(work / "seeds.json").write_text(json.dumps([str(seed) for seed in range(1701, 1751)]))
(work / "data.json").write_text(json.dumps({"kind": "synthetic fixture"}))
PY

rustup toolchain install --no-self-update
cargo build --release --locked -p market-sim --example run_scenario
revision=$(git rev-parse HEAD)
run_cells() {
  uv run --locked python -m finmath.experiments.registry \
    --database "$work/runs.sqlite" --seeds "$work/seeds.json" \
    --config "$work/scenario.json" --data "$work/data.json" \
    --model "$fixtures/prototype-model.json" --commit "$revision" \
    --market-executable target/release/examples/run_scenario \
    --simulator-commit "$revision" --record-build-info "$@"
}
run_cells --limit 2
```

The first invocation reports `{"done":2,"pending":998}`. Run `run_cells --limit 2` again in the same shell to process the next two cells. In a fresh database, `--limit 20` covers one seed across all policies and commissions. Omitting the limit processes the remaining cells. Use `--retry-failed` to retry failures.

The registry copies the simulator binary before running cells and records its SHA256. With `--record-build-info`, it reads the compiler version, target and profile settings from that same copy. You can inspect a build with `run_scenario --build-info`. The profile records the Cargo base (`release` or `debug`), optimization level, debug information and debug assertions. For custom profiles the base describes inheritance.

Resuming checks the binary digest, any recorded build information, the scenario, both Git revisions, the ordered seed list, and the data and model digests. Use a fresh database when these inputs change. Omit `--record-build-info` to resume a registry initialized without build information.

Pass `--hedge-orders` with a Rust executable that supports it to collect the unfilled submitted demand share and limit hit count. The registry records this option in its provenance, so all resumed runs in that database use the same diagnostics.

For a registry bookkeeping test, omit both simulator flags and choose a separate database. That mode generates synthetic arithmetic values directly.

## Inspect completed cells

```sh
uv run --locked python - "$work/runs.sqlite" <<'PY'
import sqlite3
import sys

with sqlite3.connect(sys.argv[1]) as db:
    for row in db.execute("""
        SELECT seed, policy, cost_bps,
               json_extract(metrics_json, '$.annualized_realized_volatility'),
               json_extract(metrics_json, '$.executed_shares_per_day')
        FROM runs WHERE status='done' ORDER BY seed, cost_bps, policy
    """):
        print(*row)
PY
```

`runs` keeps each cell's outcome, timing, attempts, metrics and daily aggregates. `run_errors` retains the failure history. Completed cells are skipped, and negative financial outcomes remain in the data.

Concurrent workers claim different cells in short SQLite transactions. Each worker holds a lock on its own temporary SQLite file beside the registry while its simulator runs. A waiting worker can reclaim a cell after the owner exits, including after a hard kill. Only the owner can commit its result and release the claim. An interrupted simulation leaves its previous status and attempt count intact.

Existing databases gain the `run_claims` table on resume. Stop older runner versions before starting concurrent workers against the same registry. Leave the temporary `.finmath-worker-*.sqlite` files in place while workers are active.

The fixture runner checks the opening metadata, journal continuity, fills and terminal P&L. It removes each temporary journal after collecting the aggregates. The CLI accepts only fixture seeds in the range 1000–1999.

Each simulator-backed row has `schema_version: 2` and `fixture_only: true`. The registry counts completed contracts from issues and settlements. Per-contract P&L and daily individual equity diagnostics remain null, with `equity_observed_days` equal to zero. Use `mode="fixture"` to analyze these rows. [Metrics and statistics](metrics-and-statistics.md#rust-journal-v1-fixture-rows) · [Research protocol](protocol.md)

<!-- AI assistance: OpenAI Codex. Commands use the simulator, scenario and synthetic weights in the same checkout. -->
