# Shared strategy integration

Black–Scholes, Leland, a no-trade band, and the prototype neural model run through one `Simulation`. Each run starts with the same market state, opening portfolios, and call phases for a given configuration.

```mermaid
flowchart LR
    A["Committed close and portfolios"] --> B["One hedge-policy batch"]
    B --> C["Common order admission and auction"]
    S["Addressed market and agent shocks"] --> C
    C --> D["Fill postings, fees and opening-cash funding"]
    D --> E["Call payoffs and scheduled issues"]
    E --> F["Reconcile and publish completed day"]
    F --> A
```

The run starts with zero stock and 100,000 quote currency units in each trading portfolio and the call buyer's account. The fee and funding accounts start at zero. At step zero, calls issue for the first rotation phase. At each subsequent step, accounts change only through ledger postings. The published close reflects the auction, even when a particular hedger does not fill.

Every strategy receives observations in ascending hedger ID order. The simulation calls the strategy once per day with the actual holdings available at the preceding close. One `SeededShocks` source uses seed, opening step, agent, shock kind, and draw index. A change in hedge orders can change the price path while preserving those exogenous draws.

The cutoff uses closing equity on the last burn-in day after its usual call settlements and issues. Observed P&L is the terminal marked equity less that cutoff equity. Lifetime P&L is measured from the initial portfolio. The last auction settles calls due that day and values remaining calls at the final close. It does not issue additional calls.

## Policies and reference artifacts

- **Black–Scholes** uses the no-dividend call delta. The same price formula values provisional issues and marks for all four policy runs. [Black and Scholes, 1973](https://www.cs.princeton.edu/courses/archive/fall2000/cs323/resources/blackscholes.pdf)
- **Leland** applies the call adjustment `variance = sigma² + sigma × one_way_commission × sqrt(8 × trading_days_per_year / pi)`. At zero commission Leland uses the original volatility and produces the same orders as Black–Scholes. [Leland, 1985](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1985.tb02383.x)
- **No-trade band** centers its interval at Black–Scholes delta × signed hedge exposure, then clips the edges to the range between zero and that exposure. The policy keeps holdings inside the interval and targets the nearest edge when holdings fall outside. The fixture half-width is 5% of the call's underlying shares.
- **Neural model** accepts the prototype's version 1 JSON and the trained MLP's version 2 export from #12. Both evaluate the active rows as one batch per step and reuse their inference buffers.

<!-- AI-assisted (OpenAI Codex). The v2 contract was checked against the #12 fixture checkpoint. -->

The neural input columns, in order, are log moneyness, remaining trading days divided by trading days per year, annualized volatility, actual held shares divided by contract size, hedge direction, and one-way commission as a decimal fraction. Hedge direction is +1 for a short call and −1 for a long call. The sigmoid output is multiplied by signed exposure to obtain the target in shares. Observations without an active call target zero shares. All three classical policies also target zero stock when the call has zero trading days remaining.

Version 1 uses these inputs directly with one tanh hidden layer. The [prototype weights](../../crates/market-sim/tests/fixtures/prototype-model.json) are synthetic. Version 2 stores six `normalization.mean` and six positive `normalization.scale` values in input order. The model applies `(input - mean) / scale` and then runs three affine layers. Each layer stores `weights[output][input]` and one `bias` per output. The shapes are `W × 6`, `W × W`, and `1 × W`. The hidden layers use tanh and the output uses sigmoid.

Pass the exported checkpoint path in place of `prototype-model.json` in the command below. The synthetic training checkpoint from #12 supports integration checks. Final research use requires the checkpoint trained on release #21 and reconciliation with #5 and #10.

### Funding and option discounting

The configured annual rate is simple. With `D` trading days per year, the ledger accrues `rate / D` on opening cash each day. Issuance, live marks, and classical hedge targets use the corresponding continuous rate `D * log1p(rate / D)`. The daily funding factor must be positive.

The control uses zero volatility, a $100 strike, a 25% annual rate, one day to expiry, and one trading day per year. An $80 deposit grows to $100. The issue premium at a $100 spot is $20 per share. The live mark at a $120 spot is $40. The delta at a $79 spot is zero. Exactly at the discounted strike, delta is one half.

## Run and inspect a scenario

```sh
fixture_dir=crates/market-sim/tests/fixtures
cargo run --release -p market-sim --example run_scenario -- \
  "$fixture_dir/integrated-scenario.json" bs /tmp/market-bs-journal
cargo run --release -p market-sim --example run_scenario -- \
  "$fixture_dir/integrated-scenario.json" neural /tmp/market-neural-journal \
  "$fixture_dir/prototype-model.json"
```

The journal path must be a new directory. Use `leland` as an alternative to `bs`. For `band`, append `--band-width HALF_WIDTH` after the journal path. For a selected v2 export, pass `--checkpoint CHECKPOINT.json` after the neural journal path. The full fixture has 200 agents, 500 burn-in days, 2,000 observed days, a 20-day call tenor, and one-hundredth-share lots.

The integrated USD fixture stores cash in units of $0.00000001. A $0.01 price tick is 1,000,000 cash units per share. At $100.23, a one-lot fill has a $1.0023 notional and costs each side $0.00100230 at 10 basis points. This scale represents every fee exactly on the fixture's price and lot grid at 0, 5, 10, 20 and 40 basis points.

Each committed step produces a versioned JSON file, starting at `0000000000.json`. The opening record identifies the instrument, accounting units, effective scenario settings, reserve accounts, and starting postings. For built-in policies, `metadata.policy` records the method and its own trading-day count. Classical runs include the policy's funding rate. Band runs also include the half-width. Neural runs include the original checkpoint text in `checkpoint_json`. Other policies default to `custom`. Later files contain prices, returns, volatility, lots per cohort, and all fill and cash postings. Cohort lot totals are decimal strings to preserve integer precision.

Append `--hedge-orders` after the last argument to include one `hedge_orders` entry per hedger on every trading day, including burn-in and zero orders. In the file for step `t+1`, each entry identifies the `agent` and records the `opening_lots` at close `t`, the lot-rounded `requested_lots` before risk limits, the `submitted_lots` after limits, the `filled_lots` at the auction, and the `closing_lots`. Changes are signed decimal strings. Positive changes represent purchases. The boolean `limit_hit` marks a difference between the requested and submitted lots. The unfilled submitted volume is the difference of the absolute submitted and filled quantities.

Each entry also records the absolute `target_shares` that reached the executor and the seller’s `closing_lifetime_pnl` in booked cash units. Active neural decisions carry the raw six `features` and original `target_fraction`. The [cell evidence exporter](../market-handoff.md#export-a-completed-validation-cell) links these to the observed contract and the resulting auction.

Use the burn-in cutoff file for its live call marks. When burn-in is zero, the call issue prices are also the opening marks. The final file includes terminal marks plus lifetime and observed hedger P&L. The journal links each complete file into place before committing that day. On a failed publication, the prior completed market state and ledger remain available for retry.

## Checks and timing

`cargo test -p market-sim --test simulation --test policy_batch` exercises replay, batch outputs, pricing boundaries, publication failure, cutoff accounting, and common shocks.

`cargo bench -p market-sim --bench scenario` times all four policies using the full fixture and JSON disk journals. It times opening plus all trading days, excluding journal removal and compilation.

### Time a market step with 1,000 agents

```sh
cargo bench --locked -p market-sim --bench market_steps -- 100000
```

The final argument selects the workload. All cases use seed 1701 and the integrated fixture scaled to 300 fundamentalists, 250 trend traders, 250 noise traders and 200 hedgers. Initialization, compilation and disk I/O are outside the timer.

| Argument | Timed work |
| --- | --- |
| `1` | First market step, median of 101 fresh markets |
| `1000`, `100000` | One continuous market path with seeded decisions, staggered hedge targets, auction fills and position reconciliation |
| `full-1000` | 1,000 steps with Black–Scholes, option rotation, commissions, 3% annual funding, terminal valuation and an in-memory journal sink |
| `full-100000` | Same full simulation over 100,000 steps, using the fixture's zero funding rate |

Each case reports elapsed time, time per step, fill count, traded lots and a checksum over prices, returns, volatility, cohort positions and ordered fills. The full cases also include daily posting counts and final cash and lot balances. Run each build on the same machine and compare checksums before comparing median elapsed times.

The scenario CLI and the full benchmark cases use `Simulation::streaming`. The sink receives the opening record and each subsequent day in full. After a successful publication, the ledger keeps that day's postings in memory. A failed publication leaves the last committed day available for retry. `Simulation::new` keeps the complete in-memory posting history for callers that need it. Both modes track previously issued contract IDs.

To reproduce the original implementation on `73df086`, copy the benchmark target and this harness into a checkout of that commit. Use `Simulation::new` in place of `Simulation::streaming` there. This exercises the original ledger's full-history behavior for the integrated cases.

### Verify version 2 checkpoint and order parity

The checked-in fixture covers the version 2 JSON object layout, round-trip parsing of binary64 values, and compensated summation of the products before adding the bias. The Rust tests run by default in `policy_batch` and check target shares and exact signed submitted lots, including when no order is submitted.

From the repository root, run the verifier with the repository's pinned CPython 3.12 environment. It uses the local checkpoint loader and booked replay to check the fixture.

```sh
uv run --locked python scripts/verify_checkpoint_order_parity.py
```

### Compare the exported checkpoint with Python

From the repository root, export `NEURAL_CHECKPOINT` with the path to a version 2 portable checkpoint and `NEURAL_REFERENCE` with a temporary JSON output path. The reference covers all five commission rates, no active call, both exposure signs, expiration, zero volatility, and partial positions measured in shares.

```sh
uv run --locked python - <<'PYTHON'
import json
import math
import os
from pathlib import Path

from finmath.mlp_checkpoint import MlpCheckpoint

model = MlpCheckpoint.load(Path(os.environ["NEURAL_CHECKPOINT"]))
rows = []
for fee in (0.0, 0.0005, 0.001, 0.002, 0.004):
    for ratio, days, vol, held, exposure in (
        (1.0, 20, 0.2, 0, 10),
        (1.08, 4, 0.31, 2.75, 10),
        (0.91, 17, 0.16, -1.25, -4),
        (1.0, 0, 0.0, 0.15, 1),
        (0.01, 1, 0.4, 0.0, 3),
        (100.0, 0, 0.01, -4.5, -5),
        (1.0, 0, 0.0, 0.2, 0),
    ):
        expected = 0.0
        if exposure:
            features = (math.log(ratio), days / 252, vol, held / abs(exposure),
                        math.copysign(1.0, exposure), fee)
            expected = exposure * model.target_fractions([features])[0]
        rows.append(dict(moneyness=ratio, remaining=days, volatility=vol, held=held,
                         exposure=exposure, fee=fee, expected_shares=expected))
Path(os.environ["NEURAL_REFERENCE"]).write_text(json.dumps(rows), encoding="utf-8")
PYTHON
cargo test --locked -p market-sim --test policy_batch \
  external_portable_checkpoint_matches_python_targets -- --ignored --nocapture
```

### Prototype benchmark
One release run with the earlier cent-precision fixture on arm64 macOS with Rust 1.99.1 measured the following wall times.

| Policy | 2,500 days | Days per second |
| --- | ---: | ---: |
| Black–Scholes | 1.771 s | 1,411 |
| Leland | 1.785 s | 1,401 |
| No-trade band | 1.671 s | 1,496 |
| Prototype neural | 1.815 s | 1,378 |

The separate neural example run produced 2,501 JSON records and 220,455 fills. Its journal had finite returns and volatilities, zero net stock lots, and 40 terminal hedger results.
