# Deep Hedging and Market Stability

[Final report (PDF)](docs/defense/report.pdf) · [Slides (PDF)](docs/defense/final-slides.pdf) ·
[Held-out results](docs/report/final-results/README.md) · [Reproduction](docs/defense/final.md)

In 50 paired markets at 10 bps per side, switching from Black–Scholes to the neural hedge
reduced daily turnover by 12.54% and increased annualized volatility by 1.65 percentage points.
Only the predicted reduction in turnover survived Holm correction.


What happens to stock volatility when option sellers switch from Black–Scholes to a neural hedge?
This project compares neural and classical hedging in a simulated market where the hedgers' own orders help set the next closing price.

In the bundled scenario, 40 agents sell 20-day European calls and hedge them by trading stock alongside 160 other traders.
All 40 hedgers use the same policy in a given run. Reusing the seed holds external shocks fixed while allowing prices and fills to diverge.


```mermaid
flowchart LR
    State["Closing price and holdings"] --> Hedge["Hedgers choose stock targets"]
    State --> Other["Fundamentalist, trend and noise traders"]
    Hedge --> Auction["Daily batch auction"]
    Other --> Auction
    Auction --> Settle["Book fills, fees and option payoffs"]
    Settle --> State
```

## Run the fixture comparison

From the repository root, run the demo with Git, Rust, Cargo and uv 0.13.9 installed. The demo uses the bundled scenario and synthetic neural weights. It needs no external dataset or trained checkpoint.

```sh
uv run --locked python scripts/run_research_demo.py
```

The command runs four policies at five commission levels on fixture seeds 1701 and 1702. Each run includes 2 burn-in days and 24 observed days. Open `comparison.md` in the output directory printed by the command. The same directory contains the SQLite registry and fixture analysis.

The table shows the mean across these two synthetic markets at a 10 bp one-way commission. Volatility is annualized from daily log returns after burn-in. Executed shares count each matched trade once. P&L covers the full cohort of 40 hedgers during the observed window.

| Policy | Annualized volatility | Executed shares/day | Observed hedger P&L (USD) |
| --- | ---: | ---: | ---: |
| Black–Scholes | 40.52% | 21.83 | -506.65 |
| Leland | 43.06% | 21.32 | -561.95 |
| Band | 43.36% | 20.94 | -495.03 |
| Neural | 39.91% | 20.31 | -338.20 |

The short run exercises the research pipeline. Evaluating the hypotheses requires the trained checkpoint and 50 paired seeds defined in the [research protocol](docs/protocol.md).

## Follow one hedger's trades

![Closing position and daily executed buys and sells for the prototype neural hedger, agent 160, seed 1702.](docs/research/hedge-diagnostics/seed-1702.svg)

This separate fixture uses synthetic neural weights and a 10 bp commission. On step 8, ten executed sales move the hedger from 0.61 to 0.38 shares. [Read and reproduce this figure](docs/research/hedge-diagnostics.md)

## Inspect the full-length journals

From the repository root, run these commands in a POSIX shell with stable Rust and Cargo installed.
Both runs use the CPU and the files bundled in this repository.

```sh
fixtures=crates/market-sim/tests/fixtures
runs=$(mktemp -d)

cargo run --release --locked -p market-sim --example run_scenario -- \
  "$fixtures/integrated-scenario.json" bs "$runs/bs"
cargo run --release --locked -p market-sim --example run_scenario -- \
  "$fixtures/integrated-scenario.json" neural "$runs/neural" "$fixtures/prototype-model.json"

printf 'Journals saved in %s\n' "$runs"
```

Each run prints its final closing price in ticks and writes 2,501 JSON records to its own directory.
The first record captures the opening state. The remaining records cover 500 burn-in days and 2,000 observed days.

| What to inspect | Where to look in either journal |
| --- | --- |
| Confirm the seed, policy and commission | `0000000000.json` → `metadata` |
| Follow the price and trading volume | Each daily record → `close_ticks` and `traded_lots` |
| Compare hedgers' profit and loss since burn-in ended | `0000002500.json` → `terminal.observed_hedger_pnl` |

In this scenario, one tick is one cent and one lot is 0.01 shares. Divide the integer P&L by 100,000,000 to read it in USD.
The simulator publishes the requested journal directory when the run completes.
If a run fails after journal creation, stderr gives the path to the retained attempt.
Correct the configuration and retry with the same requested path. Existing journals are preserved.
Publication requires filesystem support for an atomic rename that refuses to overwrite an existing destination.

## Hedging policies

| CLI argument | How it chooses a stock position |
| --- | --- |
| `bs` | Offsets the option position's Black–Scholes delta with shares of stock. |
| `leland` | Adjusts the volatility used in the delta calculation for trading costs. |
| `band` | Trades only when holdings fall outside a band around the Black–Scholes target, then aims for the nearest edge. |
| `neural` | Uses a neural network to map option terms, volatility, holdings and commission to a target. The runner takes a JSON checkpoint as its last argument. |

All four policies use the same auction and accounting rules. The example uses prototype neural weights to demonstrate inference. The checkpoint sets target positions for all 40 hedgers.
[Policy definitions and journal format](docs/architecture/strategy-integration.md) · [Financial reference: Black–Scholes, Greeks and P&L](docs/finance-reference.md)

## Research design

The draft protocol proposes **1,000 runs** across four policies, five commission levels and 50 paired market seeds.
The primary comparison asks whether neural hedging lowers annualized realized volatility relative to Black–Scholes at a one-way commission of 10 basis points.
The study also examines executed shares per day and how the volatility difference changes with commission.
[Research protocol](docs/protocol.md) · [Machine-readable study design](research/protocol-v1.json) · [Research literature](docs/research/literature.md)

Historical S&P 500 closes provide a reference for calibration. The Python pipeline splits the FRED series into a calibration period (2017–2022) and a holdout period (2023–2025).
[S&P 500 data preparation](docs/sp500-calibration-data.md) · [Kaggle data and model artifacts](docs/data-and-kaggle.md) · [Prepare and submit a private GPU training job](docs/kaggle-training-workflow.md)

## Development

Run the simulator tests with `cargo test --locked --workspace`. For the Python data tools, use uv 0.13.9 and the pinned Python 3.12.14 environment.

```sh
uv python install
uv sync --locked
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync pytest
```

[Documentation index](docs/README.md) · [Team and contribution guide](CONTRIBUTING.md) · [Open issues](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/issues) · [MIT license](LICENSE)

<!-- The example commands and journal fields were checked against the bundled scenario. -->
