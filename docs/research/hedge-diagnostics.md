# Executed hedge positions and trades

The diagnostic follows one hedger through a market journal. It starts with the opening stock balance, adds executed purchases and subtracts executed sales each day. The upper panel shows the closing position. The lower panel shows bought and sold shares separately. Each figure has its own vertical scale.

## Read a fixture figure

Both figures use the bundled 200-agent scenario, the prototype MLP checkpoint, a 10 bp one-way commission and a lot size of 0.01 shares. Each simulation runs for 10 burn-in days and 40 observed days. The plotted interval includes burn-in.

| Market seed | Hedger | Market steps (inclusive) | Figure |
| --- | --- | --- | --- |
| 1701 | 160 | 6–35 | [Position and executed trades](hedge-diagnostics/seed-1701.svg) |
| 1702 | 160 | 6–35 | [Position and executed trades](hedge-diagnostics/seed-1702.svg) |

In the seed 1702 run, the hedger's position stays flat on step 7. On step 8, nine sales total 0.20 shares and reduce the position from 0.61 to 0.41 shares. These figures show fills produced by synthetic weights. Explaining a gap between the target and executed position also requires the submitted orders, available liquidity and option terms.

For validation, record run and model identifiers, seed, policy, commission, hedger and plot window before inspecting the results. Policies sharing a seed receive common external shocks. Their orders can still produce different prices and fills.

## Reproduce both figures

From the repository root, build the simulator and check both figures against the output of this checkout. The checker uses the bundled scenario and checkpoint, writes the journals to a temporary directory and compares the rendered SVG bytes.

```sh
cargo build --release --locked -p market-sim --example run_scenario
uv run --locked python scripts/check_hedge_figures.py target/release/examples/run_scenario
```

To plot a different window from an existing neural journal, set `journal` to its directory. The diagnostic needs all records from the opening through the last plotted step to reconstruct the incoming position.

```sh
uv run --locked python -m finmath.hedge_diagnostics "$journal" \
  --agent 160 --start 6 --end 35 --label 'Fixture neural' --output hedge-position.svg
```

<!-- AI assistance: OpenAI Codex. The figure checker reproduces both SVGs from bundled fixtures. -->
