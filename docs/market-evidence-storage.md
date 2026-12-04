# Market journal and source storage

A validation cell can write its 2,501 records in 20 JSON Lines files. The producer can also transfer the source one cell at a time. Both formats preserve the existing day and source-row fields.

## Journal

```sh
cargo build --release --locked -p market-sim --example run_scenario
config=crates/market-sim/tests/fixtures/integrated-scenario.json
runner=target/release/examples/run_scenario
work=$(mktemp -d)
"$runner" "$config" bs "$work/journal" --hedge-orders --chunked-journal
```

The prepared validation-cell command selects `--chunked-journal`. Direct invocations default to individual JSON files. Each chunk's ten-digit filename identifies its first step. `0000000000.jsonl` contains steps 0–127, including the opening record. Each line contains exactly the same bytes as that day's individual file, including its terminating newline. The final chunk can be shorter.

One writer owns a fresh directory. A failed chunk rollover leaves the prior chunk intact. A failed append leaves any incomplete suffix after the last complete newline. Retrying the same simulation step repairs that suffix. After a process interruption, read a known complete prefix with `journal_days(directory, last_step, complete=False)`. To validate the entire run, pass the configured terminal step and `complete=True`. This checks the chunk inventory, step sequence, record boundaries and terminal length. Rerunning the simulator from the opening requires a fresh directory.

## Producer and freeze

A version 2 `market-source.json` contains the same provenance as version 1. Its `runs` array holds one entry per planned cell.

```json
{"scenario_id":"validation-30000-bs-0bps","sha256":"<64 lowercase hex characters>"}
```

The digest pins the exact bytes of `market-source-cells/validation-30000-bs-0bps.json`, next to the index. The file contains the original source row for that cell. The report's `source_record_sha256` still binds the canonical serialization of that row. The separately supplied `--market-source-sha256` now pins the index. Ship the index and its entire sibling directory together.

```python
from finmath.market_source import write_market_source

# header contains the original provenance. rows yields one exported source row per cell.
index_sha256 = write_market_source(output_directory, header, rows)
```

The producer publishes the directory after consuming the iterator. A failed export can retry at the same destination. Finalization copies the source into the staged freeze. The loader checks each file's pin, identity, report, observations and accounting before moving to the next cell. It rejects missing, extra, duplicate or symlinked cell files. The frozen copy can be verified without the producer directory. Legacy v1 sources still use their inline `runs` array and require memory for the whole source. For v2, the plan, report, sampled actions and digest inventory remain in memory alongside the current cell.

## Local measurements

Measured on arm64 macOS 27.2 with a release Rust executable, the integrated scenario, seed 1701, and order diagnostics. Each row is a single process measured with `/usr/bin/time -l`. Bytes are logical file contents. Local wall times include filesystem caching.

| Policy | Layout | Files | Bytes written | Wall time | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| BS | Daily | 2,501 | 57,178,693 | 1.55 s | 4.50 MiB |
| BS | Chunked | 20 | 57,178,693 | 0.63 s | 4.42 MiB |
| Neural fixture | Daily | 2,501 | 57,974,254 | 1.53 s | 4.58 MiB |
| Neural fixture | Chunked | 20 | 57,974,254 | 0.62 s | 4.48 MiB |

Concatenating the files in name order gave the same SHA256 for both layouts within each policy. The final closes were 10,155 and 11,475 ticks respectively. For the neural run, pass `neural JOURNAL crates/market-sim/tests/fixtures/prototype-model.json` before the flags. At this horizon, 1,000 chunked journals would produce 20,000 files.

A separate measurement ran the normal freeze CLI in a fresh process for each format. The starting point was the 1,000-cell synthetic research bundle in `tests/test_freeze_fixture.py`. Either 4 or 32 cells contained 3,962 synthetic contract outcomes apiece. The remaining cells each contained ten. The larger cells had two contracts issued per day from 500 through 2,480, alternating signed P&L, and recomputed reference digests. Both formats passed all freeze checks.

| Full-sized cells | Total outcomes | Format | Logical bundle bytes¹ | Wall time | Peak RSS |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4 | 25,808 | Inline v1 | 8,723,570 | 0.68 s | 85.4 MiB |
| 4 | 25,808 | Indexed v2 | 8,869,711 | 0.66 s | 57.6 MiB |
| 32 | 136,464 | Inline v1 | 23,743,610 | 1.29 s | 160.9 MiB |
| 32 | 136,464 | Indexed v2 | 23,889,751 | 1.40 s | 59.8 MiB |

¹ Sum of payload and manifest sizes, excluding the release directory. Physical I/O depends on the filesystem and page cache. The full 3,962,000-outcome research matrix was outside these measurements.

To repeat the verifier measurement with independently pinned local bundles, run each in its own process.

```sh
uv sync --locked --group release
/usr/bin/time -l .venv/bin/python -m finmath.freeze_fixture \
  "$FREEZE" "$FREEZE_MANIFEST_SHA256" --release "$RELEASE"
```
