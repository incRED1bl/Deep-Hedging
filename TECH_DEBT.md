# Technical debt audit

The fixture comparison reproduces. The largest risks concern the inputs used to train hedgers and the evidence accepted for the final study. The market currently supplies a different volatility signal from the draft protocol. The validation pipeline can also accept a checkpoint with inconsistent P&L or a substantially incomplete contract sample.

Reviewed all **185 tracked files** at [`b0fb545`](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/commit/b0fb5457875e71255fd34ea84004fe1e5fd2745b) on 2026-12-02. Findings describe this revision. A reproduced acceptance gap shows what the software permits. Actual research data and trained weights require separate verification.

| When | First change | Evidence that would close it |
| --- | --- | --- |
| Before generating training data | Agree on the volatility estimator and bind calibrated dynamics to the exported scenario. | One known return series produces the agreed observations in Rust and replay. Changing the selected base scenario invalidates the calibration match. |
| Before selecting or freezing weights | Replay candidate scores and reconcile market evidence against expected contracts and original decisions. | The exported weights reproduce episode P&L. Removing one eligible settlement or a required sampled decision fails verification. |
| Before the final test | Bind final analysis to the approved settings, seed manifest and validated run rows. | Changing the manifest, significance level or metric invariants prevents a result from being labelled final. |

Two independent comparisons would close the evidence gaps in V01 and V04.

```mermaid
flowchart LR
    W["Exported weights"] --> R[Replay on pinned validation paths]
    R --> P["Episode P&L"]
    T["Trainer-reported P&L"] --> C[Compare by seed and fee]
    P --> C
    J[Rust journal] --> S[Eligible settled contract IDs]
    E[Reported contract outcomes] --> K[Compare exact ID sets]
    S --> K
    C --> F[Research freeze]
    K --> F
```

Of the **34 findings**, 10 have high priority, 19 medium and 5 low. High findings can change the experiment or admit misleading research evidence. Medium findings affect reliability, reproducibility or the ability to run at the intended scale. Low findings concern narrower numerical or maintenance cases. “Reproduced” refers to a local test or disposable probe. “Source review” identifies behavior in the cited revision. Projections are identified explicitly.

## Market design and data generation

### D01 · High · Strategies observe a different volatility estimator from the protocol

The protocol specifies the sample standard deviation of 20 daily log returns, including zero returns. Rust updates variance with an EWMA weight of 0.94. That value enters hedge decisions and the exported training paths. In the full BS fixture it fell from 0.20 to 0.195314 on day one. The report specifies 0.20 until the window fills. The calibration guide already records the disagreement.

Agree on the estimator and its warm-up, version it in scenario metadata, and test a path containing a shock followed by quiet days. The realized-volatility outcome is a separate calculation.

*Source review and full-run observation.* [Protocol](research/protocol-v1.json#L47) · [Market update](crates/market-sim/src/application/market_day.rs#L182) · [Replay exporter](crates/market-sim/examples/export_replay_paths.rs#L44) · [Calibration guide](docs/calibration-objective.md#L41) · [Report assumption](docs/report/deep-hedging.md#L23)

### D02 · High · The calibration grid cannot vary its proposed parameters through a scenario

The public fundamental shock scale and the private trader signal coefficients are Rust literals. The scenario reader rejects unknown named fields. Comparing those candidate values requires changing the simulator build, so one binary and a collection of scenario hashes cannot describe the proposed grid.

Expose the agreed calibration parameters in a versioned configuration with fixture-compatible defaults. Verify that changing one coefficient changes the effective configuration and its seeded trajectory.

*Source review.* [Candidate parameters](docs/calibration-objective.md#L27) · [Public shock](crates/market-sim/src/application/market_day.rs#L153) · [Trader signals](crates/market-sim/src/domain/agents.rs#L46) · [Scenario reader](crates/market-sim/src/infrastructure/config.rs#L92)

### D03 · High · A replay release can pair calibration evidence with a different scenario

Ranking produces a selected configuration digest, and the holdout scorer checks it. Replay generation accepts a populated calibration object and runs the exporter with the separately supplied configuration. Packaging hashes both files without reconciling them. In a two-seed probe, changing burn-in from 500 to two while retaining the original selected digest still produced all seven payload files.

Define the canonical base-configuration digest, including how per-run overrides are handled. Verify the selected and holdout configuration against the actual exporter input before publishing a research release.

*Reproduced with the Rust exporter.* [Selection and holdout](src/finmath/calibration/objective.py#L109) · [Replay generation](src/finmath/market_replay_payload.py#L89) · [Packaging](src/finmath/kaggle_package.py#L94)

### D04 · Medium · Calibration accepts seeds reserved for later stages

A synthetic ranking accepted training seed 20000. Holdout evaluation then accepted validation seed 30000 and returned zero loss. The scorer enforces unique integers and disjoint fit/holdout lists. The protocol reserves 10000–10099 for calibration.

Validate the calibration namespace at the research CLI and pin the agreed fit/holdout subdivision. Keep the numerical scorer usable on small fixtures.

*Reproduced.* [Ranking](src/finmath/calibration/objective.py#L93) · [Holdout](src/finmath/calibration/objective.py#L119) · [Seed ranges](research/protocol-v1.json#L88)

### D05 · High · Training preflight admits the wrong option exposure and funding regime

A correctly pinned synthetic release passed with all 10,000 training strikes equal to twice the opening spot. Its 6% funding rate also passed. The generator issues at the money. Preflight checks each price against the tick grid independently, and interactive handoff requires zero funding.

Validate opening strike against opening spot for each research episode and check baseline funding before optimization. Report the first offending seed.

*Reproduced.* [Generator](src/finmath/market_replay_payload.py#L55) · [Tick checks](src/finmath/training_input.py#L100) · [Research preflight](src/finmath/training/preflight.py#L161) · [Handoff baseline](src/finmath/market_handoff.py#L90)

### D06 · Medium · Standalone dataset verification accepts unusable payloads

An interactive release with a matching external digest passed with `calibration.json` set to `null`, `simulation-config.json` set to `[]`, and the lockfile digest absent. The packager requires populated objects. Downstream training performs additional checks on its own inputs.

Give producer and verifier the same required manifest fields and payload checks for each generation mode.

*Reproduced.* [Release verifier](src/finmath/data_release.py#L108) · [Packager](src/finmath/kaggle_package.py#L94) · [Manifest template](kaggle/templates/manifest.json.example)

## Training, validation and freeze

### V01 · High · Reported checkpoint risk can disagree with the exported policy

The verifier runs five inference examples and recomputes risk from reported validation P&L. These operations never connect the weights to the episode P&L used for ranking. All 80 synthetic candidates passed. On seed 30049 at zero commission, one accepted checkpoint reported −0.015 and independent replay produced −0.02692512. This discrepancy came from mock data.

Replay the exported candidates on the pinned episodes before accepting their ranking. Replaying only the winner checks that artifact but leaves the ranking unverified.

*Reproduced.* [Verifier](src/finmath/training_artifacts.py#L289) · [Independent replay pattern](src/finmath/training/fixture_audit.py)

### V02 · Medium · Selection can report success with both classical baselines missing

Removing all ten Black–Scholes and Leland cost rows still produced `selected`, an empty blocker list and two missing baseline risks. The selector adds baseline coverage after choosing the checkpoint and band.

Give comparison completeness its own status and propagate it through the research CLI. Test both a missing method and a missing episode.

*Reproduced.* [Baseline audit](src/finmath/validation_replay.py#L394) · [CLI exit](src/finmath/validation_replay.py#L472) · [Workflow promise](docs/validation-workflow.md#L59)

### V03 · High · The generated market command discards evidence required by freeze

The cell helper omits `--hedge-orders`. With the flag enabled, a real journal captured requested, submitted and filled lots, but rounded lots cannot recover the original neural target. Handoff requires the features, action fraction and absolute target supplied to the executor.

Capture those at the decision boundary for sampled observations. Enable order diagnostics for validation and pass a real cell through the evidence exporter and verifier. The research guide already identifies the exporter as pending.

*Reproduced and traced through the consumer.* [Cell arguments](scripts/prepare_market_cell.py#L35) · [Journal fields](crates/market-sim/src/infrastructure/journal.rs#L86) · [Expected source evidence](docs/market-handoff.md#L57)

### V04 · High · The contract-error sample can omit almost the entire observed window

Forty hedgers with staggered 20-day calls issue two contracts per day. Issues on days 500 through 2480 contribute **3,962** completed contracts per baseline cell. A full BS journal confirmed 3,962 matched issues and settlements. The positive research-freeze test supplies **10**. The verifier compares the list with a count from the same evidence, so a truncated list can determine RMSE and tail loss.

Derive eligible IDs and dates from rotation or reconciled journal events. Require exact coverage and exercise a single missing settlement.

*Reproduced.* [Rotation](crates/market-sim/src/domain/accounting/ledger/rotation.rs#L61) · [Verifier](src/finmath/market_handoff.py#L712) · [Accepted test sample](tests/test_freeze_fixture.py#L513)

### V05 · High · The research freeze accepts training metadata that contradicts the recipe

A mock bundle still loaded after declaring risk aversion 1, normalization on validation data and one episode per commission batch. The same positive test uses two training seeds, while research preflight requires all 10,000. The trainer records the recipe, but the freeze loader checks only part of it.

Validate the research metadata against the same versioned recipe used for submission and preflight. Exercise disagreement in each material field.

*Reproduced.* [Trainer metadata](src/finmath/training/kaggle_train.py#L199) · [Freeze checks](src/finmath/freeze_fixture.py#L153) · [Freeze seed check](src/finmath/freeze_fixture.py#L225) · [Accepted training split](tests/test_freeze_fixture.py#L253)

### V06 · Medium · Figure verification checks the container and labels but cannot establish what was plotted

The positive freeze test uses an empty SVG for positions and trades. Another test accepts the architecture diagram as a PNG. A valid digest binds those image bytes to the report. It does not bind the plotted series to the declared hedge window.

For machine-verifiable figures, regenerate them from the sampled journal, agent and window. Record human figure review separately.

*Reproduced by existing tests.* [Figure validator](src/finmath/market_handoff.py#L938) · [Empty SVG](tests/test_freeze_fixture.py#L363) · [Architecture PNG test](tests/test_freeze_fixture.py#L1423) · [Existing renderer](src/finmath/hedge_diagnostics.py#L85)

### V07 · Medium · Handoff rejects a valid position-limited Rust order at a fractional lot boundary

From zero holdings, a target of 0.06 shares with 0.01 shares per lot requests six lots. A five-lot position cap reduces the submitted order to five. Rust records six requested and five submitted. Python applies the cap during boundary recognition, calculates five requested and rejects the original six.

Share an oracle for both quantities and test positive and negative targets beyond the cap.

*Reproduced with the existing Rust unit case and the Python handoff validator.* [Rust case](crates/market-sim/src/domain/market.rs#L416) · [Python rounding](src/finmath/training/replay.py#L325) · [Handoff comparison](src/finmath/market_handoff.py#L576)

## Metrics and final analysis

### A01 · High · Final mode does not enforce the registered inference settings or authenticate its seed list

A complete synthetic matrix returned a final result with significance level 0.5, 50% intervals, one bootstrap draw and bootstrap seed 0. The draft specifies 0.05, 95%, 20,000 and 71001. The API also accepts any caller-supplied list of 50 unique uint64 seeds matching the rows. The committed manifest digest has no final-analysis entry point that checks the supplied bytes.

Add a research entry point that verifies the manifest, loads the approved settings and records both digests. Retain explicit overrides for exploratory analysis.

*Settings override reproduced. Manifest boundary confirmed by source review.* [Settings and manifest](research/protocol-v1.json#L79) · [Final-mode checks](src/finmath/statistics/analysis.py#L685) · [Synthetic final-mode test](tests/statistics/test_analysis.py#L375)

### A02 · High · Invalid metric rows reach the confirmatory analysis

Final analysis accepted a directly constructed row with schema version 1 and negative realized volatility. Existing `RunMetricsRow` objects skip the dictionary parser. Even the parser accepts a no-trade share of 2 or 2,200 negative-equity days in a two-day window.

Centralize validation for both constructors. Bound shares, counts, uint64 seeds and conditional fields, then require valid versioned rows at the final boundary.

*Reproduced.* [Row model](src/finmath/metrics/__init__.py#L128) · [Dictionary validation](src/finmath/metrics/__init__.py#L267) · [Analysis entry](src/finmath/statistics/analysis.py#L734)

### A03 · Medium · Missing daily diagnostics become measured zeroes

A daily record containing only step, close and market volume produced a non-fixture row with zero limit hits and zero hedger P&L. Default values silently stand in for order, commission and equity observations.

Make availability explicit at ingestion and require real anchor/terminal equity for research P&L. Keep a test where an observed zero and a missing observation produce different outcomes.

*Reproduced.* [Daily defaults](src/finmath/metrics/__init__.py#L52) · [P&L](src/finmath/metrics/__init__.py#L449) · [Limit count](src/finmath/metrics/__init__.py#L477)

### A04 · Medium · The metrics adapter accepts price changes on no-trade days

A synthetic series with rising closes and zero volume every day produced positive realized volatility and a 100% no-trade share. The auction carries the previous close forward when volume is zero.

Check that invariant when consuming consecutive journal or daily records, including the first day after burn-in.

*Reproduced.* [Aggregation](src/finmath/metrics/__init__.py#L427) · [No-trade count](src/finmath/metrics/__init__.py#L470) · [Auction contract](docs/architecture/batch-auction.md#L17)

### A05 · Low · Tail probabilities lose precision in the statistics utilities

With 49 degrees of freedom, the upper-tail test at 20 returns zero. The symmetric lower tail gives approximately 1.61 × 10⁻²⁵. The quantile function also rejects a valid probability of 10⁻²⁰ because subtracting it from one rounds to one.

Evaluate small tails directly and invert on their own scale. The registered one-sided `less` test uses the lower tail directly.

*Reproduced.* [P-value](src/finmath/statistics/analysis.py#L72) · [Quantile](src/finmath/statistics/distributions.py#L90)

## Simulator, execution and scale

### E01 · Medium · Rust and Python can book different call premiums

An at-the-money, one-year call with zero funding, volatility 10⁻¹⁶ and spot 10¹⁷ in cash units booked zero in Rust. Python computed 3.989422804 cash units and booked four. Subtracting nearly equal pricing terms loses the time value.

Use cancellation-resistant pricing around this regime and add a shared booked-premium fixture. The input is an extreme supported case.

*Reproduced.* [Rust price](crates/market-sim/src/domain/classical.rs#L182) · [Premium booking](crates/market-sim/src/application/simulation.rs#L376) · [Python reference](src/finmath/finance/black_scholes.py)

### E02 · Medium · Scenario encoding differs between Rust and Python

Rust accepted positional JSON arrays for the scenario and its four nested records. The equivalent named-object input produced byte-identical opening records. Python requires a top-level object and looks up nested fields by name.

Apply one object-only contract at ingress and test both top-level and nested sequences. The checkpoint loader already demonstrates the pattern.

*Reproduced.* [Rust reader](crates/market-sim/src/infrastructure/config.rs#L44) · [Python consumer](src/finmath/market_replay_payload.py#L18) · [Checkpoint reader](crates/market-sim/src/infrastructure/neural_policy.rs#L57)

### E03 · Medium · A failed CLI run leaves its planned journal path unusable for retry

A first-day accounting overflow left the opening record on disk. Retrying with a corrected rate returned `AlreadyExists`. A fresh path completed. In-memory rollback protects the last committed day, while the restarted CLI always creates a directory.

Use distinct attempt directories with completion markers and atomic publication, or resume a verified prefix. Test failure and retry through the CLI.

*Reproduced.* [Scenario CLI](crates/market-sim/examples/run_scenario.rs#L27) · [Journal creation](crates/market-sim/src/infrastructure/journal.rs#L23)

### E04 · Medium · A SQLite writer lock spans the entire simulation

The fixture registry begins an immediate transaction before calling the simulator and summarizing its journal. Other workers wait through that work. The busy timeout is 30 seconds, while the subprocess can run for 120 seconds.

Before reusing this mechanism for parallel matrices, claim a cell in a short transaction and finalize it in a second one. Test concurrent workers and recovery after a worker exits.

*Source review. Worker contention was not benchmarked.* [Registry transaction](src/finmath/experiments/registry.py#L152) · [Simulator timeout](src/finmath/experiments/market_fixture.py#L359)

### E05 · Medium · Full-scale evidence stresses both the filesystem and verifier memory

One full BS run with order diagnostics wrote 2,501 JSON files totalling 57,178,693 bytes. At the same horizon, 1,000 cells create **2,501,000 files** over the matrix. Freeze verification also retains the source bytes and parses the whole JSON into memory. Complete contract evidence alone has 3,962,000 outcome records.

Benchmark peak memory and I/O using representative cells. Evaluate a journal sink that writes chunks and independently hashed per-cell evidence that the validator can stream. Preserve day identity and recoverability.

*One cell measured. Matrix counts are projections. Full-scale resource use remains unmeasured.* [Journal sink](crates/market-sim/src/infrastructure/journal.rs#L38) · [Source read](src/finmath/market_handoff.py#L419) · [Full-source verification](src/finmath/market_handoff.py#L1015)

### E06 · Medium · Cohort valuation repeats the live-contract scan for every hedger

The simulation requests P&L per hedger. Each request validates all live marks and scans the contracts again. A release exporter probe with only hedgers, two days and a two-day tenor took median 12.36, 78.90 and 445.54 ms for 1,000, 2,000 and 4,000 hedgers. These are local end-to-end timings over three repetitions after warm-up.

Validate marks once and accumulate signed option values by participant in one pass. Check lifetime and observed P&L parity against the current ledger.

*Source review and scale probe.* [Cohort loop](crates/market-sim/src/application/simulation.rs#L402) · [Per-agent valuation](crates/market-sim/src/domain/accounting/ledger.rs#L482)

### E07 · Medium · Kaggle submission recovery needs a path for confirmed rejection

A pending marker is written before `kernels push`. CLI failures and local launch errors leave it unconfirmed. Recovery requires a remote version, which a pre-dispatch failure cannot supply.

Preserve duplicate-submission protection and distinguish definite local failure from ambiguous remote acceptance. Surface a safe diagnostic and an explicit reconciliation path for each case.

*Source review and mocked lifecycle tests. Live Kaggle behavior was outside this audit.* [Submission](src/finmath/kaggle_kernel.py#L688) · [Recovery](src/finmath/kaggle_kernel.py#L724) · [Lifecycle tests](tests/test_kaggle_kernel.py#L501)

## Architecture, CI and release

### C01 · Medium · Research rules have multiple independent implementations

Training preflight, selection, handoff and freeze each encode parts of the grid, seed ranges, recipe or baseline. Kernel staging compares only a subset with the committed protocol. A production trainer also imports model, optimization and writing functions from the fixture module.

Give research stages a versioned protocol reader and move shared training numerics behind a production interface used by the fixture. The funding and freeze discrepancies in D05 and V05 provide concrete regression cases.

*Source review.* [Preflight constants](src/finmath/training/preflight.py#L17) · [Selection grid](src/finmath/validation_selection.py#L14) · [Staging checks](src/finmath/kaggle_kernel.py#L232) · [Trainer imports](src/finmath/training/kaggle_train.py#L21)

### C02 · Medium · Python CI skips the actual neural optimization and several numerical checks

The workflow installs the release group. PyTorch is optional, and the default pytest expression excludes training. The CI-equivalent local run passed 931 tests, with 11 skips and one deselection. Installing the locked training group and enabling all markers passed 951 tests.

Add a CPU job that runs the bounded training fixture, risk tests and checkpoint/order parity check. GPU access is unnecessary for these controls.

*Reproduced.* [CI job](.github/workflows/ci.yml#L59) · [Pytest selection](pyproject.toml#L48) · [Training test import](tests/training/test_kaggle_train.py#L19) · [Parity verifier](scripts/verify_checkpoint_order_parity.py)

### C03 · Medium · The Rust compiler used to produce research artifacts is unpinned

Rust CI updates to the current stable channel. Research smoke builds with the runner's installed toolchain. Cargo.lock pins crates. It leaves the compiler choice to each environment, so rebuilding an executable digest later requires information outside the source tree.

Pin the release toolchain across both workflows and record compiler, target and build profile with the artifact.

*Source review. No compiler-induced numerical difference was established.* [Rust checks](.github/workflows/rust-checks.yml#L42) · [Research smoke](.github/workflows/research-smoke.yml#L30) · [Executable provenance](src/finmath/experiments/registry.py#L248)

### C04 · Medium · Submission packaging checks file structure more thoroughly than research content

The local packager accepted a scenario containing `NaN` and a one-column results table containing `hello`. Published asset hashes prove byte identity. They cannot establish that the scenario is runnable or the table came from the approved analysis.

Validate finite scenario fields against the simulator contract and define the public table schema and its link to the approved analysis. Publication CI separately opens both PDFs using Poppler.

*Reproduced locally.* [Scenario and table checks](scripts/package_research_release.py#L44) · [Package assembly](scripts/package_research_release.py#L70) · [Publication checks](.github/workflows/research-release.yml#L27)

### C05 · Low · The high-precision finance oracle is difficult to refresh independently

The checked-in extreme-value fixture names mpmath 1.3.0, its integral and precision checks. The repository has no executable generator for those rows.

Retain a development-only reference generator and its invocation. Verify that it regenerates the values at both declared precisions.

*Source review.* [Fixture provenance](tests/fixtures/black-scholes-finite-extremes.json#L2) · [Consumer](tests/finance/test_black_scholes.py)

### C06 · Low · Some onboarding material describes an older workflow

The accounting guide calls Python/DL reference reconciliation pending, although the finance guide and Rust integration test already cover shared booked cash flows. The checkpoint instructions still direct readers to another source checkout. The sample Kaggle metadata uses an unversioned dataset slug, whereas the generated training job pins the dataset version and supplies accelerator/image metadata.

Point to the local parity command, describe the actual remaining coverage, and derive the metadata example from the supported generator.

*Source review. The local parity command passed.* [Accounting guide](docs/architecture/accounting.md#L40) · [Finance reference](docs/finance-reference.md#L173) · [Checkpoint guide](docs/architecture/strategy-integration.md#L95) · [Kaggle example](kaggle/templates/kernel-metadata.json.example#L10) · [Metadata generator](src/finmath/kaggle_kernel.py#L210)

### C07 · Low · Some validation commands can hide a failure or omit a dependency

Both four-job shell loops use `|| break`. A failed stage stops iteration, but the loop returns status zero. The research freeze guide also uses `uv run --no-sync`, although reading the pinned replay dataset requires NumPy from the release group.

Preserve the failing exit status in the batch recipe and use the locked release-group command from the training guide.

*Shell behavior reproduced. Dependency confirmed by source review.* [Batch loops](docs/validation-workflow.md#L28) · [Freeze command](docs/freeze-fixture.md#L64) · [Replay reader](src/finmath/data_release.py#L169) · [Working command](docs/kaggle-training-workflow.md#L101)

### C08 · Low · The architecture guide mixes proposed paths with current entry points

The blueprint lists `tests/trading_day.rs` and `tests/replay.rs`, and assigns default run wiring to `lib.rs`. The library exports modules. The example creates the journal and wires the policy, shock source and simulation.

Keep the historical design, but link its responsibilities to the actual entry points from the documentation index.

*Source review.* [Proposed tree](docs/architecture/blueprint.md#L14) · [Library](crates/market-sim/src/lib.rs#L3) · [Executable](crates/market-sim/examples/run_scenario.rs#L15)

### C09 · Medium · Handoff and freeze verification depend on one another

Handoff imports freeze helpers and calls the freeze loader. The loader imports interactive proof verification back from handoff. The cell CLI reaches into four private handoff helpers. This makes changes to evidence formats affect the writer, verifier and CLI together.

Move the versioned evidence readers and pure checks behind a public module used by both stages. Keep orchestration and filesystem publication in their existing entry points.

*Source review.* [Handoff imports](src/finmath/market_handoff.py#L22) · [Freeze callback](src/finmath/freeze_fixture.py#L192) · [Cell helper imports](scripts/prepare_market_cell.py#L8)

## Coverage and verification

A short local check reproduces the contract count in V04. The journal includes both burn-in and observed days. Each eligible settlement identifies one contract.

```sh
work=$(mktemp -d)
cargo run --release --locked -p market-sim --example run_scenario -- \
  crates/market-sim/tests/fixtures/integrated-scenario.json bs "$work/journal" --hedge-orders
python3 - "$work/journal" <<'PYTHON'
import json
import sys
from pathlib import Path

ids = set()
for day in Path(sys.argv[1]).glob("*.json"):
    for posting in json.loads(day.read_bytes())["postings"]:
        if posting["type"] == "call_settlement":
            contract = posting["contract"]
            if contract["issued_at"] >= 500 and contract["expires_at"] <= 2500:
                ids.add(contract["id"])
print(len(ids))  # 3962
PYTHON
```

| Primary review area | Tracked files | Scope |
| --- | ---: | --- |
| Rust simulator | 42 | Workspace and crate manifests, lockfile, domain, application, infrastructure, examples, benchmarks, tests and fixtures |
| Training, Kaggle and handoff | 41 | 18 Python modules, three scripts, five templates and 15 test modules |
| Research calculations and tools | 46 | Finance, calibration, data, metrics, statistics, registry, release tooling, configuration, examples, tests and reference fixtures |
| Repository, protocol and documentation | 56 | Workflows, contribution and build files, Python lockfile, settings script, protocol, guides, literature notes, Excalidraw, PNG and SVG assets |
| **Total** | **185** | Inventory from `git ls-files` at the audited commit |

| Local check | Result |
| --- | --- |
| CPython 3.12.14, uv 0.13.9, locked release group, default pytest selection | 931 passed, 11 skipped, one deselected |
| Locked training group, PyTorch 2.15.0, all pytest markers enabled | 951 passed |
| Rust 1.100.1, locked offline workspace tests | 106 passed. One externally supplied checkpoint test was ignored by default and passed separately with a freshly trained synthetic checkpoint. |
| Ruff format and lint, Cargo format and Clippy on all targets with warnings denied | Passed |
| Offline research demo | All 40 requested fixture cells completed. The results table matched the README and both published hedge SVGs reproduced. |
| Full BS fixture with hedge-order diagnostics | 2,500 days, terminal close 10,155 ticks, 3,962 eligible settled contracts |
| Checkpoint and order reference | Python regenerated the checked-in expectations in memory. Rust passed the external comparison on 35 additional observations. |

The scope was the tracked snapshot, including fixtures, generated reference assets and lockfiles. The external FRED snapshot, a live Kaggle GPU job, the private final-test manifest, the full research matrices and GitHub release publication were outside the local checks. All numerical examples in this audit use synthetic inputs.
