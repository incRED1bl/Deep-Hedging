# Documentation

To run the first comparison, start with the [repository quickstart](../README.md#run-the-fixture-comparison). Choose a guide below for the question you want to answer. Language labels identify the language of each linked guide.

| Task | Guide |
| --- | --- |
| Read the validation report and rehearse the presentation | [Report, slides, figures and questions (RU)](defense/README.md) |
| Understand the hypotheses, seeds, commission grid and evaluation window | [Research protocol (RU)](protocol.md) · [Machine-readable design](../research/protocol-v1.json) |
| Run a simulation and inspect its journal | [Strategy integration (EN)](architecture/strategy-integration.md) · [Scenario contracts (EN)](architecture/scenario-contracts.md) |
| Resume fixture runs or inspect a SQLite result | [Experiment registry (EN)](experiment-registry.md) |
| Interpret volatility, executed shares, P&L and paired tests | [Metrics and statistics (RU/EN)](metrics-and-statistics.md) |
| Inspect an individual hedger's executed trades | [Reproducible fixture figures (EN)](research/hedge-diagnostics.md) · [Trained model on validation data (RU)](report/validation-diagnostics.md) |
| Rehearse the ten-minute presentation and check what remains before submission | [Presentation plan (RU)](report/rehearsal.md) |
| Prepare calibration data and select a reference market | [S&P 500 data (RU)](sp500-calibration-data.md) · [Calibration objective (RU)](calibration-objective.md) |
| Prepare model artifacts and choose a checkpoint | [Data and Kaggle (RU)](data-and-kaggle.md) · [Training job (RU)](kaggle-training-workflow.md) · [Selection criteria (RU)](validation-selection.md) · [Four jobs to market handoff (RU)](validation-workflow.md) |
| Check what a research release contains and reproduce its verification | [Research releases (EN)](research-release.md) |

## Inside the simulator

Start with the [current simulator entry points (EN)](architecture/blueprint.md#current-simulator-entry-points) to find the runner, library API and integration tests. The [original architecture proposal (EN)](architecture/blueprint.md#1-project-structure) records the design from issue #2.

Follow trading decisions, order execution and booked cash flows in [Market dynamics (EN)](architecture/market-dynamics.md), [Batch auction (EN)](architecture/batch-auction.md) and [Portfolio accounting (EN)](architecture/accounting.md).

## Research background

The report covers [data and calibration (RU)](report/data-and-calibration.md), [market simulation (RU)](report/market-simulator.md), [models and statistics (RU)](report/models-and-statistics.md) and [deep hedging (RU)](report/deep-hedging.md). For the sources behind the design, see the [annotated bibliography (RU)](research/bibliography.md) and [protocol literature review (RU)](research/literature.md).

## Contributing

Run the [local checks](../CONTRIBUTING.md#continuous-integration) before opening a pull request. See [repository settings (EN)](repository-settings.md) for required status checks and merge rules.
