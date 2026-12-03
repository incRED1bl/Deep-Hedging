#!/usr/bin/env bash
set -euo pipefail

# Optional dependencies may skip tests in the default suite. Require both here.
python -c 'import numpy, torch'
python -m pytest -m '' \
  tests/test_kaggle_kernel.py::test_staged_fixture_runs_when_torch_is_available \
  tests/test_kaggle_kernel.py::test_runtime_probe_runs_research_gate_from_committed_zip \
  tests/training/test_kaggle_train.py \
  tests/training/test_mlp_risk.py
python scripts/verify_checkpoint_order_parity.py
