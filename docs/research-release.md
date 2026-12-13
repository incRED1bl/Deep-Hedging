# Research submission release

A `submission-v*` tag on a reviewed commit in `main` publishes one GitHub Release with
`report.pdf`, `slides.pdf`, `results.csv`, `scenario.json`, and a generated `manifest.json`.
Use a submission tag after another team member reproduces the control run and analysis for
[issue #20](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/issues/20).

## Prepare the submission

Place the approved files under `research/submission/` in the submission PR.
Export the final report and slides to PDF using the authors' original layout.
Include the frozen base configuration as `scenario.json` and the reviewed final
analysis output from #19 as `analysis.json`. Use the final-mode JSON output from
the [registered protocol analysis](metrics-and-statistics.md). The analyzer
writes `protocol_sha256` and `seed_manifest_sha256` after verifying both inputs.
Use a revision that emits both digests. Include the output in the submission PR
after final-test evaluation, when the protocol permits publishing the seed manifest.

The packager checks that the scenario passes the simulator's JSON parser.
Both CSV export and packaging check the final analysis against the team-approved
protocol at `experiment_commit`. That revision must record the [seed release after
the #17 freeze](metrics-and-statistics.md#run-the-final-analysis) with
`final_test_seed_manifest.used_for_runs` set to the JSON boolean `true`.
Both commands recompute the Holm correction across all three hypotheses.

When the team accepts #17, include the release flag, both protocol digest updates
and the matching `is True` assertion in `tests/test_protocol_v1.py` in the same
protocol review. Keep the existing `is False` assertion until then.

Add `provenance.json` in the same directory with these fields.

| Field | Value |
| --- | --- |
| `experiment_commit` | Full 40-character Git SHA of the final-test runner and released protocol used for the reported runs, in the history of the submission commit. The frozen simulator build has its own `source_commit` in the matrix provenance. |
| `dataset.id`, `dataset.version` | Dataset identifier (for example, Kaggle owner/slug) and pinned version as strings. |
| `dataset.sha256` | Lowercase SHA256 of the dataset manifest in the [data release contract](data-and-kaggle.md). |
| `model.id`, `model.version` | Frozen checkpoint identifier and version as strings. |
| `model.sha256` | Lowercase SHA256 of the checkpoint bytes used by the simulator. |
| `scenario_sha256`, `analysis_sha256` | Lowercase SHA256 digests of the exact reviewed `scenario.json` and `analysis.json` bytes. |

Use public identifiers for private artifacts. Review the pins alongside the
independently reproduced control run and analysis. The release manifest records
the analysis, protocol and seed manifest digests. The release bundle contains
the four submission assets and that manifest. Full diagnostics, raw data, model
weights, credentials and local paths stay outside the bundle.

## Export and check the table

From the repository root, with Python 3.12 and Git installed, export the public
table from the reviewed analysis.

```sh
python3.12 scripts/package_research_release.py --export-results research/submission/results.csv
```

The UTF-8 CSV contains exactly three rows in H1, H2, H3 order. The columns are
the hypothesis ID, endpoint, contrast, alternative, seed count, effect estimate,
test statistic, raw and Holm-adjusted p-values, marginal t and seed-block bootstrap
interval bounds, estimability and rejection. The exporter uses full numeric precision,
lowercase booleans and blank cells for undefined statistics or t-interval bounds.
Packaging checks every cell against this projection. Descriptive analyses and
sensitivity results belong in the report.

With the Rust toolchain installed, package the exact reviewed bytes from the
intended submission commit. Cargo builds the scenario validator with `Cargo.lock`.

```sh
python3.12 scripts/package_research_release.py --output dist/submission
```

Choose a fresh destination on each run. The manifest identifies the submission commit separately from the experiment commit.
It records SHA256 hashes of the PDFs, results table, and scenario. A reader can verify the downloaded files with:

```sh
cd dist/submission
python3.12 - <<'PY'
import hashlib
import json
from pathlib import Path

for name, expected in json.loads(Path("manifest.json").read_text())["files_sha256"].items():
    with open(name, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Hash mismatch: {name}")
print("All submission files match the manifest.")
PY
```

## Publish and retry

After the submission PR is merged, tag the reviewed commit, for example `submission-v1.0.0`,
and push that tag. The [release workflow](../.github/workflows/research-release.yml) checks ancestry,
assembles the bundle, and opens both PDFs with Poppler. It compares every uploaded asset digest with the local bundle before publishing.

A failed upload leaves a draft. Rerun the failed workflow to upload missing assets.
A digest mismatch or unexpected extra asset stops publication. Inspect the draft before retrying.
Use a new submission commit and tag for any change to a published release.
