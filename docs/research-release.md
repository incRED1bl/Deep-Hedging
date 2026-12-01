# Research submission release

A `submission-v*` tag on a reviewed commit in `main` publishes one GitHub Release with
`report.pdf`, `slides.pdf`, `results.csv`, `scenario.json`, and a generated `manifest.json`.
Use a submission tag after another team member reproduces the control run and analysis for
[issue #20](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/issues/20).

## Prepare the submission

Place the approved files under `research/submission/` in the submission PR.
Export the final report and slides to PDF using the authors' original layout.
Include the public results table as UTF-8 CSV with unique column names, and the frozen simulation configuration as `scenario.json`.
The release contains the exact reviewed bytes of each file.

Add `provenance.json` in the same directory with these fields:

| Field | Value |
| --- | --- |
| `experiment_commit` | Full 40-character Git SHA of the code used for the reported runs, in the history of the submission commit. |
| `dataset.id`, `dataset.version` | Dataset identifier (for example, Kaggle owner/slug) and pinned version as strings. |
| `dataset.sha256` | Lowercase SHA256 of the dataset manifest in the [data release contract](data-and-kaggle.md). |
| `model.id`, `model.version` | Frozen checkpoint identifier and version as strings. |
| `model.sha256` | Lowercase SHA256 of the checkpoint bytes used by the simulator. |

Use public identifiers for private artifacts. The packager copies only the four named submission files
and the listed provenance fields. Raw data, model weights, credentials, and local paths stay outside the bundle.

## Check the bundle locally

From the intended submission commit, with Python 3.12 and Git installed, run:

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
