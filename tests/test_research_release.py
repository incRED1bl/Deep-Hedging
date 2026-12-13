"""Check the allowlisted publication bundle and its provenance."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGER = ROOT / "scripts" / "package_research_release.py"
SCENARIO = ROOT / "crates/market-sim/tests/fixtures/simulation-config.json"
RESULTS = (
    "hypothesis_id,endpoint,contrast,alternative,n_seeds,estimate,statistic,"
    "p_raw,p_adjusted,t_ci_lower,t_ci_upper,bootstrap_ci_lower,bootstrap_ci_upper,"
    "estimable,rejected\n"
    "H1,annualized_realized_volatility,dl-minus-bs-at-c0,less,50,-0.1,-3.0,"
    "0.01,0.03,-0.2,-0.05,-0.2,-0.05,true,true\n"
    "H2,executed_shares_per_day,dl-minus-bs-at-c0,less,50,-0.1,-3.0,"
    "0.01,0.03,-0.2,-0.05,-0.2,-0.05,true,true\n"
    "H3,volatility_gap_slope_per_c0,mean-within-seed-ols-slope,less,50,-0.1,-3.0,"
    "0.01,0.03,-0.2,-0.05,-0.2,-0.05,true,true\n"
)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def submission(tmp_path):
    return make_submission(tmp_path, used_for_runs=True)


def make_submission(tmp_path, **manifest_fields):
    # Use a temporary repository so the tests work in shallow PR checkouts and archives.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    protocol_path = tmp_path / "research" / "protocol-v1.json"
    protocol_path.parent.mkdir()
    protocol = json.loads((ROOT / "research" / "protocol-v1.json").read_text())
    # This approval and seed digest belong only to the synthetic publication fixture.
    protocol.update(status="approved", team_review_completed=True)
    manifest = protocol["final_test_seed_manifest"]
    manifest.pop("used_for_runs", None)
    manifest.update(sha256="b" * 64, **manifest_fields)
    write_json(protocol_path, protocol)
    subprocess.run(["git", "add", str(protocol_path)], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "Fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    source = tmp_path / "research" / "submission"
    source.mkdir(parents=True)
    for name in ("report.pdf", "slides.pdf"):
        (source / name).write_bytes(b"%PDF-1.7\n")
    (source / "results.csv").write_text(RESULTS, encoding="utf-8")
    shutil.copyfile(SCENARIO, source / "scenario.json")
    interval = {"lower": -0.2, "upper": -0.05, "level": 0.95, "coverage_type": "marginal"}
    hypotheses = [
        {
            "hypothesis_id": hypothesis["id"],
            "endpoint": hypothesis["endpoint"],
            "contrast": hypothesis["contrast"],
            "alternative": hypothesis["alternative"],
            "n_seeds": 50,
            "df": 49,
            "estimate": -0.1,
            "statistic": -3.0,
            "p_raw": 0.01,
            "p_adjusted": 0.03,
            "alpha": 0.05,
            "estimable": True,
            "rejected": True,
            "t_ci": dict(interval, method="student-t", degenerate=False),
            "bootstrap_ci": dict(
                interval, method="seed-block-percentile-bootstrap", degenerate=False
            ),
        }
        for hypothesis in protocol["hypotheses"]
    ]
    write_json(
        source / "analysis.json",
        {
            "analysis_mode": "final",
            "protocol_sha256": sha256(protocol_path),
            "seed_manifest_sha256": protocol["final_test_seed_manifest"]["sha256"],
            "n_seeds": 50,
            "alpha": 0.05,
            "ci_level": 0.95,
            "multiple_testing": "holm-3-hypotheses",
            "bootstrap_unit": "whole-market-seed-block",
            "bootstrap_resamples": 20000,
            "bootstrap_seed": 71001,
            "hypotheses": hypotheses,
            "private_diagnostics": {"sample": "internal"},
        },
    )
    pin = {"id": "synthetic", "version": "1", "sha256": "a" * 64}
    provenance = {
        "experiment_commit": commit,
        "model": pin,
        "dataset": pin,
        "analysis_sha256": sha256(source / "analysis.json"),
        "scenario_sha256": sha256(source / "scenario.json"),
        "local_path": "private",
    }
    write_json(source / "provenance.json", provenance)
    return source


def run_packager(source, *arguments):
    return subprocess.run(
        [sys.executable, str(PACKAGER), *(arguments or ("--output", "bundle"))],
        cwd=source.parents[1],
        capture_output=True,
        text=True,
    )


def test_packages_exact_bytes_and_only_public_fields(submission):
    (submission / "private-notes.txt").write_text("internal", encoding="utf-8")
    result = run_packager(submission)
    assert result.returncode == 0, result.stderr
    output = submission.parents[1] / "bundle"
    manifest = json.loads((output / "manifest.json").read_text())
    assets = {"report.pdf", "slides.pdf", "results.csv", "scenario.json"}
    assert {p.name for p in output.iterdir()} == assets | {"manifest.json"}
    assert manifest["release_commit"] == manifest["experiment_commit"]
    assert manifest["schema_version"] == 2
    analysis = json.loads((submission / "analysis.json").read_text())
    assert manifest["analysis"] == {
        "sha256": sha256(submission / "analysis.json"),
        "protocol_sha256": analysis["protocol_sha256"],
        "seed_manifest_sha256": analysis["seed_manifest_sha256"],
    }
    assert "local_path" not in manifest
    for name in assets:
        data = (submission / name).read_bytes()
        assert (output / name).read_bytes() == data
        assert manifest["files_sha256"][name] == hashlib.sha256(data).hexdigest()
    assert run_packager(submission).returncode != 0


@pytest.mark.parametrize(
    ("name", "contents"),
    [
        ("slides.pdf", b"invalid"),
        ("report.pdf", None),
        ("scenario.json", b"[]"),
        ("analysis.json", None),
        ("results.csv", b"hello\nworld\n"),
        ("results.csv", RESULTS.replace("-0.1,-3.0", "-0.2,-3.0", 1).encode()),
        ("results.csv", RESULTS.replace("-0.1,-3.0", "nan,-3.0", 1).encode()),
        ("results.csv", "".join(RESULTS.splitlines(keepends=True)[:-1]).encode()),
        ("provenance.json", b'{"experiment_commit": "unknown"}'),
        ("results.csv", b"policy,volatility\n"),
        ("results.csv", b"policy,volatility\nbs\n"),
    ],
)
def test_invalid_submission_leaves_no_bundle(submission, name, contents):
    path = submission / name
    if contents is None:
        path.unlink()
    else:
        path.write_bytes(contents)
    assert run_packager(submission).returncode != 0
    assert not (submission.parents[1] / "bundle").exists()


def update_pin(source, name):
    provenance_path = source / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance[f"{name}_sha256"] = sha256(source / f"{name}.json")
    write_json(provenance_path, provenance)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initial_annualized_volatility", "NaN"),
        ("initial_annualized_volatility", "1e309"),
        ("observed_days", "0"),
        ("burn_in_days", str(2**32 - 1)),
        ("one_way_commission", "-0.001"),
    ],
)
def test_rejects_scenarios_the_simulator_cannot_read(submission, field, value):
    scenario_path = submission / "scenario.json"
    scenario = json.loads(scenario_path.read_text())
    scenario[field] = "__NUMERIC_VALUE__"
    scenario_path.write_text(json.dumps(scenario).replace('"__NUMERIC_VALUE__"', value))
    update_pin(submission, "scenario")
    result = run_packager(submission)
    assert result.returncode != 0
    assert "scenario.json" in result.stderr
    assert not (submission.parents[1] / "bundle").exists()


@pytest.mark.parametrize("name", ["scenario", "analysis"])
def test_rejects_unreviewed_bytes_even_when_values_match(submission, name):
    path = submission / f"{name}.json"
    path.write_bytes(path.read_bytes() + b"\n")
    result = run_packager(submission)
    assert result.returncode != 0
    assert f"{name}.json SHA256" in result.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("analysis_mode", "fixture"),
        ("protocol_sha256", "c" * 64),
        ("seed_manifest_sha256", "c" * 64),
        ("bootstrap_resamples", 1),
        ("hypotheses", []),
    ],
)
def test_rejects_analysis_outside_the_approved_protocol(submission, field, value):
    analysis_path = submission / "analysis.json"
    analysis = json.loads(analysis_path.read_text())
    analysis[field] = value
    write_json(analysis_path, analysis)
    update_pin(submission, "analysis")
    result = run_packager(submission)
    assert result.returncode != 0
    assert "analysis.json" in result.stderr


def test_exports_the_same_table_the_packager_requires(submission):
    result = run_packager(submission, "--export-results", "generated.csv")
    assert result.returncode == 0, result.stderr
    assert (submission.parents[1] / "generated.csv").read_bytes() == RESULTS.encode()


@pytest.mark.parametrize(
    "manifest_fields",
    [{}, {"used_for_runs": False}, {"used_for_runs": 1}, {"used_for_runs": "true"}],
    ids=["missing", "closed", "number", "string"],
)
@pytest.mark.parametrize(
    ("option", "output"), [("--export-results", "table.csv"), ("--output", "bundle")]
)
def test_requires_seed_release_even_with_matching_digests(
    tmp_path, manifest_fields, option, output
):
    source = make_submission(tmp_path, **manifest_fields)
    result = run_packager(source, option, output)
    assert result.returncode != 0
    assert "final_test_seed_manifest.used_for_runs" in result.stderr
    assert not (tmp_path / output).exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hypothesis_id", "H2"),
        ("estimate", float("nan")),
        ("statistic", True),
        ("p_adjusted", 1.01),
        ("rejected", False),
    ],
)
def test_rejects_malformed_hypothesis_rows(submission, field, value):
    analysis_path = submission / "analysis.json"
    analysis = json.loads(analysis_path.read_text())
    analysis["hypotheses"][0][field] = value
    write_json(analysis_path, analysis)
    update_pin(submission, "analysis")
    result = run_packager(submission)
    assert result.returncode != 0
    assert "analysis.json" in result.stderr
    assert not (submission.parents[1] / "bundle").exists()


@pytest.mark.parametrize("adjusted", [(0.01, 0.03, 0.04), (0.03, 0.06, 0.04)])
def test_rejects_wrong_holm_adjustments_even_when_analysis_is_repinned(submission, adjusted):
    path = submission / "analysis.json"
    analysis = json.loads(path.read_text())
    for row, raw, corrected in zip(
        analysis["hypotheses"], (0.01, 0.03, 0.04), adjusted, strict=True
    ):
        row.update(p_raw=raw, p_adjusted=corrected, rejected=corrected < analysis["alpha"])
    write_json(path, analysis)
    update_pin(submission, "analysis")
    result = run_packager(submission, "--export-results", "table.csv")
    assert result.returncode != 0
    assert "differs from Holm correction" in result.stderr
    assert not (submission.parents[1] / "table.csv").exists()


def test_exports_holm_adjustments_in_hypothesis_order(submission):
    path = submission / "analysis.json"
    analysis = json.loads(path.read_text())
    for row, raw, corrected in zip(
        analysis["hypotheses"], (0.04, 0.01, 0.03), (0.06, 0.03, 0.06), strict=True
    ):
        row.update(p_raw=raw, p_adjusted=corrected, rejected=corrected < analysis["alpha"])
    write_json(path, analysis)
    update_pin(submission, "analysis")
    result = run_packager(submission, "--export-results", "table.csv")
    assert result.returncode == 0, result.stderr
    with (submission.parents[1] / "table.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["hypothesis_id"], row["p_adjusted"], row["rejected"]) for row in rows] == [
        ("H1", "0.06", "false"),
        ("H2", "0.03", "true"),
        ("H3", "0.06", "false"),
    ]


@pytest.mark.parametrize("field", ["t_ci", "bootstrap_ci"])
def test_rejects_non_boolean_interval_degeneracy(submission, field):
    path = submission / "analysis.json"
    analysis = json.loads(path.read_text())
    analysis["hypotheses"][0][field]["degenerate"] = 0
    write_json(path, analysis)
    update_pin(submission, "analysis")
    result = run_packager(submission, "--export-results", "table.csv")
    assert result.returncode != 0
    assert "degenerate must be a boolean" in result.stderr


def test_preserves_undefined_statistic_and_finite_bootstrap_interval(submission):
    analysis_path = submission / "analysis.json"
    analysis = json.loads(analysis_path.read_text())
    analysis["hypotheses"][0].update(
        estimable=False, statistic=None, p_raw=1.0, p_adjusted=1.0, rejected=False
    )
    analysis["hypotheses"][0]["t_ci"].update(degenerate=True, lower=None, upper=None)
    analysis["hypotheses"][0]["bootstrap_ci"].update(degenerate=True, lower=-0.1, upper=-0.1)
    write_json(analysis_path, analysis)
    update_pin(submission, "analysis")
    (submission / "results.csv").write_text(
        RESULTS.replace(
            "-0.1,-3.0,0.01,0.03,-0.2,-0.05,-0.2,-0.05,true,true",
            "-0.1,,1.0,1.0,,,-0.1,-0.1,false,false",
            1,
        )
    )
    result = run_packager(submission)
    assert result.returncode == 0, result.stderr
