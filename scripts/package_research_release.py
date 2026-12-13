"""Assemble the public research release from reviewed submission files."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from sys import float_info
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("report.pdf", "slides.pdf", "results.csv", "scenario.json")
EVIDENCE = ("provenance.json", "analysis.json")
RESULTS_COLUMNS = (
    "hypothesis_id",
    "endpoint",
    "contrast",
    "alternative",
    "n_seeds",
    "estimate",
    "statistic",
    "p_raw",
    "p_adjusted",
    "t_ci_lower",
    "t_ci_upper",
    "bootstrap_ci_lower",
    "bootstrap_ci_upper",
    "estimable",
    "rejected",
)


def finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text}")
    return value


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field {key!r}")
        obj[key] = value
    return obj


def read_object(data: bytes, name: str) -> dict:
    try:
        value = json.loads(
            data,
            parse_float=finite_float,
            parse_constant=finite_float,
            object_pairs_hook=unique_fields,
        )
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name} must contain a nonempty JSON object")
    return value


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_provenance(path: Path) -> dict:
    provenance = read_object(path.read_bytes(), path.name)
    commit = provenance.get("experiment_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("experiment_commit must be a full Git commit SHA")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    pins = {}
    for name in ("dataset", "model"):
        pin = provenance.get(name)
        if not isinstance(pin, dict) or not all(
            isinstance(pin.get(key), str) and pin[key].strip() for key in ("id", "version")
        ):
            raise ValueError(f"{name} needs an artifact id and version")
        if not isinstance(pin.get("sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", pin["sha256"]
        ):
            raise ValueError(f"{name} needs a SHA256 digest")
        pins[name] = {key: pin[key] for key in ("id", "version", "sha256")}
    for name in ("analysis", "scenario"):
        if sha256_file(path.with_name(f"{name}.json")) != provenance.get(f"{name}_sha256"):
            raise ValueError(f"{name}.json SHA256 differs from the submission provenance")
    pins["analysis_sha256"] = provenance["analysis_sha256"]
    return {"experiment_commit": commit, **pins}


def validate_scenario(path: Path) -> None:
    scenario = read_object(path.read_bytes(), path.name)
    for field in ("instrument", "population", "limits", "call"):
        if not isinstance(scenario.get(field), dict):
            raise ValueError(f"scenario.json: {field} must be an object")
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--locked",
            "-p",
            "market-sim",
            "--example",
            "validate_scenario",
            "--",
            str(path.resolve()),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"scenario.json failed simulator validation: {result.stderr.strip()}")


def require_fields(actual: dict, expected: dict, context: str) -> None:
    for field, value in expected.items():
        received = actual.get(field)
        if type(received) is not type(value) or received != value:
            raise ValueError(f"analysis.json: {context} requires {field}={value!r}")


def number(value: object, field: str) -> float | int:
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise ValueError(f"analysis.json: {field} must be a finite number")
    return value


def interval_bounds(interval: dict, method: str, level: float) -> tuple:
    require_fields(
        interval, {"method": method, "level": level, "coverage_type": "marginal"}, method
    )
    if type(interval.get("degenerate")) is not bool:
        raise ValueError(f"analysis.json: {method} degenerate must be a boolean")
    lower, upper = interval["lower"], interval["upper"]
    # A degenerate t-test has no t interval. A degenerate bootstrap has equal finite bounds.
    if method == "student-t" and interval.get("degenerate") is True:
        if lower is None and upper is None:
            return lower, upper
        raise ValueError("analysis.json: degenerate t interval must have null bounds")
    if number(lower, f"{method} lower") > number(upper, f"{method} upper"):
        raise ValueError(f"analysis.json: {method} interval bounds are reversed")
    return lower, upper


def hypothesis_row(result: dict, hypothesis: dict, protocol: dict) -> list[str]:
    hypothesis_id = hypothesis["id"]
    n_seeds = protocol["market_replications"]
    alpha = protocol["alpha"]
    require_fields(
        result,
        {
            "hypothesis_id": hypothesis_id,
            "endpoint": hypothesis["endpoint"],
            "contrast": hypothesis["contrast"],
            "alternative": hypothesis["alternative"],
            "n_seeds": n_seeds,
            "df": n_seeds - 1,
            "alpha": alpha,
        },
        hypothesis_id,
    )
    estimate = number(result["estimate"], "estimate")
    estimable = result["estimable"]
    if type(estimable) is not bool:
        raise ValueError("analysis.json: estimable must be a boolean")
    statistic = result["statistic"]
    if estimable:
        number(statistic, "statistic")
    elif statistic is not None:
        raise ValueError("analysis.json: non-estimable statistic must be null")
    p_raw = number(result["p_raw"], "p_raw")
    p_adjusted = number(result["p_adjusted"], "p_adjusted")
    if not 0 <= p_raw <= p_adjusted <= 1 or (not estimable and p_raw != 1):
        raise ValueError("analysis.json: invalid raw or adjusted p-value")
    rejected = estimable and p_adjusted < alpha
    require_fields(result, {"rejected": rejected}, hypothesis_id)
    t_bounds = interval_bounds(result["t_ci"], "student-t", protocol["ci_level"])
    bootstrap_bounds = interval_bounds(
        result["bootstrap_ci"], "seed-block-percentile-bootstrap", protocol["ci_level"]
    )
    return [
        hypothesis_id,
        result["endpoint"],
        result["contrast"],
        result["alternative"],
        str(n_seeds),
        str(estimate),
        "" if statistic is None else str(statistic),
        str(p_raw),
        str(p_adjusted),
        *("" if bound is None else str(bound) for bound in (*t_bounds, *bootstrap_bounds)),
        str(estimable).lower(),
        str(rejected).lower(),
    ]


def read_release_analysis(path: Path, experiment_commit: str) -> tuple[dict, list[list[str]]]:
    protocol_bytes = subprocess.check_output(
        ["git", "show", f"{experiment_commit}:research/protocol-v1.json"]
    )
    protocol = read_object(protocol_bytes, "experiment protocol")
    if protocol.get("status") != "approved" or protocol.get("team_review_completed") is not True:
        raise ValueError("experiment protocol needs team approval")
    manifest = protocol.get("final_test_seed_manifest")
    if not isinstance(manifest, dict) or manifest.get("used_for_runs") is not True:
        raise ValueError("experiment protocol requires final_test_seed_manifest.used_for_runs=true")
    analysis = read_object(path.read_bytes(), path.name)
    try:
        protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
        seed_manifest_sha = manifest["sha256"]
        require_fields(
            analysis,
            {
                "analysis_mode": "final",
                "protocol_sha256": protocol_sha,
                "seed_manifest_sha256": seed_manifest_sha,
                "n_seeds": protocol["market_replications"],
                "alpha": protocol["alpha"],
                "ci_level": protocol["ci_level"],
                "multiple_testing": protocol["multiple_testing"],
                "bootstrap_unit": protocol["bootstrap"]["unit"],
                "bootstrap_resamples": protocol["bootstrap"]["resamples"],
                "bootstrap_seed": protocol["bootstrap"]["seed"],
            },
            "final inference",
        )
        require_fields(protocol, {"multiple_testing": "holm-3-hypotheses"}, "experiment protocol")
        hypotheses = protocol["hypotheses"]
        if [item["id"] for item in hypotheses] != ["H1", "H2", "H3"]:
            raise ValueError("experiment protocol must specify H1, H2 and H3")
        results = analysis["hypotheses"]
        if not isinstance(results, list) or len(results) != len(hypotheses):
            raise ValueError("analysis.json: expected one row each for H1, H2 and H3")
        rows = [
            hypothesis_row(result, hypothesis, protocol)
            for result, hypothesis in zip(results, hypotheses, strict=True)
        ]
        running_max = 0.0
        for rank, result in enumerate(sorted(results, key=lambda row: row["p_raw"])):
            running_max = max(running_max, (len(results) - rank) * result["p_raw"])
            if result["p_adjusted"] != min(1.0, running_max):
                raise ValueError(
                    f"analysis.json: {result['hypothesis_id']} p_adjusted "
                    "differs from Holm correction"
                )
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"analysis.json: incomplete or invalid final inference: {exc}") from exc
    return {"protocol_sha256": protocol_sha, "seed_manifest_sha256": seed_manifest_sha}, rows


def validate_table(path: Path, expected_rows: list[list[str]]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, []) != list(RESULTS_COLUMNS):
            raise ValueError("results.csv header differs from the release schema")
        for expected in expected_rows:
            if next(rows, None) != expected:
                hypothesis = expected[0]
                raise ValueError(
                    f"results.csv does not match the reviewed analysis for {hypothesis}"
                )
        if next(rows, None) is not None:
            raise ValueError("results.csv contains extra records")


def require_regular_files(source: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular submission file: {name}")


def export_results(source: Path, output: Path) -> None:
    require_regular_files(source, ("scenario.json", *EVIDENCE))
    provenance = read_provenance(source / "provenance.json")
    _, rows = read_release_analysis(source / "analysis.json", provenance["experiment_commit"])
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(RESULTS_COLUMNS)
        writer.writerows(rows)


def package(source: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError(f"choose a new output directory: {output}")
    require_regular_files(source, (*ASSETS, *EVIDENCE))
    release_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        for name in (*ASSETS, *EVIDENCE):
            shutil.copyfile(source / name, staged / name)
        provenance = read_provenance(staged / "provenance.json")
        analysis_pins, rows = read_release_analysis(
            staged / "analysis.json", provenance["experiment_commit"]
        )
        validate_table(staged / "results.csv", rows)
        validate_scenario(staged / "scenario.json")
        for name in ("report.pdf", "slides.pdf"):
            with (staged / name).open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError(f"{name} has no PDF header")
        for name in EVIDENCE:
            (staged / name).unlink()
        manifest = {
            "schema_version": 2,
            "release_commit": release_commit,
            "analysis": {"sha256": provenance.pop("analysis_sha256"), **analysis_pins},
            **provenance,
            "files_sha256": {name: sha256_file(staged / name) for name in ASSETS},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("research/submission"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="assemble a new release directory")
    mode.add_argument("--export-results", type=Path, help="write the H1–H3 table to a new CSV")
    args = parser.parse_args()
    try:
        if args.export_results is not None:
            export_results(args.source, args.export_results)
        else:
            package(args.source, args.output)
    except (csv.Error, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Research submission failed: {exc}\n")
