"""Run the frozen BS market grid and evaluate its winner on isolated holdout seeds."""

# AI assistance: OpenAI Codex (calibration orchestration and validation).
import argparse
import csv
import json
import math
import shutil
import subprocess
from collections.abc import Iterator
from itertools import pairwise, product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import finmath
from finmath.calibration.objective import evaluate_holdout, rank_candidates
from finmath.data.sp500 import ACF_LAGS, FRED_SNAPSHOT_SHA256, describe_returns
from finmath.data_release import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs/calibration/bs-reference.json"
MULTIPLIERS = {"half": 0.5, "base": 1.0, "double": 2.0}
RETURN_COUNTS = {"calibration": 1509, "holdout": 752}
CLOSE_COLUMNS = ["seed", "step", "close_ticks", "annualized_volatility"]


def generator_commit(root: Path) -> str:
    status = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            "scripts/run_market_calibration.py",
            "src/finmath",
            "configs/calibration",
        ],
        cwd=root,
        text=True,
    )
    if status:
        raise ValueError(f"calibration generator has local changes:\n{status.rstrip()}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def candidate_grid(base: dict) -> Iterator[tuple[str, dict]]:
    for (public_name, public), (private_name, private) in product(MULTIPLIERS.items(), repeat=2):
        shock_scales = {
            name: value * (public if name == "public_fundamental" else private)
            for name, value in base["shock_scales"].items()
        }
        yield f"public-{public_name}-private-{private_name}", {**base, "shock_scales": shock_scales}


def summarize_closes(
    rows: Iterator[list[str]], seeds: list[str], burn_in: int, horizon: int, config_sha256: str
) -> dict:
    if next(rows, None) != CLOSE_COLUMNS:
        raise ValueError("unexpected close export columns")
    summaries = {}
    for seed in seeds:
        closes = []
        for expected_step in range(burn_in, burn_in + horizon + 1):
            row = next(rows, None)
            if row is None or len(row) != 4:
                raise ValueError(
                    f"missing or malformed close for seed {seed}, step {expected_step}"
                )
            actual_seed, step, close, sigma = row
            sigma = float(sigma)
            if actual_seed != seed or int(step) != expected_step or int(close) <= 0:
                raise ValueError(f"unexpected close for seed {seed}, step {expected_step}")
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError(
                    f"invalid observed volatility for seed {seed}, step {expected_step}"
                )
            closes.append(math.log(int(close)))
        returns = [right - left for left, right in pairwise(closes)]
        summary = describe_returns(returns)
        for field in ("acf_log_returns", "acf_absolute_log_returns"):
            summary[field] = {str(lag): value for lag, value in summary[field].items()}
        summaries[seed] = {**summary, "config_sha256": config_sha256}
    if next(rows, None) is not None:
        raise ValueError("unexpected trailing close export rows")
    return summaries


def run_scenario(
    exporter: Path, config: Path, seed_file: Path, seeds: list[str], days: int
) -> dict:
    burn_in = read_json(config)["burn_in_days"]
    config_sha256 = sha256_file(config)
    command = [exporter.resolve(), config, seed_file, "--observed-days", str(days)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        summaries = summarize_closes(csv.reader(proc.stdout), seeds, burn_in, days, config_sha256)
        if proc.wait():
            raise ValueError(f"exporter exited with status {proc.returncode} for {config.name}")
    if sha256_file(config) != config_sha256:
        raise ValueError(f"configuration changed during export: {config}")
    return summaries


def seeds_for(action: str, protocol: dict) -> list[str]:
    first, last = protocol["seed_ranges_inclusive"]["calibration"]
    split = protocol["calibration_holdout_first_seed"]
    if (first, split, last) != (10000, 10050, 10099):
        raise ValueError("the frozen grid expects fit 10000–10049 and holdout 10050–10099")
    seeds = range(first, split) if action == "fit" else range(split, last + 1)
    return [str(seed) for seed in seeds]


def check_reference_scenario(base: dict, protocol: dict) -> None:
    expected = {
        "population": protocol["population"],
        "burn_in_days": protocol["burn_in_days"],
        "observed_days": protocol["observed_days"],
        "trading_days_per_year": protocol["trading_days_per_year"],
        "one_way_commission": protocol["c0"],
        "annual_funding_rate": protocol["funding_rate"],
        "observed_volatility_model": protocol["observation_volatility"]["model_id"],
        "initial_annualized_volatility": protocol["observation_volatility"][
            "initial_annualized_sigma"
        ],
    }
    for key, value in expected.items():
        if base[key] != value:
            raise ValueError(f"reference scenario differs from the protocol for {key}")
    if base["call"]["maturity_days"] != protocol["call"]["maturity_days"]:
        raise ValueError("reference call maturity differs from the protocol")


def fit_grid(args: argparse.Namespace, stage: Path, meta: dict, seeds: list[str]) -> None:
    base = read_json(BASE_CONFIG)
    candidates_dir = stage / "candidates"
    candidates_dir.mkdir()
    candidates, failures = {}, {}
    for name, config in candidate_grid(base):
        config_path = candidates_dir / f"{name}.json"
        write_json(config_path, config)
        try:
            candidates[name] = run_scenario(
                args.exporter,
                config_path,
                stage / "seeds.json",
                seeds,
                RETURN_COUNTS["calibration"],
            )
        except ValueError as error:
            failures[name] = str(error)
    grid = {"seeds": seeds, "candidates": candidates}
    selection = rank_candidates(meta, grid, protocol=args.protocol) if candidates else {}
    if selection.get("selected") is None:
        raise ValueError(f"no complete grid candidate: {failures | selection.get('failures', {})}")
    selection["failures"].update(failures)
    shutil.copyfile(
        candidates_dir / f"{selection['selected']}.json", stage / "simulation-config.json"
    )
    write_json(stage / "grid-results.json", grid)
    write_json(stage / "selection.json", selection)


def return_acf(target: dict, summaries: dict) -> dict:
    return {
        "target": target["acf_log_returns"],
        "simulated_mean": {
            lag: fmean(summary["acf_log_returns"][str(lag)] for summary in summaries.values())
            for lag in ACF_LAGS
        },
    }


def check_holdout(
    args: argparse.Namespace, stage: Path, meta: dict, seeds: list[str], provenance: dict
) -> None:
    fit = args.fit
    if read_json(fit / "provenance.json") != provenance:
        raise ValueError("holdout requires the same fit protocol, exporter and source commit")
    selection = read_json(fit / "selection.json")
    config_path = stage / "simulation-config.json"
    shutil.copyfile(fit / "simulation-config.json", config_path)
    if sha256_file(config_path) != selection["selected_config_sha256"]:
        raise ValueError("fit configuration bytes differ from the ranked winner")
    summaries = run_scenario(
        args.exporter, config_path, stage / "seeds.json", seeds, RETURN_COUNTS["holdout"]
    )
    results = {"candidate": selection["selected"], "seeds": seeds, "simulations": summaries}
    report = evaluate_holdout(meta, results, selection, protocol=args.protocol)
    fit_summaries = read_json(fit / "grid-results.json")["candidates"][selection["selected"]]
    write_json(stage / "holdout-results.json", results)
    write_json(stage / "holdout.json", report)
    write_json(
        stage / "calibration.json",
        {
            "selection": selection,
            "holdout": report,
            "source": meta["source"],
            "periods": {"calibration": "2017–2022", "holdout": "2023–2025"},
            "observed_volatility": read_json(args.protocol)["observation_volatility"],
            "parameters": {
                "estimated_shock_scales": read_json(config_path)["shock_scales"],
                "shock_scale_units": "dimensionless log-price or private signal increments",
                "scenario_assumptions": "Other market parameters in simulation-config.json",
                "literature": "Heterogeneous agents and volatility clustering, refs. in #3",
            },
            "acf_log_returns": {
                "calibration": return_acf(meta["splits"]["calibration"], fit_summaries),
                "holdout": return_acf(meta["splits"]["holdout"], summaries),
            },
            "provenance": provenance,
        },
    )


def run(args: argparse.Namespace) -> None:
    if Path(finmath.__file__).resolve().parent != ROOT / "src/finmath":
        raise ValueError("calibration requires the finmath package from this checkout")
    commit = generator_commit(ROOT)
    protocol = read_json(args.protocol)
    if protocol.get("status") != "approved" or protocol.get("team_review_completed") is not True:
        raise ValueError("research calibration requires the team-approved #1 protocol")
    check_reference_scenario(read_json(BASE_CONFIG), protocol)
    seeds = seeds_for(args.action, protocol)
    meta = read_json(args.reference)
    if meta["source"]["raw_sha256"] != FRED_SNAPSHOT_SHA256:
        raise ValueError("reference metadata must be from the pinned #4 FRED snapshot")
    split = "calibration" if args.action == "fit" else "holdout"
    if meta["splits"][split]["return_count"] != RETURN_COUNTS[split]:
        raise ValueError(f"the {split} split must contain {RETURN_COUNTS[split]} returns")
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    provenance = {
        "generator_commit": commit,
        "exporter_sha256": sha256_file(args.exporter),
        "protocol_sha256": sha256_file(args.protocol),
        "reference_metadata_sha256": sha256_file(args.reference),
        "base_config_sha256": sha256_file(BASE_CONFIG),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        write_json(stage / "seeds.json", seeds)
        write_json(stage / "provenance.json", provenance)
        if args.action == "fit":
            fit_grid(args, stage, meta, seeds)
        else:
            check_holdout(args, stage, meta, seeds, provenance)
        if generator_commit(ROOT) != commit:
            raise ValueError("calibration generator HEAD changed during the run")
        stage.rename(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("fit", "holdout"):
        command = actions.add_parser(action)
        for name in ("exporter", "protocol", "reference", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
        if action == "holdout":
            command.add_argument("--fit", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Calibration run failed: {error}\n")


if __name__ == "__main__":
    main()
