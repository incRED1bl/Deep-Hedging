# AI assistance: OpenAI ChatGPT. The reference and simulated statistics are synthetic.
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from finmath.calibration.objective import evaluate, evaluate_holdout, rank_candidates


def snapshot(volatility: float = 0.2) -> dict:
    return {
        "config_sha256": "c" * 64,
        "return_count": 30,
        "annualized_volatility": volatility,
        "daily_volatility": 0.01,
        "log_return_quantiles": {"p05": -0.02, "p95": 0.015},
        "acf_absolute_log_returns": {"1": 0.4, "5": 0.3, "20": 0.2},
    }


def test_uses_equal_seed_weights_and_records_moment_differences() -> None:
    score = evaluate(
        snapshot(), {"10000": snapshot(0.1), "10001": snapshot(0.3)}, ["10000", "10001"]
    )
    assert score["loss"] == pytest.approx(0)
    assert score["simulated_seed_count"] == 2
    assert score["simulated_mean"]["annualized_volatility"] == pytest.approx(0.2)
    assert score["simulated_minus_target"]["abs_return_acf_20"] == pytest.approx(0)


def test_grid_ranks_on_calibration_only() -> None:
    meta = {
        "source": {"raw_sha256": "a" * 64},
        "splits": {"calibration": snapshot(), "holdout": snapshot(0.6)},
    }
    seed = "10000"
    grid = {
        "seeds": [seed],
        "candidates": {
            "second": {seed: snapshot(0.6)},
            "first": {seed: snapshot()},
            "incomplete": {},
        },
    }
    report = rank_candidates(meta, grid)
    assert report["selected"] == "first"
    assert report["failures"] == {
        "incomplete": "candidate must contain one summary per reference-market seed"
    }
    meta["splits"]["holdout"] = None
    assert rank_candidates(meta, grid) == report


def test_undefined_acf_is_a_recorded_failure() -> None:
    reference = snapshot()
    flat_series = deepcopy(reference)
    flat_series["annualized_volatility"] = 0.0
    flat_series["acf_absolute_log_returns"]["1"] = None
    report = rank_candidates(
        {"source": {"raw_sha256": "a" * 64}, "splits": {"calibration": reference}},
        {"seeds": ["10000"], "candidates": {"flat": {"10000": flat_series}}},
    )
    assert report["selected"] is None
    assert report["failures"] == {"flat": "missing or non-finite abs_return_acf_1"}


def test_holdout_requires_the_frozen_selection_and_independent_seeds() -> None:
    meta = {"source": {"raw_sha256": "a" * 64}, "splits": {"holdout": snapshot()}}
    selection = {
        "reference_sha256": "a" * 64,
        "selected": "base",
        "selected_config_sha256": "c" * 64,
        "seeds": ["10000"],
    }
    holdout = {"candidate": "base", "seeds": ["10050"], "simulations": {"10050": snapshot()}}
    assert evaluate_holdout(meta, holdout, selection)["loss"] == pytest.approx(0)
    with pytest.raises(ValueError, match="selected calibration candidate"):
        evaluate_holdout(meta, {**holdout, "candidate": "other"}, selection)
    with pytest.raises(ValueError, match="seeds overlap"):
        evaluate_holdout(meta, {**holdout, "seeds": ["10000"]}, selection)
    with pytest.raises(ValueError, match="same source snapshot"):
        evaluate_holdout(meta, holdout, {**selection, "reference_sha256": "b" * 64})


def test_rejects_noncanonical_seed_aliases() -> None:
    meta = {
        "splits": {"calibration": snapshot(), "holdout": snapshot()},
        "source": {"raw_sha256": "a" * 64},
    }
    summary = snapshot()
    with pytest.raises(ValueError, match="unsigned decimal seed strings"):
        rank_candidates(meta, {"seeds": ["10000", "010000"], "candidates": {"base": {}}})
    selection = rank_candidates(
        meta, {"seeds": ["10000"], "candidates": {"base": {"10000": summary}}}
    )
    with pytest.raises(ValueError, match="unsigned decimal seed strings"):
        evaluate_holdout(
            meta,
            {"candidate": "base", "seeds": ["010000"], "simulations": {"010000": summary}},
            selection,
        )
    with pytest.raises(ValueError, match="one summary per"):
        evaluate(summary, {"010000": summary}, ["10000"])


def test_requires_same_config_across_fit_seeds_and_during_holdout() -> None:
    good, changed = snapshot(), {**snapshot(), "config_sha256": "d" * 64}
    meta = {"source": {"raw_sha256": "a" * 64}, "splits": {"calibration": good, "holdout": good}}
    with pytest.raises(ValueError, match="different base configurations"):
        evaluate(good, {"10000": good, "10001": changed}, ["10000", "10001"])
    selection = rank_candidates(meta, {"seeds": ["10000"], "candidates": {"base": {"10000": good}}})
    with pytest.raises(ValueError, match="SHA256 differs"):
        evaluate_holdout(
            meta,
            {"candidate": "base", "seeds": ["10050"], "simulations": {"10050": changed}},
            selection,
        )


def test_null_summary_does_not_stop_the_grid() -> None:
    seed = "10000"
    meta = {"source": {"raw_sha256": "a" * 64}, "splits": {"calibration": snapshot()}}
    report = rank_candidates(
        meta,
        {"seeds": [seed], "candidates": {"broken": {seed: None}, "valid": {seed: snapshot()}}},
    )
    assert report["selected"] == "valid"
    assert [row["candidate"] for row in report["scores"]] == ["valid"]
    assert report["failures"] == {"broken": "seed 10000: expected a summary object"}


@pytest.mark.parametrize("invalid_digest", [None, "", "a" * 63, "z" * 64])
def test_rank_and_holdout_require_valid_fred_snapshot_digests(invalid_digest: object) -> None:
    good = "a" * 64
    meta = {
        "source": {"raw_sha256": good},
        "splits": {"calibration": snapshot(), "holdout": snapshot()},
    }
    grid = {"seeds": ["10000"], "candidates": {"base": {"10000": snapshot()}}}
    selection = rank_candidates(meta, grid)
    invalid_meta = {**meta, "source": {"raw_sha256": invalid_digest}}
    invalid_selection = {**selection, "reference_sha256": invalid_digest}
    holdout = {"candidate": "base", "seeds": ["10050"], "simulations": {"10050": snapshot()}}
    with pytest.raises(ValueError, match="valid FRED snapshot SHA256"):
        rank_candidates(invalid_meta, grid)
    with pytest.raises(ValueError, match="valid FRED snapshot SHA256"):
        evaluate_holdout(invalid_meta, holdout, invalid_selection)
    with pytest.raises(ValueError, match="valid FRED snapshot SHA256"):
        evaluate_holdout(meta, holdout, invalid_selection)


def _run_cli(
    tmp_path: Path, action: str, *inputs: dict, protocol: Path | None = None
) -> subprocess.CompletedProcess[str]:
    paths = []
    for index, data in enumerate(inputs):
        path = tmp_path / f"{index}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        paths.append(path)
    command = [sys.executable, "-m", "finmath.calibration.objective", action, *paths]
    if protocol is not None:
        command.extend(["--protocol", protocol])
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("action", "fit_seed", "holdout_seed", "invalid_stage"),
    [
        ("rank", "9999", None, "fit"),
        ("rank", "10050", None, "fit"),
        ("rank", "20000", None, "fit"),
        ("holdout", "10000", "10049", "holdout"),
        ("holdout", "10000", "10100", "holdout"),
        ("holdout", "10000", "30000", "holdout"),
        ("holdout", "10051", "10050", "fit"),
        ("holdout", "20000", "10050", "fit"),
    ],
)
def test_research_cli_rejects_seeds_outside_stage(
    tmp_path: Path, action: str, fit_seed: str, holdout_seed: str | None, invalid_stage: str
) -> None:
    meta = {
        "source": {"raw_sha256": "a" * 64},
        "splits": {"calibration": snapshot(), "holdout": snapshot()},
    }
    if action == "rank":
        grid = {"seeds": [fit_seed], "candidates": {"base": {fit_seed: snapshot()}}}
        result = _run_cli(tmp_path, action, meta, grid)
    else:
        selection = {
            "selected": "base",
            "selected_config_sha256": "c" * 64,
            "reference_sha256": "a" * 64,
            "seeds": [fit_seed],
        }
        holdout = {
            "candidate": "base",
            "seeds": [holdout_seed],
            "simulations": {holdout_seed: snapshot()},
        }
        result = _run_cli(tmp_path, action, meta, holdout, selection)
    assert result.returncode == 1
    assert invalid_stage in result.stderr
    assert result.stdout == ""


def test_research_cli_accepts_each_inclusive_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    meta = {
        "source": {"raw_sha256": "a" * 64},
        "splits": {"calibration": snapshot(), "holdout": snapshot()},
    }
    fit_seeds = ["10000", "10049"]
    grid = {"seeds": fit_seeds, "candidates": {"base": {seed: snapshot() for seed in fit_seeds}}}
    rank = _run_cli(tmp_path, "rank", meta, grid)
    assert rank.returncode == 0, rank.stderr
    selection = json.loads(rank.stdout)
    assert selection["seeds"] == fit_seeds
    holdout_seeds = ["10099", "10050"]
    holdout = {
        "candidate": "base",
        "seeds": holdout_seeds,
        "simulations": {seed: snapshot() for seed in holdout_seeds},
    }
    score = _run_cli(tmp_path, "holdout", meta, holdout, selection)
    assert score.returncode == 0, score.stderr
    report = json.loads(score.stdout)
    assert report["seeds"] == holdout_seeds
    assert report["loss"] == 0


def test_cli_reads_namespace_and_split_from_the_supplied_protocol(tmp_path: Path) -> None:
    meta = {"source": {"raw_sha256": "a" * 64}, "splits": {"calibration": snapshot()}}
    protocol = tmp_path / "study.json"
    protocol.write_text(
        json.dumps(
            {
                "seed_ranges_inclusive": {"calibration": [10010, 10089]},
                "calibration_holdout_first_seed": 10040,
            }
        ),
        encoding="utf-8",
    )
    for seed in ("10009", "10040"):
        grid = {"seeds": [seed], "candidates": {"base": {seed: snapshot()}}}
        result = _run_cli(tmp_path, "rank", meta, grid, protocol=protocol)
        assert result.returncode == 1
        assert "[10010, 10039]" in result.stderr


def test_exploratory_score_accepts_fixture_seeds() -> None:
    assert evaluate(snapshot(), {"42": snapshot()}, ["42"])["loss"] == 0


def test_standalone_package_ranks_using_the_bundled_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    package = Path(__file__).resolve().parents[2] / "src/finmath"
    shutil.copytree(package, site / "finmath")
    monkeypatch.setenv("PYTHONPATH", str(site))
    monkeypatch.chdir(tmp_path)
    meta = {"source": {"raw_sha256": "a" * 64}, "splits": {"calibration": snapshot()}}
    grid = {"seeds": ["10000"], "candidates": {"base": {"10000": snapshot()}}}
    result = _run_cli(tmp_path, "rank", meta, grid)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["selected"] == "base"
