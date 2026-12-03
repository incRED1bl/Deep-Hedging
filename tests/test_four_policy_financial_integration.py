"""Fixture-level end-to-end financial audit across all four hedging policies.

These tests exercise ``run_scenario`` on the uncalibrated integration fixture
and prototype neural weights; they verify accounting, volatility, determinism,
and paired common-shock invariants rather than calibrated research outcomes.
"""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from finmath.finance.accounting import Fill, HedgeAccount, Instrument, ShortCall

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates" / "market-sim" / "tests" / "fixtures"
INTEGRATED_SCENARIO = FIXTURES / "integrated-scenario.json"
PROTOTYPE_MODEL = FIXTURES / "prototype-model.json"

BURN_IN_DAYS = 5
OBSERVED_DAYS = 25
TOTAL_DAYS = BURN_IN_DAYS + OBSERVED_DAYS
BAND_WIDTH = "0.05"
AUDITED_HEDGERS = (160, 179, 199)


def _policy_specs() -> dict[str, tuple[str, ...]]:
    return {
        "bs": (),
        "leland": (),
        "band": ("--band-width", BAND_WIDTH),
        "neural": (os.fspath(PROTOTYPE_MODEL),),
    }


def _write_short_scenario(
    path: Path,
    *,
    seed: int,
    one_way_commission: float | None = None,
) -> dict:
    config = json.loads(INTEGRATED_SCENARIO.read_text(encoding="utf-8"))
    config["seed"] = seed
    config["burn_in_days"] = BURN_IN_DAYS
    config["observed_days"] = OBSERVED_DAYS
    if one_way_commission is not None:
        config["one_way_commission"] = one_way_commission
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def _run_policy(
    executable: Path,
    scenario_path: Path,
    method: str,
    journal_dir: Path,
    extra_args: tuple[str, ...] = (),
) -> None:
    subprocess.run(
        [
            os.fspath(executable),
            os.fspath(scenario_path),
            method,
            os.fspath(journal_dir),
            *extra_args,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def _load_journal(journal_dir: Path) -> list[dict]:
    files = sorted(journal_dir.glob("*.json"))
    assert [path.name for path in files] == [f"{step:010d}.json" for step in range(TOTAL_DAYS + 1)]
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


def _make_short_call(contract: dict) -> ShortCall:
    return ShortCall(
        size_shares=contract["size_shares"],
        strike_ticks=contract["strike_ticks"],
        premium_per_share_units=contract["premium_per_share"]["units"],
        issued_at=contract["issued_at"],
        expires_at=contract["expires_at"],
    )


@pytest.fixture(scope="module")
def run_scenario_bin() -> Path:
    if shutil.which("cargo") is None:
        pytest.skip("requires cargo to build run_scenario")
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "-p",
            "market-sim",
            "--example",
            "run_scenario",
            "--message-format=json-render-diagnostics",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    executable = next(
        message["executable"]
        for line in build.stdout.splitlines()
        if (message := json.loads(line)).get("executable")
        and message["target"]["name"] == "run_scenario"
    )
    return Path(executable)


def test_all_four_policies_share_opening_state_and_reproduce_byte_for_byte(
    run_scenario_bin: Path, tmp_path: Path
) -> None:
    scenario_path = tmp_path / "scenario_1701.json"
    _write_short_scenario(scenario_path, seed=1701)

    journals: dict[str, Path] = {}
    for method, extra_args in _policy_specs().items():
        journal_dir = tmp_path / f"journal_{method}"
        _run_policy(run_scenario_bin, scenario_path, method, journal_dir, extra_args)
        journals[method] = journal_dir

    opening_days = {
        method: json.loads((journal_dir / "0000000000.json").read_text(encoding="utf-8"))
        for method, journal_dir in journals.items()
    }
    baseline = opening_days["bs"]
    baseline_meta = baseline["metadata"]
    assert baseline_meta["seed"] == 1701
    assert baseline_meta["observed_volatility_model"] == "rolling_sample_sd_log_returns_20_v1"

    for method, day0 in opening_days.items():
        meta = day0["metadata"]
        assert day0["close_ticks"] == baseline["close_ticks"], method
        assert meta["seed"] == baseline_meta["seed"], method
        assert meta["observed_volatility_model"] == baseline_meta["observed_volatility_model"]
        assert meta["population"] == baseline_meta["population"], method
        assert meta["limits"] == baseline_meta["limits"], method
        assert meta["call"] == baseline_meta["call"], method

    neural_repeat = tmp_path / "journal_neural_repeat"
    _run_policy(
        run_scenario_bin,
        scenario_path,
        "neural",
        neural_repeat,
        (os.fspath(PROTOTYPE_MODEL),),
    )

    first_files = sorted(journals["neural"].glob("*.json"))
    repeat_files = sorted(neural_repeat.glob("*.json"))
    assert [p.name for p in first_files] == [p.name for p in repeat_files]
    assert len(first_files) == TOTAL_DAYS + 1
    for first_path, repeat_path in zip(first_files, repeat_files, strict=True):
        assert first_path.read_bytes() == repeat_path.read_bytes(), first_path.name


def test_rolling_20_day_volatility_matches_independent_python_oracle(
    run_scenario_bin: Path, tmp_path: Path
) -> None:
    scenario_path = tmp_path / "scenario_vol.json"
    config = _write_short_scenario(scenario_path, seed=1701)
    journal_dir = tmp_path / "journal_bs"
    _run_policy(run_scenario_bin, scenario_path, "bs", journal_dir)

    days = _load_journal(journal_dir)
    closes = [day["close_ticks"] for day in days]
    initial_vol = config["initial_annualized_volatility"]
    trading_days = config["trading_days_per_year"]

    for step, day in enumerate(days):
        observed_vol = day["annualized_volatility"]
        assert math.isfinite(observed_vol)
        if step < 20:
            assert observed_vol == pytest.approx(initial_vol, rel=0.0, abs=1e-12)
        else:
            # No-trade days keep close[k] == close[k - 1] and contribute a 0.0 log return.
            window = [math.log(closes[k] / closes[k - 1]) for k in range(step - 19, step + 1)]
            mean = sum(window) / 20.0
            sample_sd = math.sqrt(sum((ret - mean) ** 2 for ret in window) / 19.0)
            expected_vol = sample_sd * math.sqrt(trading_days)
            assert observed_vol == pytest.approx(expected_vol, rel=0.0, abs=1e-12)


def test_independent_python_hedge_account_reconciles_all_four_policies(
    run_scenario_bin: Path, tmp_path: Path
) -> None:
    scenario_path = tmp_path / "scenario_acct.json"
    _write_short_scenario(scenario_path, seed=1701)

    for method, extra_args in _policy_specs().items():
        journal_dir = tmp_path / f"journal_{method}"
        _run_policy(run_scenario_bin, scenario_path, method, journal_dir, extra_args)
        days = _load_journal(journal_dir)

        day0 = days[0]
        meta = day0["metadata"]
        instrument = Instrument(
            cash_decimal_places=meta["cash_decimal_places"],
            tick_value_per_share=meta["tick_value_per_share"]["units"],
            lot_size_micros=meta["lot_size_micros"],
        )
        commission = meta["one_way_commission"]
        funding_rate = meta["annual_funding_rate"]
        days_per_year = meta["trading_days_per_year"]

        for day in days:
            assert math.isfinite(day["annualized_volatility"])
            assert math.isfinite(day["gross_return"])
            total_net_lots = sum(
                int(day["positions"][cohort]["net_lots"])
                for cohort in ("fundamentalists", "trend_traders", "noise_traders", "hedgers")
            )
            assert total_net_lots == 0
            for posting in day["postings"]:
                if posting["type"] == "fill":
                    expected_notional = instrument.stock_value(
                        posting["price_ticks"], posting["lots"]
                    )
                    assert posting["notional"]["units"] == expected_notional
                    assert posting["fee_per_side"]["units"] == instrument.fee(
                        expected_notional, commission
                    )

        day30 = days[-1]
        terminal = day30["terminal"]
        terminal_marks = {
            entry["contract"]: entry["per_share"]["units"] for entry in terminal["live_call_marks"]
        }
        expected_lifetime = {
            entry["agent"]: entry["pnl"]["units"] for entry in terminal["lifetime_hedger_pnl"]
        }
        expected_observed = {
            entry["agent"]: entry["pnl"]["units"] for entry in terminal["observed_hedger_pnl"]
        }
        burn_in_marks = {
            entry["contract"]: entry["per_share"]["units"]
            for entry in days[BURN_IN_DAYS]["burn_in_marks"]
        }

        total_settlements = 0
        for agent_id in AUDITED_HEDGERS:
            opening = next(
                p for p in day0["postings"] if p["type"] == "opening" and p["agent"] == agent_id
            )
            opening_cash = opening["cash"]["units"]
            opening_lots = opening["net_lots"]
            opening_equity = opening_cash + instrument.stock_value(
                day0["close_ticks"], opening_lots
            )

            account = HedgeAccount(
                instrument=instrument,
                cash_units=opening_cash,
                net_lots=opening_lots,
                step=0,
            )
            active_contract: dict | None = None
            settlement_count = 0
            for posting in day0["postings"]:
                if posting["type"] == "call_issue" and posting["contract"]["seller"] == agent_id:
                    assert active_contract is None, (method, agent_id, 0)
                    contract = posting["contract"]
                    account = account.issue(_make_short_call(contract))
                    active_contract = contract

            burn_in_pnl: int | None = None
            for step in range(1, TOTAL_DAYS + 1):
                day = days[step]
                fills: list[Fill] = []
                settlements: list[dict] = []
                for posting in day["postings"]:
                    if posting["type"] == "fill":
                        if posting["buyer"] == agent_id:
                            fills.append(
                                Fill(
                                    signed_lots=posting["lots"],
                                    price_ticks=posting["price_ticks"],
                                )
                            )
                        elif posting["seller"] == agent_id:
                            fills.append(
                                Fill(
                                    signed_lots=-posting["lots"],
                                    price_ticks=posting["price_ticks"],
                                )
                            )
                    elif (
                        posting["type"] == "call_settlement"
                        and posting["contract"]["seller"] == agent_id
                    ):
                        settlements.append(posting)

                if active_contract is not None and active_contract["expires_at"] == step:
                    assert len(settlements) == 1, (method, agent_id, step)
                    settlement = settlements[0]
                    settled_contract = settlement["contract"]
                    assert settled_contract["id"] == active_contract["id"]
                    assert settled_contract["expires_at"] == step
                    assert settled_contract["strike_ticks"] == active_contract["strike_ticks"]
                    assert settled_contract["size_shares"] == active_contract["size_shares"]
                    assert settlement["close_ticks"] == day["close_ticks"]
                    expected_payoff = (
                        max(day["close_ticks"] - active_contract["strike_ticks"], 0)
                        * instrument.tick_value_per_share
                        * active_contract["size_shares"]
                    )
                    assert settlement["payoff"]["units"] == expected_payoff
                    settlement_count += 1
                    active_contract = None
                else:
                    assert not settlements, (method, agent_id, step)

                account = account.advance_day(
                    day["close_ticks"],
                    tuple(fills),
                    commission=commission,
                    annual_funding_rate=funding_rate,
                    days_per_year=days_per_year,
                )
                if account.call is None:
                    assert active_contract is None, (method, agent_id, step)
                for posting in day["postings"]:
                    if (
                        posting["type"] == "call_issue"
                        and posting["contract"]["seller"] == agent_id
                    ):
                        assert active_contract is None, (method, agent_id, step)
                        contract = posting["contract"]
                        account = account.issue(_make_short_call(contract))
                        active_contract = contract

                if step == BURN_IN_DAYS:
                    mark = (
                        burn_in_marks[active_contract["id"]]
                        if active_contract is not None
                        else None
                    )
                    burn_in_pnl = account.pnl(
                        opening_equity,
                        day["close_ticks"],
                        call_mark_per_share_units=mark,
                    )

            total_settlements += settlement_count
            assert burn_in_pnl is not None
            final_mark = (
                terminal_marks[active_contract["id"]] if active_contract is not None else None
            )
            lifetime_pnl = account.pnl(
                opening_equity,
                day30["close_ticks"],
                call_mark_per_share_units=final_mark,
            )
            observed_pnl = lifetime_pnl - burn_in_pnl
            assert lifetime_pnl == expected_lifetime[agent_id], (method, agent_id)
            assert observed_pnl == expected_observed[agent_id], (method, agent_id)

        assert total_settlements > 0, method


def test_distinct_seeds_diverge_and_repeat_runs_are_byte_identical(
    run_scenario_bin: Path, tmp_path: Path
) -> None:
    """Verify distinct fixture seeds (1701 vs 1702) diverge and re-runs are byte-identical."""
    scenario_1701 = tmp_path / "scenario_1701.json"
    scenario_1702 = tmp_path / "scenario_1702.json"
    _write_short_scenario(scenario_1701, seed=1701)
    _write_short_scenario(scenario_1702, seed=1702)

    for method, extra_args in _policy_specs().items():
        dir_1701 = tmp_path / f"{method}_1701"
        dir_1702 = tmp_path / f"{method}_1702"
        dir_1702_repeat = tmp_path / f"{method}_1702_repeat"
        _run_policy(run_scenario_bin, scenario_1701, method, dir_1701, extra_args)
        _run_policy(run_scenario_bin, scenario_1702, method, dir_1702, extra_args)
        _run_policy(run_scenario_bin, scenario_1702, method, dir_1702_repeat, extra_args)

        days_1701 = _load_journal(dir_1701)
        days_1702 = _load_journal(dir_1702)

        closes_1701 = [day["close_ticks"] for day in days_1701]
        closes_1702 = [day["close_ticks"] for day in days_1702]
        assert closes_1701 != closes_1702, method

        fills_1701 = [[p for p in day["postings"] if p["type"] == "fill"] for day in days_1701]
        fills_1702 = [[p for p in day["postings"] if p["type"] == "fill"] for day in days_1702]
        assert fills_1701 != fills_1702, method

        files_1702 = sorted(dir_1702.glob("*.json"))
        files_repeat = sorted(dir_1702_repeat.glob("*.json"))
        assert [p.name for p in files_1702] == [p.name for p in files_repeat]
        for path_a, path_b in zip(files_1702, files_repeat, strict=True):
            assert path_a.read_bytes() == path_b.read_bytes(), (method, path_a.name)


def test_paired_zero_cost_policies_match_full_trajectory_and_opening_state(
    run_scenario_bin: Path, tmp_path: Path
) -> None:
    """Verify zero-cost policy equivalence across full 30-day journals and opening state.

    At ``one_way_commission = 0.0``, ``bs``, ``leland`` (where ``sigma_L == sigma``
    at ``c = 0``), and ``band --band-width 0`` produce identical target positions
    at every step, so they emit byte-for-byte identical journals across all 30
    simulated days (``0000000001.json``..``0000000030.json``) and identical
    ``0000000000.json`` state (modulo ``metadata["policy"]`` provenance),
    consistent with shared exogenous shocks. On ``0000000000.json``, ``neural``
    also shares the exact same opening portfolios and staggered call issuance.
    Direct ``ShockAddress`` stream equality (including when hedger orders
    diverge) is proved by the Rust test
    ``crates/market-sim/tests/simulation.rs::``
    ``all_four_policies_share_opening_state_and_shocks_and_replay_actual_holdings``.
    """
    scenario_zero_cost = tmp_path / "scenario_zero_cost.json"
    _write_short_scenario(scenario_zero_cost, seed=1701, one_way_commission=0.0)

    zero_cost_policies: dict[str, tuple[str, ...]] = {
        "bs": (),
        "leland": (),
        "band": ("--band-width", "0"),
    }
    journals: dict[str, Path] = {}
    for method, extra_args in zero_cost_policies.items():
        journal_dir = tmp_path / f"zero_cost_{method}"
        _run_policy(run_scenario_bin, scenario_zero_cost, method, journal_dir, extra_args)
        journals[method] = journal_dir

    neural_dir = tmp_path / "zero_cost_neural"
    _run_policy(
        run_scenario_bin,
        scenario_zero_cost,
        "neural",
        neural_dir,
        (os.fspath(PROTOTYPE_MODEL),),
    )

    expected_names = [f"{step:010d}.json" for step in range(TOTAL_DAYS + 1)]
    bs_files = sorted(journals["bs"].glob("*.json"))
    assert [p.name for p in bs_files] == expected_names
    bs_day0 = json.loads(bs_files[0].read_text(encoding="utf-8"))
    bs_day0_no_policy = {
        **bs_day0,
        "metadata": {k: v for k, v in bs_day0["metadata"].items() if k != "policy"},
    }

    for method in ("leland", "band"):
        method_files = sorted(journals[method].glob("*.json"))
        assert [p.name for p in method_files] == expected_names
        method_day0 = json.loads(method_files[0].read_text(encoding="utf-8"))
        method_day0_no_policy = {
            **method_day0,
            "metadata": {k: v for k, v in method_day0["metadata"].items() if k != "policy"},
        }
        assert method_day0_no_policy == bs_day0_no_policy, method
        for bs_path, method_path in zip(bs_files[1:], method_files[1:], strict=True):
            assert bs_path.read_bytes() == method_path.read_bytes(), (method, bs_path.name)

    neural_day0 = json.loads((neural_dir / "0000000000.json").read_text(encoding="utf-8"))
    assert neural_day0["close_ticks"] == bs_day0["close_ticks"]
    assert neural_day0["positions"] == bs_day0["positions"]
    assert neural_day0["postings"] == bs_day0["postings"]
