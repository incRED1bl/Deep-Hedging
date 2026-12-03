"""Run the Rust integration fixture and summarize its version 1 journal."""

# AI assistance: OpenAI ChatGPT. Journal contract: docs/architecture/strategy-integration.md (#29).
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from finmath.metrics import (
    METRICS_SCHEMA_VERSION,
    RunMetricsRow,
    realized_volatility,
    validate_no_trade_close,
)

if TYPE_CHECKING:
    from finmath.experiments.registry import Run

POLICY_ARGUMENTS = {"bs": "bs", "leland": "leland", "band": "band", "dl": "neural"}
FIXTURE_BAND_HALF_WIDTH = 0.05


# Schema-v1 files written before shock scales were configurable used these four amplitudes.
_DEFAULT_SHOCK_SCALES = {
    "public_fundamental": 0.015,
    "fundamentalist_private": 0.008,
    "trend_private": 0.008,
    "noise_private": 0.012,
}


def effective_shock_scales(settings: dict) -> dict[str, float]:
    scales = settings.get("shock_scales", _DEFAULT_SHOCK_SCALES)
    if (
        not isinstance(scales, dict)
        or scales.keys() != _DEFAULT_SHOCK_SCALES.keys()
        or any(
            type(v) not in (int, float) or not 0 <= v <= sys.float_info.max for v in scales.values()
        )
    ):
        raise ValueError("invalid shock_scales in v1 market configuration")
    return {key: float(value) for key, value in scales.items()}


def _integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _decimal_lots(value: object) -> int:
    if isinstance(value, str) and len(value) <= 40:
        try:
            lots = int(value)
        except ValueError:
            pass
        else:
            if str(lots) == value:
                return lots
    raise ValueError(f"invalid signed decimal hedge lots: {value!r}")


def _funding_rate_units(value: float) -> int:
    # FundingRate in Rust rounds the scaled f64 halfway away from zero.
    fraction, whole = math.modf(value * 1_000_000_000)
    return int(whole + math.copysign(1, fraction) if abs(fraction) >= 0.5 else whole)


def _money_units(cash: dict, currency: str, *, minimum: int | None = None) -> int:
    if cash["currency"] != currency:
        raise ValueError("journal cash currency differs from the scenario")
    return _integer(cash["units"], "cash units", minimum=minimum)


def _cohort_pnl(rows: list[dict], hedgers: range, currency: str) -> int:
    if sorted(_integer(row["agent"], "hedger ID") for row in rows) != list(hedgers):
        raise ValueError("journal terminal P&L must include every hedger exactly once")
    return sum(_money_units(row["pnl"], currency) for row in rows)


@dataclass
class _JournalDiagnostics:
    hedgers: range
    currency: str
    burn_in: int
    active_calls: dict[int, dict] = field(default_factory=dict)
    issued: set[int] = field(default_factory=set)
    complete_contracts: int = 0
    open_shares: int = 0
    observed_open_shares: int = 0
    hedger_lots: int = 0
    hedger_fee_units: int = 0
    turnover_units: int = 0
    fills: int = 0
    zero_fee_fills: int = 0
    submitted_lots: int = 0
    unfilled_lots: int = 0
    limit_hits: int = 0
    has_hedge_orders: bool = False
    hedge_positions: dict[int, int] = field(default_factory=dict)

    def record(self, step: int, postings: list[dict]) -> None:
        observed = step > self.burn_in
        for posting in postings:
            kind = posting["type"]
            if kind in {"call_issue", "call_settlement"}:
                self.update_call(step, kind, posting["contract"])
            elif observed and kind == "fill":
                lots = _integer(posting["lots"], "filled lots", minimum=1)
                fee = _money_units(posting["fee_per_side"], self.currency, minimum=0)
                parties = (posting["buyer"], posting["seller"])
                hedger_sides = sum(
                    _integer(p, "fill party", minimum=0) in self.hedgers for p in parties
                )
                self.hedger_lots += lots * hedger_sides
                self.hedger_fee_units += fee * hedger_sides
                self.turnover_units += _money_units(posting["notional"], self.currency, minimum=0)
                self.fills += 1
                self.zero_fee_fills += fee == 0
        if observed:
            self.observed_open_shares += self.open_shares

    def record_hedge_orders(self, step: int, entry: dict) -> None:
        present = "hedge_orders" in entry
        if step == 1:
            self.has_hedge_orders = present
        if present != (step > 0 and self.has_hedge_orders):
            raise ValueError(f"journal {step}: inconsistent hedge order records")
        if not present:
            return

        bought = dict.fromkeys(self.hedgers, 0)
        sold = dict.fromkeys(self.hedgers, 0)
        for posting in entry["postings"]:
            if posting["type"] != "fill":
                continue
            lots = _integer(posting["lots"], "filled lots", minimum=1)
            buyer = _integer(posting["buyer"], "fill buyer", minimum=0)
            seller = _integer(posting["seller"], "fill seller", minimum=0)
            if buyer in bought:
                bought[buyer] += lots
            if seller in sold:
                sold[seller] += lots

        orders = entry["hedge_orders"]
        if not isinstance(orders, list) or sorted(
            _integer(row["agent"], "hedger ID") for row in orders
        ) != list(self.hedgers):
            raise ValueError(f"journal {step}: hedge orders must include every hedger exactly once")
        for order in orders:
            agent = order["agent"]
            opening = _integer(order["opening_lots"], "hedge opening position")
            closing = _integer(order["closing_lots"], "hedge closing position")
            requested = _decimal_lots(order["requested_lots"])
            submitted = _decimal_lots(order["submitted_lots"])
            filled = _decimal_lots(order["filled_lots"])
            limit_hit = requested != submitted
            if (
                opening != self.hedge_positions.get(agent, 0)
                or closing - opening != filled
                or bought[agent] != max(filled, 0)
                or sold[agent] != max(-filled, 0)
                or not min(0, requested) <= submitted <= max(0, requested)
                or not min(0, submitted) <= filled <= max(0, submitted)
                or order["limit_hit"] is not limit_hit
            ):
                raise ValueError(
                    f"journal {step}: hedge order does not reconcile for agent {agent}"
                )
            self.hedge_positions[agent] = closing
            if step > self.burn_in:
                self.submitted_lots += abs(submitted)
                self.unfilled_lots += abs(submitted) - abs(filled)
                self.limit_hits += limit_hit

    def update_call(self, step: int, kind: str, contract: dict) -> None:
        contract_id = _integer(contract["id"], "contract id", minimum=0)
        shares = _integer(contract["size_shares"], "call size", minimum=1)
        seller = _integer(contract["seller"], "call seller", minimum=0)
        issued = _integer(contract["issued_at"], "issue step", minimum=0)
        expiry = _integer(contract["expires_at"], "expiry step", minimum=issued + 1)
        if seller not in self.hedgers:
            raise ValueError("journal short call must belong to a hedger")
        if kind == "call_issue":
            if issued != step or contract_id in self.issued:
                raise ValueError("wrong issue step or repeated contract ID")
            self.issued.add(contract_id)
            self.active_calls[contract_id] = contract
            self.open_shares += shares
        else:
            if self.active_calls.pop(contract_id, None) != contract or expiry != step:
                raise ValueError("settlement must match the active contract at expiry")
            self.complete_contracts += issued >= self.burn_in
            self.open_shares -= shares


def summarize_journal(
    directory: Path,
    config: dict,
    *,
    run: "Run | None" = None,
    model: bytes | None = None,
    band_half_width: float | None = FIXTURE_BAND_HALF_WIDTH,
    observe_day: Callable[[dict], None] | None = None,
) -> tuple[dict, list[dict]]:
    """Read a v1 journal; an identified run also produces a fixture-only v2 metrics row."""
    burn_in = _integer(config["burn_in_days"], "burn-in length", minimum=0)
    observed = _integer(config["observed_days"], "observed length", minimum=2)
    trading_days = _integer(config["trading_days_per_year"], "trading calendar", minimum=1)
    instrument = config["instrument"]
    lot_size = _integer(instrument["lot_size_micros"], "lot size", minimum=1) / 1_000_000
    cash_scale = 10 ** _integer(instrument["cash_decimal_places"], "cash precision", minimum=0)
    quote_currency = instrument["quote_currency"]
    final_step = burn_in + observed

    expected_names = {f"{step:010d}.json" for step in range(final_step + 1)}
    actual_names = {path.name for path in directory.glob("*.json")}
    if missing := expected_names - actual_names:
        raise ValueError(f"journal missing {len(missing)} steps, first is {min(missing)}")
    if extra := actual_names - expected_names:
        raise ValueError(f"journal has unexpected step {min(extra)}")

    population = config["population"]
    first_hedger = sum(population.values()) - population["hedgers"]
    hedgers = range(first_hedger, first_hedger + population["hedgers"])
    diagnostics = _JournalDiagnostics(hedgers, quote_currency, burn_in) if run is not None else None
    if run is not None and not hedgers:
        raise ValueError("protocol metrics require at least one hedger")
    if run is not None and (
        run.seed != config["seed"] or run.cost_bps / 10_000 != config["one_way_commission"]
    ):
        raise ValueError("run key differs from effective scenario seed or commission")

    daily = []
    closes = []
    previous_close = instrument["initial_close_ticks"]
    for step in range(final_step + 1):
        entry = json.loads((directory / f"{step:010d}.json").read_bytes())
        if entry["schema_version"] != 1 or entry["step"] != step:
            raise ValueError(f"journal {step}: unexpected version or step number")
        included = step > burn_in
        if entry["included_in_metrics"] is not included:
            raise ValueError(f"journal {step}: burn-in marker differs from the scenario")
        close = _integer(entry["close_ticks"], "close ticks", minimum=1)
        if step == 0:
            metadata = entry["metadata"]
            if effective_shock_scales(metadata) != effective_shock_scales(config):
                raise ValueError("journal opening metadata: shock_scales differs from the scenario")
            for key in (
                "seed",
                "one_way_commission",
                "burn_in_days",
                "observed_days",
                "trading_days_per_year",
                "population",
                "limits",
                "call",
            ):
                if metadata[key] != config[key]:
                    raise ValueError(f"journal opening metadata: {key} differs from the scenario")
            if run is not None:
                policy = metadata["policy"]
                if policy["method"] != POLICY_ARGUMENTS[run.policy]:
                    raise ValueError("journal policy differs from the requested run")
                if run.policy == "band" and policy["half_width"] != band_half_width:
                    raise ValueError("journal band width differs from the requested width")
                if run.policy == "dl" and model is not None:
                    if policy["checkpoint_json"].encode("utf-8") != model:
                        raise ValueError("journal checkpoint differs from the requested model")
            if _funding_rate_units(metadata["annual_funding_rate"]) != _funding_rate_units(
                config["annual_funding_rate"]
            ):
                raise ValueError(
                    "journal opening metadata: annual_funding_rate differs from the scenario"
                )
            if (
                close != instrument["initial_close_ticks"]
                or metadata["lot_size_micros"] != instrument["lot_size_micros"]
                or metadata["cash_decimal_places"] != instrument["cash_decimal_places"]
                or _money_units(metadata["tick_value_per_share"], quote_currency)
                != instrument["tick_value_per_share"]
            ):
                raise ValueError("journal opening instrument differs from the scenario")
        if diagnostics is not None:
            diagnostics.record(step, entry["postings"])
            diagnostics.record_hedge_orders(step, entry)
        fills = [p for p in entry["postings"] if p["type"] == "fill"]
        lots = _integer(entry["traded_lots"], "traded lots", minimum=0)
        if lots != sum(_integer(fill["lots"], "filled lots", minimum=1) for fill in fills):
            raise ValueError(f"journal {step}: traded lots differ from bilateral fills")
        validate_no_trade_close(step, previous_close, close, lots)
        previous_close = close
        if observe_day is not None:
            observe_day(entry)
        if step >= burn_in:
            closes.append(close)
        if not included:
            continue
        fees = 2 * sum(
            _money_units(fill["fee_per_side"], quote_currency, minimum=0) for fill in fills
        )
        daily.append({"step": step, "close_ticks": close, "traded_lots": lots, "fee_units": fees})

    terminal = entry["terminal"]
    net_pnl = _cohort_pnl(terminal["observed_hedger_pnl"], hedgers, quote_currency) / cash_scale
    metrics = {
        "annualized_realized_volatility": realized_volatility(closes, days_per_year=trading_days),
        "executed_shares_per_day": sum(row["traded_lots"] for row in daily) * lot_size / observed,
        "net_pnl_observed": net_pnl,
        "total_fees_observed": sum(row["fee_units"] for row in daily) / cash_scale,
        "no_trade_share": sum(row["traded_lots"] == 0 for row in daily) / observed,
        "burn_in_close_ticks": closes[0],
    }
    if run is None or diagnostics is None:
        return metrics, daily

    if any(call["expires_at"] <= final_step for call in diagnostics.active_calls.values()):
        raise ValueError("journal lacks a settlement for an expired contract")
    peak = closes[0]
    max_drawdown = 0.0
    for close in closes[1:]:
        peak = max(peak, close)
        max_drawdown = max(max_drawdown, 1 - close / peak)
    row = RunMetricsRow.from_dict(
        {
            **metrics,
            "schema_version": METRICS_SCHEMA_VERSION,
            "fixture_only": True,
            "policy": run.policy,
            "cost_bps": run.cost_bps,
            "seed": run.seed,
            "burn_in_days": burn_in,
            "observed_days": observed,
            "days_per_year": trading_days,
            "hedger_count": len(hedgers),
            "hedger_executed_shares_per_day": diagnostics.hedger_lots * lot_size / observed,
            "dollar_volume_per_day": diagnostics.turnover_units / cash_scale / observed,
            "total_commission_paid": diagnostics.hedger_fee_units / cash_scale,
            "net_pnl_per_hedger": net_pnl / len(hedgers),
            "lifetime_net_pnl": _cohort_pnl(
                terminal["lifetime_hedger_pnl"], hedgers, quote_currency
            )
            / cash_scale,
            "complete_contracts_count": diagnostics.complete_contracts,
            "incomplete_contracts_excluded": len(diagnostics.issued)
            - diagnostics.complete_contracts,
            # Journal v1 contains issue/settlement and fills but no per-contract hedge subledgers.
            "hedging_error_mean": None,
            "hedging_error_rmse": None,
            "hedging_error_tail_loss": None,
            "max_drawdown": max_drawdown,
            "no_trade_day_share": metrics["no_trade_share"],
            "unfilled_hedge_demand_share": (
                diagnostics.unfilled_lots / diagnostics.submitted_lots
                if diagnostics.submitted_lots
                else None
            ),
            "limit_hit_count": diagnostics.limit_hits if diagnostics.has_hedge_orders else None,
            "negative_equity_days": None,
            "equity_observed_days": 0,
            "min_hedger_equity": None,
            "mean_open_calls_shares": diagnostics.observed_open_shares / observed,
            "zero_booked_fee_share": (
                diagnostics.zero_fee_fills / diagnostics.fills
                if run.cost_bps > 0 and diagnostics.fills
                else None
            ),
        }
    )
    return {**metrics, **row.to_dict()}, daily


def run_market_fixture(
    executable: Path, model: bytes, config: dict, run: "Run", *, hedge_orders: bool = False
) -> tuple[dict, list[dict]]:
    effective = {**config, "seed": run.seed, "one_way_commission": run.cost_bps / 10_000}
    with TemporaryDirectory(prefix="hedging-run-") as temp:
        directory = Path(temp)
        config_file = directory / "config.json"
        config_file.write_text(json.dumps(effective, allow_nan=False), encoding="utf-8")
        journal = directory / "journal"
        command = [
            str(executable.resolve()),
            str(config_file),
            POLICY_ARGUMENTS[run.policy],
            str(journal),
        ]
        if run.policy == "band":
            command.extend(["--band-width", str(FIXTURE_BAND_HALF_WIDTH)])
        if run.policy == "dl":
            weights = directory / "model.json"
            weights.write_bytes(model)
            command.append(str(weights))
        if hedge_orders:
            command.append("--hedge-orders")
        process = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
        if process.returncode:
            raise RuntimeError(
                f"Rust fixture exited {process.returncode}: {process.stderr.strip()}"
            )
        metrics, daily = summarize_journal(journal, effective, run=run, model=model)
        if hedge_orders and metrics["limit_hit_count"] is None:
            raise ValueError("Rust fixture did not publish requested hedge order diagnostics")
        return metrics, daily
