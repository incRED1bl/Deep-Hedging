"""Run-level market and hedging metrics for issue #13.

Definitions follow research protocol #1 (docs/protocol.md, section 4):
- Realized volatility V uses M observed log returns with ddof=1 and sqrt(D) annualization.
- Market turnover U counts each bilateral fill once, in shares/day.
- Contract hedging errors aggregate only complete contracts inside [burn_in, burn_in + observed],
  normalized by size_shares * issue_spot, with epsilon = -net_pnl / notional (shortfall > 0).
- Burn-in days are excluded from all observed metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, fsum, isclose, isfinite, log, sqrt
from typing import Any

METRICS_SCHEMA_VERSION = 2
ALLOWED_POLICIES = frozenset({"bs", "leland", "band", "dl"})


def _check_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def _check_nonnegative(value: float, name: str) -> float:
    val = _check_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return val


def _check_share(value: float, name: str) -> float:
    val = _check_nonnegative(value, name)
    if val > 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return val


def _check_schema_version(version: int) -> int:
    if type(version) is not int or version != METRICS_SCHEMA_VERSION:
        raise ValueError("metrics schema version 2 required; regenerate legacy summaries")
    return version


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a uint64 integer")


def _check_positive(value: float, name: str) -> float:
    val = _check_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return val


def _check_int(value: int, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _check_hedger_count(value: int) -> None:
    _check_int(value, "hedger_count", minimum=1)
    _check_finite(value, "hedger_count")


@dataclass(frozen=True)
class DailyMarketRecord:
    """Committed end-of-day state. An omitted diagnostic was not observed."""

    step: int
    close_price: float
    bilateral_executed_shares: float
    hedger_executed_shares: float | None = None
    hedger_commission_paid: float | None = None
    hedger_total_equity: float | None = None
    hedger_min_equity: float | None = None
    # Requested shares here are submitted to the auction after risk limits.
    hedger_requested_shares: float | None = None
    hedger_unfilled_shares: float | None = None
    limit_hits: int | None = None
    open_calls_shares: float | None = None
    dollar_volume: float | None = None
    positive_cost_fills: int | None = None
    zero_booked_fee_fills: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.step, "step", minimum=0)
        _check_positive(self.close_price, "close_price")
        _check_nonnegative(self.bilateral_executed_shares, "bilateral_executed_shares")
        for name in (
            "hedger_executed_shares",
            "hedger_commission_paid",
            "hedger_requested_shares",
            "hedger_unfilled_shares",
            "open_calls_shares",
            "dollar_volume",
        ):
            value = getattr(self, name)
            if value is not None:
                _check_nonnegative(value, name)
        for name in ("hedger_total_equity", "hedger_min_equity"):
            value = getattr(self, name)
            if value is not None:
                _check_finite(value, name)
        for name in ("limit_hits", "positive_cost_fills", "zero_booked_fee_fills"):
            value = getattr(self, name)
            if value is not None:
                _check_int(value, name)
        if (
            self.hedger_requested_shares is not None
            and self.hedger_unfilled_shares is not None
            and self.hedger_unfilled_shares > self.hedger_requested_shares + 1e-12
        ):
            raise ValueError("hedger_unfilled_shares cannot exceed hedger_requested_shares")
        if (
            self.positive_cost_fills is not None
            and self.zero_booked_fee_fills is not None
            and self.zero_booked_fee_fills > self.positive_cost_fills
        ):
            raise ValueError("zero_booked_fee_fills cannot exceed positive_cost_fills")

    def _require[T](self, value: T | None, field: str) -> T:
        if value is None:
            raise ValueError(f"missing {field} at step {self.step}")
        return value


@dataclass(frozen=True)
class ContractOutcome:
    """Self-financing hedge subledger result for one short call contract."""

    issue_step: int
    expiry_step: int
    size_shares: float
    issue_spot: float
    net_pnl: float
    settled: bool = True

    def __post_init__(self) -> None:
        issue = _check_int(self.issue_step, "issue_step", minimum=0)
        expiry = _check_int(self.expiry_step, "expiry_step", minimum=1)
        if expiry <= issue:
            raise ValueError("expiry_step must be strictly greater than issue_step")
        _check_positive(self.size_shares, "size_shares")
        _check_positive(self.issue_spot, "issue_spot")
        _check_finite(self.net_pnl, "net_pnl")
        if type(self.settled) is not bool:
            raise ValueError("settled must be a boolean")


@dataclass(frozen=True)
class ContractErrorSummary:
    """Within-run aggregation of normalized contract hedging errors."""

    complete_contracts_count: int
    incomplete_contracts_excluded: int
    hedging_error_mean: float | None
    hedging_error_rmse: float | None
    hedging_error_tail_loss: float | None
    tail_count: int
    mean_normalized_net_pnl: float | None


@dataclass(frozen=True)
class RunMetricsRow:
    """Single summary row per simulation run (policy, cost_bps, seed)."""

    policy: str
    cost_bps: int
    seed: int
    burn_in_days: int
    observed_days: int
    days_per_year: int
    hedger_count: int
    annualized_realized_volatility: float
    executed_shares_per_day: float
    hedger_executed_shares_per_day: float
    dollar_volume_per_day: float
    total_commission_paid: float
    net_pnl_observed: float
    net_pnl_per_hedger: float
    lifetime_net_pnl: float | None
    complete_contracts_count: int
    incomplete_contracts_excluded: int
    hedging_error_mean: float | None
    hedging_error_rmse: float | None
    hedging_error_tail_loss: float | None
    max_drawdown: float
    no_trade_day_share: float
    unfilled_hedge_demand_share: float | None
    limit_hit_count: int | None
    negative_equity_days: int | None
    min_hedger_equity: float | None
    mean_open_calls_shares: float
    zero_booked_fee_share: float | None
    equity_observed_days: int = 0
    schema_version: int = METRICS_SCHEMA_VERSION
    fixture_only: bool = False

    def __post_init__(self) -> None:
        _check_schema_version(self.schema_version)
        if type(self.fixture_only) is not bool:
            raise ValueError("fixture_only must be a boolean")
        if not isinstance(self.policy, str) or self.policy not in ALLOWED_POLICIES:
            raise ValueError(f"policy must be one of {sorted(ALLOWED_POLICIES)}")
        _check_seed(self.seed)
        _check_int(self.cost_bps, "cost_bps")
        _check_int(self.burn_in_days, "burn_in_days")
        _check_int(self.observed_days, "observed_days", minimum=2)
        _check_int(self.days_per_year, "days_per_year", minimum=1)
        _check_hedger_count(self.hedger_count)
        _check_int(self.complete_contracts_count, "complete_contracts_count")
        _check_int(self.incomplete_contracts_excluded, "incomplete_contracts_excluded")
        if self.limit_hit_count is not None or not self.fixture_only:
            _check_int(self.limit_hit_count, "limit_hit_count")

        # Keep v2's real-valued fields as floats even when JSON encodes an integer.
        for name, check in (
            ("annualized_realized_volatility", _check_nonnegative),
            ("executed_shares_per_day", _check_nonnegative),
            ("hedger_executed_shares_per_day", _check_nonnegative),
            ("dollar_volume_per_day", _check_nonnegative),
            ("total_commission_paid", _check_nonnegative),
            ("mean_open_calls_shares", _check_nonnegative),
            ("net_pnl_observed", _check_finite),
            ("net_pnl_per_hedger", _check_finite),
            ("max_drawdown", _check_share),
            ("no_trade_day_share", _check_share),
        ):
            object.__setattr__(self, name, check(getattr(self, name), name))
        for name, check in (
            ("lifetime_net_pnl", _check_finite),
            ("hedging_error_mean", _check_finite),
            ("hedging_error_rmse", _check_nonnegative),
            ("hedging_error_tail_loss", _check_finite),
            ("min_hedger_equity", _check_finite),
            ("unfilled_hedge_demand_share", _check_share),
            ("zero_booked_fee_share", _check_share),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, check(value, name))
        if self.cost_bps == 0:
            if self.total_commission_paid != 0.0:
                raise ValueError("total_commission_paid must be zero when cost_bps is zero")
            if self.zero_booked_fee_share is not None:
                raise ValueError("zero_booked_fee_share requires positive cost_bps")
        if not self.fixture_only:
            self._validate_market_aggregates()
        self._validate_contract_errors()
        self._validate_equity_coverage()

    def _validate_market_aggregates(self) -> None:
        if self.no_trade_day_share == 1.0:
            for name in (
                "executed_shares_per_day",
                "hedger_executed_shares_per_day",
                "dollar_volume_per_day",
                "total_commission_paid",
                "annualized_realized_volatility",
                "max_drawdown",
            ):
                if getattr(self, name) != 0.0:
                    raise ValueError(f"{name} must be zero when no_trade_day_share is 1")
        elif self.executed_shares_per_day == 0.0:
            raise ValueError("no_trade_day_share must be 1 when executed_shares_per_day is zero")

        hedger_volume = self.hedger_executed_shares_per_day
        both_sides = 2 * self.executed_shares_per_day
        if hedger_volume > both_sides and not isclose(hedger_volume, both_sides, rel_tol=1e-12):
            raise ValueError(
                "hedger_executed_shares_per_day cannot exceed both sides of market fills"
            )
        if not isclose(
            self.net_pnl_per_hedger, self.net_pnl_observed / self.hedger_count, rel_tol=1e-12
        ):
            raise ValueError(
                "net_pnl_per_hedger must match net_pnl_observed divided by hedger_count"
            )

    def _validate_contract_errors(self) -> None:
        mean, rmse, tail_loss = (
            self.hedging_error_mean,
            self.hedging_error_rmse,
            self.hedging_error_tail_loss,
        )
        if mean is None and rmse is None and tail_loss is None:
            # A fixture journal can identify settlements without per-contract P&L.
            if self.complete_contracts_count and not self.fixture_only:
                raise ValueError("complete contracts require all three hedging error metrics")
            return
        if not self.complete_contracts_count or mean is None or rmse is None or tail_loss is None:
            raise ValueError(
                "contract error metrics require complete contracts and all three values"
            )
        if rmse == 0.0 and (mean != 0.0 or tail_loss != 0.0):
            raise ValueError("zero hedging_error_rmse requires zero mean and tail loss")
        # These aggregates are rounded independently.
        single_contract = self.complete_contracts_count == 1
        mean_matches_tail = isclose(mean, tail_loss, rel_tol=1e-12)
        if not mean_matches_tail and (tail_loss < mean or single_contract):
            raise ValueError(
                "hedging_error_tail_loss must be at least hedging_error_mean "
                "and equal it for a single contract"
            )
        mean_matches_rmse = isclose(abs(mean), rmse, rel_tol=1e-12)
        if single_contract and not mean_matches_rmse:
            raise ValueError("hedging_error_rmse must equal absolute hedging_error_mean for K=1")
        if abs(mean) > rmse and not mean_matches_rmse:
            raise ValueError("absolute hedging_error_mean cannot exceed hedging_error_rmse")

    def _validate_equity_coverage(self) -> None:
        _check_int(self.equity_observed_days, "equity_observed_days")
        if self.equity_observed_days > self.observed_days:
            raise ValueError("equity_observed_days cannot exceed observed_days")
        if self.equity_observed_days < self.observed_days:
            if self.negative_equity_days is not None or self.min_hedger_equity is not None:
                raise ValueError(
                    "equity diagnostics have incomplete or inconsistent daily coverage"
                )
            return
        days = _check_int(self.negative_equity_days, "negative_equity_days")
        if self.min_hedger_equity is None:
            raise ValueError("full equity coverage requires min_hedger_equity")
        if days > self.observed_days or (days > 0) != (self.min_hedger_equity < 0):
            raise ValueError(
                "negative_equity_days must agree with observed_days and min_hedger_equity"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a flat JSON-safe mapping with exact uint64 decimal seed string."""
        return {
            "schema_version": self.schema_version,
            **({"fixture_only": True} if self.fixture_only else {}),
            "policy": self.policy,
            "cost_bps": self.cost_bps,
            "seed": str(self.seed),
            "burn_in_days": self.burn_in_days,
            "observed_days": self.observed_days,
            "days_per_year": self.days_per_year,
            "hedger_count": self.hedger_count,
            "annualized_realized_volatility": self.annualized_realized_volatility,
            "executed_shares_per_day": self.executed_shares_per_day,
            "hedger_executed_shares_per_day": self.hedger_executed_shares_per_day,
            "dollar_volume_per_day": self.dollar_volume_per_day,
            "total_commission_paid": self.total_commission_paid,
            "net_pnl_observed": self.net_pnl_observed,
            "net_pnl_per_hedger": self.net_pnl_per_hedger,
            "lifetime_net_pnl": self.lifetime_net_pnl,
            "complete_contracts_count": self.complete_contracts_count,
            "incomplete_contracts_excluded": self.incomplete_contracts_excluded,
            "hedging_error_mean": self.hedging_error_mean,
            "hedging_error_rmse": self.hedging_error_rmse,
            "hedging_error_tail_loss": self.hedging_error_tail_loss,
            "max_drawdown": self.max_drawdown,
            "no_trade_day_share": self.no_trade_day_share,
            "unfilled_hedge_demand_share": self.unfilled_hedge_demand_share,
            "limit_hit_count": self.limit_hit_count,
            "negative_equity_days": self.negative_equity_days,
            "equity_observed_days": self.equity_observed_days,
            "min_hedger_equity": self.min_hedger_equity,
            "mean_open_calls_shares": self.mean_open_calls_shares,
            "zero_booked_fee_share": self.zero_booked_fee_share,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RunMetricsRow:
        """Deserialize from a flat mapping produced by to_dict()."""
        version = _check_schema_version(payload.get("schema_version"))
        raw_seed = payload["seed"]
        seed = int(raw_seed, 10) if isinstance(raw_seed, str) else raw_seed
        return cls(
            schema_version=version,
            fixture_only=payload.get("fixture_only", False),
            policy=payload["policy"],
            cost_bps=payload["cost_bps"],
            seed=seed,
            burn_in_days=payload["burn_in_days"],
            observed_days=payload["observed_days"],
            days_per_year=payload["days_per_year"],
            hedger_count=payload["hedger_count"],
            annualized_realized_volatility=payload["annualized_realized_volatility"],
            executed_shares_per_day=payload["executed_shares_per_day"],
            hedger_executed_shares_per_day=payload["hedger_executed_shares_per_day"],
            dollar_volume_per_day=payload["dollar_volume_per_day"],
            total_commission_paid=payload["total_commission_paid"],
            net_pnl_observed=payload["net_pnl_observed"],
            net_pnl_per_hedger=payload["net_pnl_per_hedger"],
            lifetime_net_pnl=payload.get("lifetime_net_pnl"),
            complete_contracts_count=payload["complete_contracts_count"],
            incomplete_contracts_excluded=payload["incomplete_contracts_excluded"],
            hedging_error_mean=payload.get("hedging_error_mean"),
            hedging_error_rmse=payload.get("hedging_error_rmse"),
            hedging_error_tail_loss=payload.get("hedging_error_tail_loss"),
            max_drawdown=payload["max_drawdown"],
            no_trade_day_share=payload["no_trade_day_share"],
            unfilled_hedge_demand_share=payload.get("unfilled_hedge_demand_share"),
            limit_hit_count=payload["limit_hit_count"],
            negative_equity_days=payload["negative_equity_days"],
            equity_observed_days=payload["equity_observed_days"],
            min_hedger_equity=payload.get("min_hedger_equity"),
            mean_open_calls_shares=payload["mean_open_calls_shares"],
            zero_booked_fee_share=payload.get("zero_booked_fee_share"),
        )


def realized_volatility(close_prices: Sequence[float], *, days_per_year: int = 252) -> float:
    """Annualized sample SD of log returns over consecutive close prices.

    Expects M + 1 positive close prices [P_B, P_{B+1}, ..., P_{B+M}] to form M returns
    with M >= 2, returning sqrt(days_per_year) * sample_sd(r_t, ddof=1).
    """
    _check_int(days_per_year, "days_per_year", minimum=1)
    if len(close_prices) < 3:
        raise ValueError("at least 3 close prices (2 log returns) are required")
    prices = [_check_positive(price, "close_price") for price in close_prices]
    returns = [log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
    count = len(returns)
    mean_r = fsum(returns) / count
    sum_sq = fsum((r - mean_r) ** 2 for r in returns)
    return sqrt(days_per_year) * sqrt(sum_sq / (count - 1))


def aggregate_contract_errors(
    contracts: Sequence[ContractOutcome],
    *,
    burn_in_days: int = 500,
    observed_days: int = 2000,
    tail_fraction: float = 0.05,
) -> ContractErrorSummary:
    """Aggregate normalized hedging errors over complete contracts in [B, B + M].

    A contract is complete for the observed window iff settled is True,
    issue_step >= burn_in_days, and expiry_step <= burn_in_days + observed_days.
    Incomplete contracts are excluded and counted explicitly.
    When K == 0, error metrics are None (NA), never zero.
    """
    _check_int(burn_in_days, "burn_in_days", minimum=0)
    _check_int(observed_days, "observed_days", minimum=1)
    frac = _check_positive(tail_fraction, "tail_fraction")
    if frac > 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")

    window_end = burn_in_days + observed_days
    normalized_pnls: list[float] = []
    epsilons: list[float] = []
    excluded = 0
    for contract in contracts:
        if (
            contract.settled
            and contract.issue_step >= burn_in_days
            and contract.expiry_step <= window_end
        ):
            notional = contract.size_shares * contract.issue_spot
            z_k = contract.net_pnl / notional
            if not isfinite(z_k):
                raise ValueError("normalized contract P&L exceeds finite float range")
            normalized_pnls.append(z_k)
            epsilons.append(-z_k)
        else:
            excluded += 1

    count = len(epsilons)
    if count == 0:
        return ContractErrorSummary(
            complete_contracts_count=0,
            incomplete_contracts_excluded=excluded,
            hedging_error_mean=None,
            hedging_error_rmse=None,
            hedging_error_tail_loss=None,
            tail_count=0,
            mean_normalized_net_pnl=None,
        )

    mean_eps = fsum(epsilons) / count
    # Scale before squaring so valid small errors do not underflow to zero.
    scale = max(abs(eps) for eps in epsilons)
    rmse = scale * sqrt(fsum((eps / scale) ** 2 for eps in epsilons) / count) if scale else 0.0
    tail_count = max(1, min(count, ceil(frac * count)))
    worst_eps = sorted(epsilons, reverse=True)[:tail_count]
    tail_loss = fsum(worst_eps) / tail_count
    mean_z = fsum(normalized_pnls) / count

    return ContractErrorSummary(
        complete_contracts_count=count,
        incomplete_contracts_excluded=excluded,
        hedging_error_mean=mean_eps,
        hedging_error_rmse=rmse,
        hedging_error_tail_loss=tail_loss,
        tail_count=tail_count,
        mean_normalized_net_pnl=mean_z,
    )


def validate_no_trade_close(
    step: int, previous_close: float, close: float, executed_volume: float
) -> None:
    """A zero-volume auction carries its previous close forward exactly."""
    if executed_volume == 0 and close != previous_close:
        raise ValueError(f"no-trade step {step}: close changed from {previous_close} to {close}")


def summarize_run(
    *,
    policy: str,
    cost_bps: int,
    seed: int,
    daily_records: Sequence[DailyMarketRecord],
    contracts: Sequence[ContractOutcome] = (),
    burn_in_days: int = 500,
    observed_days: int = 2000,
    days_per_year: int = 252,
    hedger_count: int = 40,
) -> RunMetricsRow:
    """Collapse one simulation run into a single protocol metrics row with burn-in excluded."""
    if policy not in ALLOWED_POLICIES:
        raise ValueError(f"policy must be one of {sorted(ALLOWED_POLICIES)}")
    _check_int(cost_bps, "cost_bps", minimum=0)
    _check_seed(seed)
    _check_int(burn_in_days, "burn_in_days", minimum=0)
    _check_int(observed_days, "observed_days", minimum=2)
    _check_int(days_per_year, "days_per_year", minimum=1)
    _check_hedger_count(hedger_count)

    by_step: dict[int, DailyMarketRecord] = {}
    for rec in daily_records:
        if rec.step in by_step:
            raise ValueError(f"duplicate daily record for step {rec.step}")
        by_step[rec.step] = rec

    for rec in by_step.values():
        previous = by_step.get(rec.step - 1)
        if previous is not None:
            validate_no_trade_close(
                rec.step, previous.close_price, rec.close_price, rec.bilateral_executed_shares
            )

    window_end = burn_in_days + observed_days
    if burn_in_days not in by_step:
        raise ValueError(f"missing anchor close record at burn-in boundary step {burn_in_days}")
    anchor = by_step[burn_in_days]

    observed: list[DailyMarketRecord] = []
    for step in range(burn_in_days + 1, window_end + 1):
        if step not in by_step:
            raise ValueError(f"missing observed daily record for step {step}")
        observed.append(by_step[step])

    close_series = [anchor.close_price, *(rec.close_price for rec in observed)]
    vol = realized_volatility(close_series, days_per_year=days_per_year)

    executed_shares = fsum(rec.bilateral_executed_shares for rec in observed) / observed_days
    hedger_shares = (
        fsum(rec._require(rec.hedger_executed_shares, "hedger_executed_shares") for rec in observed)
        / observed_days
    )
    dollar_vol = (
        fsum(
            rec.dollar_volume
            if rec.dollar_volume is not None
            else rec.bilateral_executed_shares * rec.close_price
            for rec in observed
        )
        / observed_days
    )
    total_commission = fsum(
        rec._require(rec.hedger_commission_paid, "hedger_commission_paid") for rec in observed
    )

    anchor_equity = anchor._require(anchor.hedger_total_equity, "hedger_total_equity")
    terminal = observed[-1]
    terminal_equity = terminal._require(terminal.hedger_total_equity, "hedger_total_equity")
    net_pnl_observed = terminal_equity - anchor_equity
    net_pnl_per_hedger = net_pnl_observed / hedger_count
    lifetime_net_pnl = (
        terminal_equity - by_step[0].hedger_total_equity
        if 0 in by_step and by_step[0].hedger_total_equity is not None
        else None
    )

    contract_summary = aggregate_contract_errors(
        contracts,
        burn_in_days=burn_in_days,
        observed_days=observed_days,
    )

    peak = anchor.close_price
    max_dd = 0.0
    for rec in observed:
        if rec.close_price > peak:
            peak = rec.close_price
        dd = 1.0 - rec.close_price / peak
        if dd > max_dd:
            max_dd = dd

    no_trade_days = sum(1 for rec in observed if rec.bilateral_executed_shares == 0.0)
    no_trade_share = no_trade_days / observed_days

    total_requested = fsum(
        rec._require(rec.hedger_requested_shares, "hedger_requested_shares") for rec in observed
    )
    total_unfilled = fsum(
        rec._require(rec.hedger_unfilled_shares, "hedger_unfilled_shares") for rec in observed
    )
    unfilled_share = total_unfilled / total_requested if total_requested > 0.0 else None

    limit_hits = sum(rec._require(rec.limit_hits, "limit_hits") for rec in observed)

    min_equities = [rec.hedger_min_equity for rec in observed if rec.hedger_min_equity is not None]
    equity_observed_days = len(min_equities)
    min_hedger_equity = min(min_equities) if equity_observed_days == observed_days else None
    negative_equity_days = (
        sum(eq < 0 for eq in min_equities) if equity_observed_days == observed_days else None
    )

    mean_open_calls = (
        fsum(rec._require(rec.open_calls_shares, "open_calls_shares") for rec in observed)
        / observed_days
    )

    zero_booked_fee_share = None
    if cost_bps > 0:
        pos_fills = sum(
            rec._require(rec.positive_cost_fills, "positive_cost_fills") for rec in observed
        )
        zero_fee_fills = sum(
            rec._require(rec.zero_booked_fee_fills, "zero_booked_fee_fills") for rec in observed
        )
        if pos_fills > 0:
            zero_booked_fee_share = zero_fee_fills / pos_fills

    return RunMetricsRow(
        policy=policy,
        cost_bps=cost_bps,
        seed=seed,
        burn_in_days=burn_in_days,
        observed_days=observed_days,
        days_per_year=days_per_year,
        hedger_count=hedger_count,
        annualized_realized_volatility=vol,
        executed_shares_per_day=executed_shares,
        hedger_executed_shares_per_day=hedger_shares,
        dollar_volume_per_day=dollar_vol,
        total_commission_paid=total_commission,
        net_pnl_observed=net_pnl_observed,
        net_pnl_per_hedger=net_pnl_per_hedger,
        lifetime_net_pnl=lifetime_net_pnl,
        complete_contracts_count=contract_summary.complete_contracts_count,
        incomplete_contracts_excluded=contract_summary.incomplete_contracts_excluded,
        hedging_error_mean=contract_summary.hedging_error_mean,
        hedging_error_rmse=contract_summary.hedging_error_rmse,
        hedging_error_tail_loss=contract_summary.hedging_error_tail_loss,
        max_drawdown=max_dd,
        no_trade_day_share=no_trade_share,
        unfilled_hedge_demand_share=unfilled_share,
        limit_hit_count=limit_hits,
        negative_equity_days=negative_equity_days,
        equity_observed_days=equity_observed_days,
        min_hedger_equity=min_hedger_equity,
        mean_open_calls_shares=mean_open_calls,
        zero_booked_fee_share=zero_booked_fee_share,
    )


__all__ = [
    "ALLOWED_POLICIES",
    "METRICS_SCHEMA_VERSION",
    "ContractErrorSummary",
    "ContractOutcome",
    "DailyMarketRecord",
    "RunMetricsRow",
    "aggregate_contract_errors",
    "realized_volatility",
    "summarize_run",
    "validate_no_trade_close",
]
