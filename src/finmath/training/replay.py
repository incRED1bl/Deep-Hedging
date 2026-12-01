"""Single short-call price-taking replay and commission-grouped risk.

AI assistance: ChatGPT. See docs/dl-replay.md for conventions and checks.
"""

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import exp, fsum, inf, isfinite, log, nextafter

from finmath.finance import Fill, HedgeAccount, Instrument, ShortCall
from finmath.finance.accounting import RATE_SCALE, SHARE_SCALE, _rate_units

FEATURE_NAMES = (
    "log_moneyness",
    "time_to_expiry_years",
    "annualized_volatility",
    "position_fraction",
    "hedge_direction",
    "one_way_commission",
)
COMMISSION_GRID = (0.0, 0.0005, 0.001, 0.002, 0.004)
RISK_AVERSION = 50.0


def features(
    spot: float,
    strike: float,
    remaining_days: int,
    days_per_year: int,
    sigma: float,
    position_shares: float,
    size_shares: int,
    commission: float,
) -> tuple[float, ...]:
    """Form the raw short-call observation in simulator column order."""
    return (
        log(spot / strike),
        remaining_days / days_per_year,
        sigma,
        position_shares / size_shares,
        1.0,
        commission,
    )


@dataclass(frozen=True)
class ReplayEpisode:
    """Closes and causal volatilities from issue through expiry, inclusive."""

    spot: tuple[float, ...]
    vol_observed: tuple[float, ...]
    strike: float
    premium_per_share: float

    def __post_init__(self) -> None:
        if len(self.spot) < 2 or len(self.vol_observed) != len(self.spot):
            raise ValueError("provide one observed volatility per close from issue through expiry")
        if any(not isfinite(s) or s <= 0 for s in (*self.spot, self.strike)):
            raise ValueError("spot and strike must be finite and positive")
        if any(not isfinite(v) or v < 0 for v in (*self.vol_observed, self.premium_per_share)):
            raise ValueError("observed volatility and premium must be finite and nonnegative")


@dataclass(frozen=True, kw_only=True)
class ReplayConfig:
    commission: float
    size_shares: int = 1
    days_per_year: int = 252
    annual_funding_rate: float = 0.0
    max_order_shares: float = 1.0
    max_position_shares: float = 500.0

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in (self.size_shares, self.days_per_year)):
            raise ValueError("size and day count must be positive integers")
        if not isfinite(self.commission) or self.commission < 0:
            raise ValueError("commission must be finite and nonnegative")
        if (
            not isfinite(self.annual_funding_rate)
            or RATE_SCALE * self.days_per_year + _rate_units(self.annual_funding_rate) <= 0
        ):
            raise ValueError("daily funding multiplier must be positive and finite")
        if any(
            not isfinite(limit) or limit <= 0
            for limit in (self.max_order_shares, self.max_position_shares)
        ):
            raise ValueError("order and position limits must be finite and positive")

    @property
    def daily_funding_rate(self) -> float:
        return self.annual_funding_rate / self.days_per_year


@dataclass(frozen=True)
class ReplayStep:
    target_shares: float
    filled_shares: float
    position_shares: float
    fee: float
    funding: float
    cash: float


@dataclass(frozen=True)
class ReplayResult:
    steps: tuple[ReplayStep, ...]
    payoff: float
    terminal_stock_value: float
    pnl: float
    normalized_pnl: float


def _admitted_order(target: float, position: float, max_order: float) -> float:
    return min(max_order, max(-max_order, target - position))


def _replay_inputs(
    episode: ReplayEpisode,
    config: ReplayConfig,
    opening_cash: float,
    opening_position: float,
    fill_fractions: Sequence[float] | None,
) -> Sequence[float]:
    if not isfinite(opening_cash) or not -config.max_position_shares <= opening_position <= (
        config.max_position_shares
    ):
        raise ValueError("opening portfolio must be finite and within the position limit")
    horizon = len(episode.spot) - 1
    fractions = (1.0,) * horizon if fill_fractions is None else fill_fractions
    if len(fractions) != horizon or any(not 0 <= fraction <= 1 for fraction in fractions):
        raise ValueError("provide one fill fraction in [0,1] for each trading day")
    return fractions


def _fraction_target_shares(
    policy: Callable[[tuple[float, ...]], float],
    episode: ReplayEpisode,
    config: ReplayConfig,
    day: int,
    position: float,
) -> float:
    fraction = policy(
        features(
            episode.spot[day],
            episode.strike,
            len(episode.spot) - 1 - day,
            config.days_per_year,
            episode.vol_observed[day],
            position,
            config.size_shares,
            config.commission,
        )
    )
    if not isfinite(fraction):
        raise ValueError("policy target must be finite")
    return config.size_shares * min(1.0, max(0.0, fraction))


def _bounded_target(target: float, config: ReplayConfig) -> float:
    if not isfinite(target):
        raise ValueError("policy target must be finite")
    return min(config.max_position_shares, float(config.size_shares), max(0.0, target))


def replay_episode(
    episode: ReplayEpisode,
    config: ReplayConfig,
    policy: Callable[[tuple[float, ...]], float],
    *,
    opening_cash: float = 0.0,
    opening_position: float = 0.0,
    fill_fractions: Sequence[float] | None = None,
) -> ReplayResult:
    """Continuous-lot scalar rollout for training and development fixtures."""
    return replay_target_episode(
        episode,
        config,
        lambda day, position: _fraction_target_shares(policy, episode, config, day, position),
        opening_cash=opening_cash,
        opening_position=opening_position,
        fill_fractions=fill_fractions,
    )


def replay_target_episode(
    episode: ReplayEpisode,
    config: ReplayConfig,
    policy: Callable[[int, float], float],
    *,
    opening_cash: float = 0.0,
    opening_position: float = 0.0,
    fill_fractions: Sequence[float] | None = None,
) -> ReplayResult:
    """Run continuous-lot replay for a policy targeting shares from day and actual holdings."""
    fractions = _replay_inputs(episode, config, opening_cash, opening_position, fill_fractions)
    opening_equity = opening_cash + opening_position * episode.spot[0]
    cash = opening_cash + episode.premium_per_share * config.size_shares
    position = opening_position
    steps = []
    payoff = max(0.0, episode.spot[-1] - episode.strike) * config.size_shares
    for day, fill_fraction in enumerate(fractions):
        target = _bounded_target(policy(day, position), config)
        filled = _admitted_order(target, position, config.max_order_shares) * fill_fraction
        notional = filled * episode.spot[day + 1]
        fee = abs(notional) * config.commission
        funding = cash * config.daily_funding_rate
        cash = cash - notional - fee + funding
        if day == len(fractions) - 1:
            cash -= payoff
        position += filled
        steps.append(ReplayStep(target, filled, position, fee, funding, cash))
    stock_value = position * episode.spot[-1]
    pnl = cash + stock_value - opening_equity
    normalized = pnl / (episode.spot[0] * config.size_shares)
    if not isfinite(normalized):
        raise ValueError("nonfinite episode P&L")
    return ReplayResult(tuple(steps), payoff, stock_value, pnl, normalized)


def replay_booked_episode(
    episode: ReplayEpisode,
    config: ReplayConfig,
    policy: Callable[[tuple[float, ...]], float],
    instrument: Instrument,
    *,
    opening_cash_units: int = 0,
    opening_lots: int = 0,
    fill_fractions: Sequence[float] | None = None,
) -> tuple[HedgeAccount, int]:
    """Return terminal account and P&L in cash units using the #5 ledger.

    Move toward the target by at most the whole lots that fit, then truncate
    the fractional fill toward zero after interpreting the fraction as decimal.
    At most one actual fill per day here.
    """
    lot_micros = instrument.lot_size_micros
    lot_size = lot_micros / 1_000_000
    cash_scale = 10**instrument.cash_decimal_places
    tick_size = instrument.tick_value_per_share / cash_scale
    fractions = _replay_inputs(
        episode,
        config,
        opening_cash_units / cash_scale,
        _shares(opening_lots, lot_micros),
        fill_fractions,
    )
    max_order_lots = _grid_units(config.max_order_shares, lot_size)
    max_position_lots = _grid_units(config.max_position_shares, lot_size)
    price_ticks = tuple(_grid_units(price, tick_size) for price in episode.spot)
    strike_ticks = _grid_units(episode.strike, tick_size)
    account = HedgeAccount(instrument, opening_cash_units, opening_lots)
    opening_equity = account.equity(price_ticks[0])
    account = account.issue(
        ShortCall(
            config.size_shares,
            strike_ticks,
            instrument.price_units(episode.premium_per_share),
            0,
            len(fractions),
        )
    )
    for day, fill_fraction in enumerate(fractions):
        position = _shares(account.net_lots, lot_micros)
        target = _bounded_target(
            _fraction_target_shares(policy, episode, config, day, position), config
        )
        target_lots = _directional_target_lots(
            target, account.net_lots, lot_micros, max_position_lots
        )
        target_lots = min(max_position_lots, target_lots)
        order = _admitted_order(target_lots, account.net_lots, max_order_lots)
        numerator, denominator = Decimal(str(fill_fraction)).as_integer_ratio()
        fill_magnitude = abs(order) * numerator // denominator
        filled_lots = -fill_magnitude if order < 0 else fill_magnitude
        close_ticks = price_ticks[day + 1]
        fills = (Fill(filled_lots, close_ticks),) if filled_lots else ()
        account = account.advance_day(
            close_ticks,
            fills,
            commission=config.commission,
            annual_funding_rate=config.annual_funding_rate,
            days_per_year=config.days_per_year,
        )
    return account, account.pnl(opening_equity, price_ticks[-1])


def _shares(lots: int, lot_micros: int) -> float:
    return float(lots * lot_micros) / SHARE_SCALE


def _unique_lot_boundary(target: float, lots: int, lot_micros: int) -> bool:
    if target != _shares(lots, lot_micros) or any(
        _shares(neighbor, lot_micros) == target
        for neighbor in (lots - 1, lots + 1)
        if -(2**63) <= neighbor < 2**63
    ):
        return False

    micros = lots * lot_micros
    previous, prev_denominator = nextafter(target, -inf).as_integer_ratio()
    following, next_denominator = nextafter(target, inf).as_integer_ratio()
    return (
        previous * SHARE_SCALE <= micros * prev_denominator
        and micros * next_denominator <= following * SHARE_SCALE
    )


def _directional_target_lots(
    target: float, held_lots: int, lot_micros: int, position_cap: int
) -> int:
    """Match the Rust hedge executor's directional integer target before order clipping."""
    opening = _shares(held_lots, lot_micros)
    if target == opening:
        return held_lots

    numerator, denominator = target.as_integer_ratio()
    micros = numerator * SHARE_SCALE
    # Match the executor's signed integer saturation for targets beyond its lot domain.
    bound = (1 << 96) * denominator
    lower, remainder = divmod(max(-bound, min(micros, bound)), denominator * lot_micros)
    upper = lower + bool(remainder)

    if held_lots <= lower:
        desired = (
            upper
            if remainder
            and upper <= position_cap
            and _unique_lot_boundary(target, upper, lot_micros)
            else lower
        )
    else:
        desired = (
            lower
            if remainder
            and lower >= -position_cap
            and _unique_lot_boundary(target, lower, lot_micros)
            else upper
        )
    return max(held_lots, desired) if target > opening else min(held_lots, desired)


def _grid_units(value: float, unit: float) -> int:
    """Undo the NPZ export's integer-to-float grid transform."""
    units = value / unit
    if not isfinite(units):
        raise ValueError("booked replay requires positive grid-aligned prices and limits")
    nearest = round(units)
    best: tuple[float, int] | None = None
    for candidate in (nearest, nearest - 1, nearest + 1):
        if candidate <= 0:
            continue
        reconstructed = candidate * unit
        if not isfinite(reconstructed):
            continue
        error = abs(value - reconstructed)
        tolerance = min(
            0.25 * unit,
            max(
                1e-7 * unit,
                4.0 * sys.float_info.epsilon * max(abs(value), abs(reconstructed)),
            ),
        )
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, candidate)
    if best is None:
        raise ValueError("booked replay requires positive grid-aligned prices and limits")
    return best[1]


def entropic_risk(pnl_by_commission: Mapping[float, Sequence[float]]) -> float:
    """Average five per-commission log-mean-exp risks of normalized net P&L."""
    if set(pnl_by_commission) != set(COMMISSION_GRID):
        raise ValueError("provide all five commission groups")
    risks = []
    for commission in COMMISSION_GRID:
        values = pnl_by_commission[commission]
        if len(values) == 0 or any(not isfinite(pnl) for pnl in values):
            raise ValueError("each commission group needs finite normalized P&L")
        # Center before scaling so finite extreme P&L cannot overflow the offset.
        worst = min(values)
        mean_exp = fsum(exp(-RISK_AVERSION * (pnl - worst)) for pnl in values) / len(values)
        risks.append(-worst + log(mean_exp) / RISK_AVERSION)
    return fsum(risk / len(COMMISSION_GRID) for risk in risks)
