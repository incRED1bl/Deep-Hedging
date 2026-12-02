"""No-dividend European call; sigma and continuous rate are annual fractions.

Source: Black & Scholes (1973), https://doi.org/10.1086/260062.
AI assistance: ChatGPT; checked against analytic limits and finite differences.
"""

from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from math import erf, erfc, exp, isfinite, log, log1p, pi, sqrt
from sys import float_info

from ._extended_black_scholes import extended_call
from .accounting import RATE_SCALE, _rate_units

_Discount = tuple[Fraction, int]


@dataclass(frozen=True)
class CallMetrics:
    price: float
    delta: float
    gamma: float | None
    vega: float


def funding_to_continuous_rate(annual_simple_rate: float, days_per_year: int = 252) -> float:
    """Match (1 + simple_rate / D)**days before cash rounding in the ledger."""
    if not isfinite(annual_simple_rate) or type(days_per_year) is not int or days_per_year <= 0:
        raise ValueError("finite funding rate and positive day count required")
    rate_units = _rate_units(annual_simple_rate)
    principal = RATE_SCALE * days_per_year
    funded = principal + rate_units
    if funded <= 0:
        raise ValueError("daily funding factor must be positive")
    if funded * 2 < principal:
        return days_per_year * log(funded / principal)
    return days_per_year * log1p((rate_units / RATE_SCALE) / days_per_year)


def funded_european_call(
    spot: float,
    strike: float,
    remaining_days: int,
    volatility: float,
    annual_simple_rate: float = 0.0,
    days_per_year: int = 252,
) -> CallMetrics:
    """Call under ledger funding, retaining the integer horizon and daily ratio.

    Compare spot to K * discount rounded once to binary64 in absolute price units.
    Rust first rounds S_ticks / K_ticks to moneyness; boundary deltas can differ.
    Full pricing rejects nonfinite Greeks, including right-hand vega at sigma=0.
    Use this entry point for discrete funding; a continuous float rate loses its source.
    """
    rate, discount = _funding_inputs(remaining_days, annual_simple_rate, days_per_year)
    return _european_call(
        spot, strike, remaining_days / days_per_year, volatility, rate, discount=discount
    )


def funded_call_delta(
    spot: float,
    strike: float,
    remaining_days: int,
    volatility: float,
    annual_simple_rate: float = 0.0,
    days_per_year: int = 252,
) -> float:
    """Finite hedge delta without evaluating an unused price, gamma or vega."""
    rate, discount = _funding_inputs(remaining_days, annual_simple_rate, days_per_year)
    discounted_strike, gap, total_vol, forward_log = _call_inputs(
        spot, strike, remaining_days / days_per_year, volatility, rate, discount=discount
    )
    if remaining_days == 0 or volatility == 0:
        return _step_delta(gap)
    # Delta has no price-scale multipliers or subtraction of normal-tail legs.
    if float_info.min <= total_vol <= 100:
        return _cdf(forward_log / total_vol + total_vol / 2)
    return extended_call(
        spot,
        strike,
        remaining_days / days_per_year,
        volatility,
        rate,
        funded_strike=discounted_strike,
        delta_only=True,
    )[1]


def _funding_inputs(
    remaining_days: int, annual_simple_rate: float, days_per_year: int
) -> tuple[float, _Discount]:
    if type(remaining_days) is not int or not 0 <= remaining_days < 2**32:
        raise ValueError("remaining days must be a uint32 integer")
    rate = funding_to_continuous_rate(annual_simple_rate, days_per_year)
    principal = RATE_SCALE * days_per_year
    ratio = Fraction(principal, principal + _rate_units(annual_simple_rate))
    return rate, (ratio, remaining_days)


def _rounded_funded_strike(strike: float, discount: _Discount) -> float:
    """Round K * ratio**days once, without an unbounded exact integer power.

    Small powers are cheap to compute exactly. Larger powers use directed
    decimal arithmetic: both endpoints enclose the exact rational result.
    Increase precision until both round to the same binary64 number. Work
    scales with log(days), rather than constructing integers of O(days) bits.
    """
    ratio, days = discount
    if max(ratio.numerator, ratio.denominator).bit_length() * days <= 4096:
        try:
            return float(Fraction(str(strike)) * ratio**days)
        except OverflowError:
            return float("inf")
    precision = 36
    while True:
        down = Context(prec=precision, rounding=ROUND_FLOOR, Emax=MAX_EMAX, Emin=MIN_EMIN)
        up = Context(prec=precision, rounding=ROUND_CEILING, Emax=MAX_EMAX, Emin=MIN_EMIN)
        numerator, denominator = Decimal(ratio.numerator), Decimal(ratio.denominator)
        lower = down.divide(numerator, denominator)
        upper = up.divide(numerator, denominator)
        low_value = high_value = Decimal(str(strike))
        exponent = days
        while exponent:
            if exponent & 1:
                low_value = down.multiply(low_value, lower)
                high_value = up.multiply(high_value, upper)
            exponent >>= 1
            if exponent:
                lower = down.multiply(lower, lower)
                upper = up.multiply(upper, upper)
        low_float, high_float = float(low_value), float(high_value)
        if low_float == high_float:
            return low_float
        precision *= 2


def european_call(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    rate: float = 0.0,
) -> CallMetrics:
    """Price and per-share delta/gamma/vega; vega is per unit sigma, not per 1%.

    At a deterministic payoff kink delta=0.5 is a convention and gamma=None:
    a classical second derivative does not exist there. Vega at sigma=0 is
    the right derivative; at expiry vega=0. No volatility floor is introduced.
    """
    return _european_call(spot, strike, years, volatility, rate)


def _european_call(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    rate: float,
    *,
    discount: _Discount | None = None,
) -> CallMetrics:
    discounted_strike, gap, total_vol, forward_log = _call_inputs(
        spot, strike, years, volatility, rate, discount=discount
    )
    if years == 0:
        return CallMetrics(max(gap, 0.0), _step_delta(gap), None if gap == 0 else 0.0, 0.0)
    if volatility == 0:
        vega = spot * (sqrt(years) / sqrt(2 * pi)) if gap == 0 else 0.0
        if not isfinite(vega):
            raise ValueError("price or Greek exceeds float range")
        return CallMetrics(max(gap, 0.0), _step_delta(gap), None if gap == 0 else 0.0, vega)
    if _needs_extended(spot, strike, years, total_vol, forward_log):
        return CallMetrics(
            *extended_call(
                spot,
                strike,
                years,
                volatility,
                rate,
                funded_strike=discounted_strike if discount is not None else None,
            )
        )
    d1 = forward_log / total_vol + total_vol / 2
    d2 = d1 - total_vol
    delta = _cdf(d1)
    density = exp(-0.5 * d1 * d1) / sqrt(2 * pi)
    intrinsic = max(gap, 0.0)
    if forward_log == 0.0:
        price = spot * erf(total_vol / (2 * sqrt(2)))
    # Evaluate the out-of-the-money leg, then use parity for an ITM call.
    elif gap > 0.0:
        price = intrinsic + discounted_strike * _cdf(-d2) - spot * _cdf(-d1)
    else:
        price = spot * delta - discounted_strike * _cdf(d2)
    gamma = density / spot / total_vol
    vega = spot * density * sqrt(years)
    if not all(isfinite(value) for value in (price, gamma, vega)):
        raise ValueError("price or Greek exceeds float range")
    return CallMetrics(min(spot, max(intrinsic, price)), delta, gamma, vega)


def _needs_extended(
    spot: float, strike: float, years: float, total_vol: float, forward_log: float
) -> bool:
    """Keep common market scales in binary64; isolate cancellation and range limits."""
    if not (1e-100 <= spot <= 1e100 and 1e-100 <= strike <= 1e100):
        return True
    if not (1e-100 <= years <= 1e100 and 1e-4 <= total_vol <= 100):
        return True
    return abs(forward_log / total_vol) + total_vol / 2 > 8


def _discounted_strike(strike: float, log_discount: float) -> float:
    if -700 <= log_discount <= 700:
        return strike * exp(log_discount)
    log_value = log(strike) + log_discount
    if log_value > 710:
        return float("inf")
    if log_value < -746:
        return 0.0
    # Discount factors can underflow even when the absolute strike is ordinary.
    context = Context(prec=80)
    return float(context.multiply(Decimal(strike), context.exp(Decimal(log_discount))))


def _call_inputs(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    rate: float,
    *,
    discount: _Discount | None = None,
) -> tuple[float, float, float, float]:
    """Shared validation and numerical terms for full pricing and delta-only queries."""
    if not all(isfinite(value) for value in (spot, strike, years, volatility, rate)):
        raise ValueError("pricing inputs must be finite")
    if spot <= 0 or strike <= 0 or years < 0 or volatility < 0:
        raise ValueError("positive prices, nonnegative time and volatility required")
    if years == 0:
        return strike, spot - strike, 0.0, 0.0

    log_discount = -rate * years
    discounted_strike = (
        _rounded_funded_strike(strike, discount)
        if discount is not None
        else _discounted_strike(strike, log_discount)
    )
    total_vol = volatility * sqrt(years)
    gap = spot - discounted_strike
    if volatility == 0:
        return discounted_strike, gap, total_vol, 0.0

    forward_log = (
        0.0
        if discount is not None and gap == 0.0 and spot != strike
        else _forward_log_moneyness(spot, strike, log_discount, discounted_strike, gap)
    )
    return discounted_strike, gap, total_vol, forward_log


def _forward_log_moneyness(
    spot: float,
    strike: float,
    log_discount: float,
    discounted_strike: float,
    gap: float,
) -> float:
    if spot == strike:
        return -log_discount
    if abs(spot - strike) <= 0.5 * max(spot, strike):
        log_ratio = log1p((spot - strike) / strike)
    else:
        log_ratio = log(spot) - log(strike)
    forward_log = log_ratio - log_discount
    if (
        log_discount != 0
        and 0 < discounted_strike < float("inf")
        and abs(forward_log) < min(abs(log_ratio), abs(log_discount), log(2))
    ):
        return log1p(gap / discounted_strike)
    return forward_log


def _cdf(value: float) -> float:
    return 0.5 * erfc(-value / sqrt(2))


def _step_delta(gap: float) -> float:
    return 1.0 if gap > 0 else 0.0 if gap < 0 else 0.5
