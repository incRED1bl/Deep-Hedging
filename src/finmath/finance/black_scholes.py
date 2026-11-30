"""No-dividend European call; sigma and continuous rate are annual fractions.

Source: Black & Scholes (1973), https://doi.org/10.1086/260062.
AI assistance: ChatGPT; checked against analytic limits and finite differences.
"""

from dataclasses import dataclass
from math import erf, erfc, exp, isfinite, log, log1p, pi, sqrt, ulp
from sys import float_info

from .accounting import RATE_SCALE, _rate_units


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
    if not all(isfinite(value) for value in (spot, strike, years, volatility, rate)):
        raise ValueError("pricing inputs must be finite")
    if spot <= 0 or strike <= 0 or years < 0 or volatility < 0:
        raise ValueError("positive prices, nonnegative time and volatility required")
    if years == 0:
        gap = spot - strike
        return CallMetrics(max(gap, 0.0), _step_delta(gap), None if gap == 0 else 0.0, 0.0)

    log_discount = -rate * years
    try:
        discounted_strike = strike * exp(log_discount)
    except OverflowError:
        log_strike = log(strike) + log_discount
        discounted_strike = exp(log_strike) if log_strike <= log(float_info.max) else float("inf")
    total_vol = volatility * sqrt(years)
    if not isfinite(total_vol):
        raise ValueError("total volatility exceeds float range")
    gap = spot - discounted_strike
    # Exponentiation amplifies rounding in the compounded log discount.
    if (
        spot != strike
        and log_discount != 0
        and isfinite(discounted_strike)
        and abs(gap) <= max(ulp(discounted_strike), discounted_strike * ulp(log_discount))
    ):
        gap = 0.0
    if total_vol == 0:
        vega = spot * sqrt(years / (2 * pi)) if gap == 0 else 0.0
        return CallMetrics(max(gap, 0.0), _step_delta(gap), None if gap == 0 else 0.0, vega)

    forward_log = _forward_log_moneyness(spot, strike, log_discount, discounted_strike, gap)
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
        discounted_probability = (
            exp(log(strike) + log_discount + _log_cdf(d2))
            if d2 < -10 or not isfinite(discounted_strike)
            else discounted_strike * _cdf(d2)
        )
        price = spot * delta - discounted_probability
    gamma = density / spot / total_vol
    vega = spot * density * sqrt(years)
    if not all(isfinite(value) for value in (price, gamma, vega)):
        raise ValueError("price or Greek exceeds float range")
    return CallMetrics(min(spot, max(intrinsic, price)), delta, gamma, vega)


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


def _log_cdf(value: float) -> float:
    if value >= -10:
        return log(_cdf(value))
    # Mills expansion by integration by parts; stop before terms grow.
    inverse_square = 1 / (value * value)
    series = term = 1.0
    for n in range(1, 100):
        following = -term * (2 * n - 1) * inverse_square
        if abs(following) >= abs(term):
            break
        updated = series + following
        if updated == series:
            break
        series, term = updated, following
    return -0.5 * value * value - log(-value) - 0.5 * log(2 * pi) + log(series)


def _step_delta(gap: float) -> float:
    return 1.0 if gap > 0 else 0.0 if gap < 0 else 0.5
