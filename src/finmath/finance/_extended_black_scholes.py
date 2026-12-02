"""Bounded extended-range arithmetic for exceptional Black--Scholes inputs.

The ordinary binary64 path lives in black_scholes.py. This path retains small
products and differences until the final rounding, without a runtime dependency.
AI assistance: ChatGPT; checked against independent high-precision fixtures.
"""

from decimal import Context, Decimal, localcontext
from fractions import Fraction
from math import isfinite

# More precision than binary64 needs, including cancellation in the CDF series.
_SQRT_TWO_PI = Decimal(
    "2.506628274631000502415765284811045253006986740609938316629923576342293654607841975"
)
_HALF = Decimal("0.5")
_ZERO = Decimal(0)
_ONE = Decimal(1)


def _density(value: Decimal) -> Decimal:
    # Across finite binary64 inputs, even the largest Greek multiplier is below
    # 1e810. At |d| > 100, every density-weighted result rounds to binary64 zero.
    return _ZERO if abs(value) > 100 else (-value * value / 2).exp() / _SQRT_TWO_PI


def _normal_integral(value: Decimal, precision: int) -> Decimal:
    """Integral of the normal density from zero to value, for |value| < 8."""
    term = total = value
    square = -value * value / 2
    threshold = Decimal(10) ** (10 - precision)
    n = 0
    while True:
        n += 1
        term *= square / n
        addition = term / (2 * n + 1)
        total += addition
        if abs(addition) < threshold:
            return total / _SQRT_TWO_PI


def _mills(value: Decimal, precision: int) -> Decimal:
    """Phi(-x) / phi(x), x >= 0; Laplace's fraction avoids tiny tail factors."""
    if value < 8:
        return (_HALF - _normal_integral(value, precision)) / _density(value)
    tail = _ZERO
    # At x >= 8, 200 levels give substantially more than binary64 precision.
    # Unlike a tail power series, the fraction also converges at the boundary.
    for n in range(200, 0, -1):
        tail = Decimal(n) / (value + tail)
    return _ONE / (value + tail)


def _cdf(value: Decimal, precision: int) -> Decimal:
    if abs(value) < 8:
        return _HALF + _normal_integral(value, precision)
    tail = _density(value) * _mills(abs(value), precision)
    return tail if value < 0 else _ONE - tail


def _expm1(value: Decimal, precision: int) -> Decimal:
    if abs(value) >= _HALF:
        return value.exp() - 1
    term = total = value
    threshold = abs(value) * Decimal(10) ** (10 - precision)
    n = 1
    while term:
        n += 1
        term *= value / n
        total += term
        if abs(term) <= threshold:
            break
    return total


def _otm_value(smaller: Decimal, d1: Decimal, d2: Decimal, precision: int) -> Decimal:
    """OTM value; the two normal-tail legs share the same scaled density."""
    density = _density(d1)
    width = d1 - d2
    if width < Decimal("0.01"):
        # Integrate the local Taylor series of -R'(x). Evaluating two R values
        # separately would amplify their approximation mismatch by 1/width,
        # especially when the arguments straddle the central/tail boundary.
        midpoint = -(d1 + d2) / 2
        previous = _mills(midpoint, precision)
        derivative = midpoint * previous - 1
        difference = -width * derivative
        power = width
        for order in range(2, 8):
            previous, derivative = derivative, midpoint * derivative + (order - 1) * previous
            if order % 2:
                power *= width * width
                divisor = {3: 24, 5: 1920, 7: 322560}[order]
                difference -= power * derivative / divisor
        return smaller * density * difference
    if d1 <= 0:
        return smaller * density * (_mills(-d1, precision) - _mills(-d2, precision))
    return smaller * (_cdf(d1, precision) - density * _mills(-d2, precision))


def extended_call(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    rate: float,
    *,
    funded_strike: float | None = None,
    delta_only: bool = False,
) -> tuple[float, float, float, float]:
    """Positive-time, positive-volatility metrics rounded once at their output.

    Precision grows only with the number of cancelled volatility digits (at
    most 486 for binary64 inputs). Huge rates and d values never grow precision.
    The funded absolute-strike convention matches the ordinary pricing path.
    """
    with localcontext(Context(prec=80)) as context:
        s, k, t, sigma, r = map(Decimal, (spot, strike, years, volatility, rate))
        root_t = t.sqrt()
        total_vol = sigma * root_t
        context.prec = precision = 80 + max(0, -total_vol.adjusted())
        root_t = t.sqrt()
        total_vol = sigma * root_t
        log_ratio = (s / k).ln()
        log_discount = -r * t
        forward_log = log_ratio - log_discount
        rounded_boundary = False
        if funded_strike is not None and spot != strike and 0 < funded_strike < float("inf"):
            if spot == funded_strike or abs(forward_log) < min(
                abs(log_ratio), abs(log_discount), Decimal("0.6931471805599453")
            ):
                forward_log = (s / Decimal(funded_strike)).ln()
                rounded_boundary = True
        if rounded_boundary:
            d1 = forward_log / total_vol + total_vol / 2
        else:
            # Combine drift before multiplying by time. This also handles
            # r = -sigma**2/2 when each uncombined standardized term overflows.
            drift = Fraction(rate) + Fraction(volatility) ** 2 / 2
            exact_drift = Decimal(drift.numerator) / Decimal(drift.denominator)
            d1 = (log_ratio + exact_drift * t) / total_vol
        d2 = d1 - total_vol
        delta = float(_cdf(d1, precision))
        if delta_only:
            return 0.0, delta, 0.0, 0.0
        density = _density(d1)
        gamma = float(density / s / total_vol)
        vega = float(s * density * root_t)
        if forward_log == 0:
            price = (
                s * 2 * _normal_integral(total_vol / 2, precision)
                if total_vol < 16
                else s * (1 - 2 * _cdf(-total_vol / 2, precision))
            )
        elif forward_log < 0:
            price = _otm_value(s, d1, d2, precision)
        else:
            if forward_log > 2000:
                price = s
            else:
                discounted = s * (-forward_log).exp()
                intrinsic = -s * _expm1(-forward_log, precision)
                price = intrinsic + _otm_value(discounted, -d2, -d1, precision)
        result = float(price), delta, gamma, vega
        if not all(isfinite(value) for value in result):
            raise ValueError("price or Greek exceeds float range")
        return result
