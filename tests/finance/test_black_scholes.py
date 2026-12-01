"""Analytic limits and numerical derivatives, independent of simulator code.

AI assistance: ChatGPT; inputs and tolerances are explicit below.
"""

import json
import math
from decimal import localcontext
from fractions import Fraction
from pathlib import Path

import pytest

from finmath.finance import (
    Instrument,
    european_call,
    funded_call_delta,
    funded_european_call,
    funding_to_continuous_rate,
)


def test_standard_call_value_and_greeks() -> None:
    value = european_call(100, 100, 1, 0.2, 0.05)
    assert value.price == pytest.approx(10.450583572185565, abs=1e-12)
    assert value.delta == pytest.approx(0.6368306511756191, abs=1e-12)
    assert value.gamma == pytest.approx(0.018762017345846895, abs=1e-14)
    assert value.vega == pytest.approx(37.52403469169379, abs=1e-12)


@pytest.mark.parametrize("spot", [60, 95, 100, 105, 160])
@pytest.mark.parametrize("rate", [-0.03, 0, 0.05])
def test_greeks_against_price_finite_differences(spot: float, rate: float) -> None:
    strike, years, sigma, h = 100, 20 / 252, 0.3, 0.01
    value = european_call(spot, strike, years, sigma, rate)
    lo = european_call(spot - h, strike, years, sigma, rate).price
    hi = european_call(spot + h, strike, years, sigma, rate).price
    assert value.delta == pytest.approx((hi - lo) / (2 * h), abs=1e-7)
    assert value.gamma == pytest.approx((hi - 2 * value.price + lo) / h**2, abs=2e-8)
    dv = 1e-5
    numeric_vega = (
        european_call(spot, strike, years, sigma + dv, rate).price
        - european_call(spot, strike, years, sigma - dv, rate).price
    ) / (2 * dv)
    assert value.vega == pytest.approx(numeric_vega, abs=1e-7)
    assert 0 <= value.delta <= 1
    assert value.gamma is not None and value.gamma >= 0
    assert max(spot - strike * math.exp(-rate * years), 0) <= value.price <= spot


@pytest.mark.parametrize("spot,delta", [(90, 0), (100, 0.5), (110, 1)])
def test_expiry_intrinsic_and_delta_convention(spot: float, delta: float) -> None:
    value = european_call(spot, 100, 0, 0.2)
    assert value.price == max(spot - 100, 0)
    assert value.delta == delta
    assert value.gamma == (None if spot == 100 else 0)
    assert value.vega == 0


def test_zero_and_small_volatility_without_an_artificial_floor() -> None:
    zero = european_call(100, 100, 1, 0)
    assert zero.price == 0 and zero.delta == 0.5 and zero.gamma is None
    assert zero.vega == pytest.approx(100 / math.sqrt(2 * math.pi))
    tiny = european_call(100, 100, 1, 1e-10)
    assert tiny.price == pytest.approx(100 * 1e-10 / math.sqrt(2 * math.pi), abs=2e-14)
    assert math.isfinite(tiny.gamma)
    deterministic = european_call(120, 100, 1, 0, 0.25)
    assert deterministic.price == pytest.approx(120 - 100 * math.exp(-0.25))
    assert deterministic.delta == 1 and deterministic.gamma == deterministic.vega == 0


def test_price_discount_matches_the_ledgers_daily_funding_factor() -> None:
    rate = funding_to_continuous_rate(0.25, 1)
    assert european_call(120, 100, 1, 0, rate).price == pytest.approx(40)
    r = funding_to_continuous_rate(0.05, 252)
    assert math.exp(r * 20 / 252) == pytest.approx((1 + 0.05 / 252) ** 20)
    assert funding_to_continuous_rate(0) == 0
    assert funding_to_continuous_rate(1e-10) == 0  # The ledger quantizes rates to 1e-9.
    with pytest.raises(ValueError):
        funding_to_continuous_rate(-1, 1)


@pytest.mark.parametrize("spot,delta", [(41.99, 0), (42.0, 0.5), (42.01, 1)])
def test_deterministic_funded_strike_and_adjacent_ticks(spot: float, delta: float) -> None:
    years = 1 / 252
    at_boundary = spot == 42.0
    call = funded_european_call(spot, 42.01, 1, 0, 0.06, 252)
    assert call.price == pytest.approx(0.01 if delta == 1 else 0)
    assert call.delta == delta
    assert call.gamma == (None if at_boundary else 0)
    assert call.vega == pytest.approx(42.0 * math.sqrt(years / (2 * math.pi)) if at_boundary else 0)


def test_tiny_atm_premium_does_not_round_up_from_cdf_cancellation() -> None:
    precisely_booked = Instrument(8, 1_000_000, 10_000)
    call = european_call(100, 100, 1, 1.253313886652673e-10)
    assert call.price == pytest.approx(4.999999e-9, rel=1e-12, abs=0)
    assert precisely_booked.price_units(call.price) == 0
    funded = european_call(100, 100, 1, 1e-20, 1e-17)
    assert funded.delta == 1.0


@pytest.mark.parametrize("sigma", [1e-15, 1e-20])
def test_exact_forward_strike_with_nonzero_funding_and_tiny_sigma(sigma: float) -> None:
    call = funded_european_call(80, 100, 1, sigma, 0.25, 1)
    assert call.delta == pytest.approx(0.5, abs=1e-12)
    assert call.price == pytest.approx(80 * sigma / math.sqrt(2 * math.pi), rel=1e-12, abs=0)

    daily_call = funded_european_call(42.0, 42.01, 1, sigma, 0.06, 252)
    assert daily_call.delta == pytest.approx(0.5, abs=1e-12)
    assert daily_call.price == pytest.approx(
        42.0 * sigma * math.sqrt(1 / (252 * 2 * math.pi)), rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    "args",
    [
        (0, 100, 1, 0.2),
        (100, -1, 1, 0.2),
        (100, 100, -1, 0.2),
        (100, 100, 1, -0.2),
        (float("nan"), 100, 1, 0.2),
        (100, 100, 1, float("inf")),
        (100, 100, 1, 0.2, float("nan")),
    ],
)
def test_invalid_pricing_inputs_are_rejected(args: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        european_call(*args)


def test_shared_pricing_fixtures() -> None:
    path = Path(__file__).parent.parent / "fixtures/finance-reference.json"
    for case in json.loads(path.read_text())["pricing_cases"]:
        metrics = european_call(
            *(case[key] for key in ("spot", "strike", "years", "volatility", "rate"))
        )
        for key in ("price", "delta", "gamma", "vega"):
            assert getattr(metrics, key) == pytest.approx(case[key], abs=1e-12)


def test_shared_funding_pricing_fixtures() -> None:
    path = Path(__file__).parent.parent / "fixtures/finance-reference.json"
    fixture = json.loads(path.read_text())
    instrument = Instrument(**fixture["instrument"])
    for case in fixture["funding_pricing_cases"]:
        days_per_year = case["days_per_year"]
        metrics = funded_european_call(
            case["spot"],
            case["strike"],
            case["remaining_days"],
            case["volatility"],
            case["annual_simple_rate"],
            days_per_year,
        )
        assert instrument.price_units(metrics.price) == case["expected_price_units"], case["name"]
        assert metrics.delta == case["expected_delta"], case["name"]


@pytest.mark.parametrize(
    "strike,expected_delta",
    [
        (1999999.999999999, 1.0),
        (2000000, 0.5),
        (2000000.000000001, 0.0),
    ],
)
def test_near_money_large_spot_with_tiny_sigma_and_zero_rate(
    strike: float, expected_delta: float
) -> None:
    spot = 2_000_000
    call = european_call(spot, strike, 1, 1e-17, 0)
    assert call.delta == expected_delta
    assert math.isfinite(call.price)
    assert max(spot - strike, 0.0) <= call.price <= spot
    assert call.gamma is not None and math.isfinite(call.gamma) and call.gamma >= 0
    assert math.isfinite(call.vega) and call.vega >= 0


@pytest.mark.parametrize("sigma", [0, 1e-20])
def test_compounded_negative_funding_preserves_exact_forward_strike(sigma: float) -> None:
    call = funded_european_call(64, 1, 6, sigma, -0.5, 1)
    assert call.delta == pytest.approx(0.5, abs=1e-12)
    assert call.vega == pytest.approx(64 * math.sqrt(6 / (2 * math.pi)))
    assert call.gamma is None if sigma == 0 else call.gamma > 0
    assert call.price == pytest.approx(
        64 * math.erf(sigma * math.sqrt(6) / (2 * math.sqrt(2))), rel=1e-12, abs=0
    )
    for spot, delta in [(63.99, 0), (64.01, 1)]:
        assert funded_european_call(spot, 1, 6, sigma, -0.5, 1).delta == delta


def test_extreme_discount_retains_nonzero_tail_term() -> None:
    call = funded_european_call(1, 1, 1100, math.sqrt(2 * math.log(2)), -0.5, 1)
    assert call.price == pytest.approx(0.4897905660739707, abs=2e-13)
    assert call.delta == pytest.approx(0.5, abs=1e-13)
    assert math.isfinite(call.gamma) and math.isfinite(call.vega)
    deterministic = funded_european_call(1, 1, 1100, 0, -0.5, 1)
    assert deterministic.price == deterministic.delta == deterministic.vega == 0


def test_funding_near_minus_one_uses_exact_integer_factor() -> None:
    # _rate_units matches the ledger's binary64 multiplication and half-away rounding.
    rate = funding_to_continuous_rate(-251.999999999, 252)
    expected = 252 * math.log(1 / 252_000_000_000)
    assert rate == expected
    call = funded_european_call(252_000_000_000, 1, 1, 1e-4, -251.999999999, 252)
    assert call.price == pytest.approx(633301.24, abs=0.02)
    assert call.delta == pytest.approx(0.50000125655, abs=1e-10)
    # A float rate which quantizes to funded=16, although daily_rate rounds to -1.
    annual_rate = math.nextafter(-100_000_000.0, 0)
    assert funding_to_continuous_rate(annual_rate, 100_000_000) == 100_000_000 * math.log(
        16 / 100_000_000_000_000_000
    )


@pytest.mark.parametrize("value", [-10.001, -12, -20, -30, -37])
def test_extended_normal_tail_delta_matches_independent_erfc(value: float) -> None:
    expected = math.log(0.5 * math.erfc(-value / math.sqrt(2)))
    delta = european_call(1, 1, 1, 1, value - 0.5).delta
    assert math.log(delta) == pytest.approx(expected, abs=2e-13, rel=0)


@pytest.mark.parametrize("sigma", [0, 1e-20])
def test_two_discrete_days_preserve_exact_funded_strike(sigma):
    call = funded_european_call(4, 1, 2, sigma, -126, 252)
    assert call.delta == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize(
    "spot,expected",
    [
        (1048575.999999999, 0),
        (1048576, 0.5),
        (1048576.000000001, 1),
    ],
)
def test_compounded_strike_neighbours_are_not_snapped(spot, expected):
    assert funded_european_call(spot, 1, 20, 0, -0.5, 1).delta == expected


def test_funding_near_but_below_strike_is_not_atm():
    assert funded_european_call(99_999_999, 100_000_000, 1, 0, 0.00000252, 252).delta == 0


@pytest.mark.parametrize("days_per_year", [1, 252, 360])
@pytest.mark.parametrize("remaining_days", [1, 2, 6, 20, 60])
def test_discrete_half_funding_preserves_strike_and_adjacent_floats(days_per_year, remaining_days):
    boundary = float(2**remaining_days)
    for spot, delta in [
        (math.nextafter(boundary, 0), 0),
        (boundary, 0.5),
        (math.nextafter(boundary, math.inf), 1),
    ]:
        for sigma in (0, 1e-20):
            call = funded_european_call(
                spot, 1, remaining_days, sigma, -days_per_year / 2, days_per_year
            )
            assert call.delta == pytest.approx(delta, abs=1e-12)
            if sigma == 0:
                assert call.gamma == (None if delta == 0.5 else 0)
                assert call.price == max(spot - boundary, 0)


@pytest.mark.parametrize("remaining_days", [-1, 1.5, True, 2**32])
def test_discrete_pricing_rejects_invalid_integer_horizon(remaining_days):
    with pytest.raises(ValueError, match="uint32"):
        funded_european_call(100, 100, remaining_days, 0.2)


def test_discrete_extreme_horizon_does_not_build_unbounded_integer_powers():
    call = funded_european_call(1, 1, 2**32 - 1, 0, -0.5, 1)
    assert call.price == call.delta == call.vega == 0


def test_continuous_pricing_does_not_snap_distinct_strikes():
    for strike, expected in [
        (math.nextafter(1.0, 0), 1),
        (1.0, 0.5),
        (math.nextafter(1.0, math.inf), 0),
    ]:
        assert european_call(1.0, strike, 1, 0, 0).delta == expected


@pytest.mark.parametrize("annual_rate,expected", [(1e-9, 1.0), (-1e-9, 0.0)])
def test_small_daily_funding_is_not_lost_when_spot_equals_strike(annual_rate, expected):
    assert funded_european_call(1, 1, 1, 1e-20, annual_rate, 100_000_000).delta == expected


@pytest.mark.parametrize(
    "spot,days,sigma,rate,day_count,expected",
    [
        (1, 1, 1e-308, 0, 252, 0.5),
        (1, 1, 1e-309, 0, 252, 0.5),
        (1, 1, 1e-320, 0, 252, 0.5),
        (4, 2, 1e-309, -126, 252, 0.5),
        (float(2**1023), 1023, 0, -0.5, 1, 0.5),
        (
            float(2**1023),
            1023,
            0.01,
            -0.5,
            1,
            0.5 * math.erfc(-0.01 * math.sqrt(1023) / (2 * math.sqrt(2))),
        ),
    ],
)
def test_delta_only_remains_finite_when_full_greeks_overflow(
    spot, days, sigma, rate, day_count, expected
):
    with pytest.raises(ValueError, match="Greek"):
        funded_european_call(spot, 1, days, sigma, rate, day_count)
    assert funded_call_delta(spot, 1, days, sigma, rate, day_count) == pytest.approx(
        expected, abs=1e-14
    )


def test_continuous_zero_volatility_rejects_nonfinite_right_vega():
    with pytest.raises(ValueError, match="Greek"):
        european_call(1e308, 1e308, 100, 0)
    # Expiry has zero vega, and off-boundary deterministic calls have zero right vega.
    expiry = european_call(1e308, 1e308, 0, 0)
    off_boundary = european_call(1e308, 1, 100, 0)
    assert expiry.delta == 0.5 and expiry.vega == 0
    assert off_boundary.delta == 1 and off_boundary.vega == 0


def test_funded_absolute_prices_and_rounded_moneyness_have_distinct_boundaries():
    spot, strike, days = 90.522271907, 100.04159, 504
    discount = Fraction(5040, 5041) ** days
    assert float(Fraction(str(strike)) * discount) == spot
    # Dividing first rounds to a different grid, just as Rust CallPricing::terms does.
    assert spot / strike == 0.9048463934549621 < float(discount)
    assert funded_european_call(spot, strike, days, 0, 0.05).delta == 0.5
    assert funded_call_delta(spot, strike, days, 0, 0.05) == 0.5
    assert funded_call_delta(spot / strike, 1, days, 0, 0.05) == 0


@pytest.mark.parametrize(
    "spot,days,sigma,rate",
    [
        (90, 0, 0.2, 0),
        (100, 20, 0, 0),
        (100, 20, 0.2, 0),
        (80, 1, 1e-20, 0.25),
        (120, 20, 0.3, -0.01),
    ],
)
def test_delta_only_and_full_pricing_share_terms(spot, days, sigma, rate):
    assert (
        funded_call_delta(spot, 100, days, sigma, rate)
        == funded_european_call(spot, 100, days, sigma, rate).delta
    )


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 1, 0.2),
        (1, 0, 1, 0.2),
        (1, 1, -1, 0.2),
        (1, 1, 1, -0.2),
        (1, 1, 1, math.inf),
        (1, 1, 1, 0.2, -252),
    ],
)
def test_delta_only_preserves_invalid_input_rejection(args):
    with pytest.raises(ValueError):
        funded_call_delta(*args)


@pytest.mark.parametrize("sigma", [0, 1e-20])
def test_two_year_funded_boundary_and_adjacent_floats(sigma):
    boundary = 92.204489934
    assert float(Fraction("101.90071") * Fraction(5040, 5041) ** 504) == boundary
    for spot, expected in [
        (math.nextafter(boundary, 0), 0),
        (boundary, 0.5),
        (math.nextafter(boundary, math.inf), 1),
    ]:
        assert funded_call_delta(spot, 101.90071, 504, sigma, 0.05) == expected
        call = funded_european_call(spot, 101.90071, 504, sigma, 0.05)
        assert call.delta == expected
        if sigma == 0:
            assert call.price == max(spot - boundary, 0)
        elif spot == boundary:
            assert call.price == pytest.approx(
                boundary * math.erf(sigma * math.sqrt(2) / (2 * math.sqrt(2))),
                rel=1e-14,
                abs=0,
            )


@pytest.mark.parametrize("days", [1, 20, 107, 108, 252, 504, 1024, 4096, 8192])
@pytest.mark.parametrize("rate_units", [-126_000_000_000, -50_000_000, -1, 0, 1, 50_000_000])
def test_funded_boundaries_against_unbounded_rational_oracle(days, rate_units):
    # Independent exact powers cross the old 4096-bit cutoff in both directions.
    strike = 101.90071
    exact = Fraction(str(strike)) * Fraction(252_000_000_000, 252_000_000_000 + rate_units) ** days
    try:
        boundary = float(exact)
    except OverflowError:
        boundary = math.inf
    if not math.isfinite(boundary):
        assert funded_call_delta(1, strike, days, 0, rate_units / 1e9) == 0
        assert funded_european_call(1, strike, days, 0, rate_units / 1e9).price == 0
        return
    if boundary == 0:
        assert funded_call_delta(1, strike, days, 0, rate_units / 1e9) == 1
        assert funded_european_call(1, strike, days, 0, rate_units / 1e9).price == 1
        return
    for spot, expected in [
        (math.nextafter(boundary, 0), 0),
        (boundary, 0.5),
        (math.nextafter(boundary, math.inf), 1),
    ]:
        for sigma in (0, 1e-20):
            args = (spot, strike, days, sigma, rate_units / 1e9)
            assert funded_call_delta(*args) == expected
            assert funded_european_call(*args).delta == expected


def test_discrete_funding_is_independent_of_decimal_context():
    with localcontext() as context:
        context.prec = 3
        context.Emax = 9
        context.Emin = -9
        assert funded_call_delta(92.204489934, 101.90071, 504, 0, 0.05) == 0.5


def test_discrete_premium_cash_rounding_for_kaggle_replay():
    premium = funded_european_call(1_000_000, 1_000_000, 20, 0, 0.06).price
    assert Instrument(9, 1, 1_000_000).price_units(premium) == 4_750_020_757_668


@pytest.mark.parametrize("rate,expected", [(-0.05, 0), (0, 0.5), (0.05, 1)])
def test_maximum_uint32_horizon_for_both_funded_entry_points(rate, expected):
    args = (100, 100, 2**32 - 1, 0, rate)
    assert funded_call_delta(*args) == expected
    value = funded_european_call(*args)
    assert value.delta == expected
    assert value.price == (100 if expected == 1 else 0)


@pytest.mark.parametrize("spot", [1e-100, 1e-50, 1.0, 1e100])
@pytest.mark.parametrize("rate", [740.0, 800.0, 1500.0])
def test_discount_factor_underflow_keeps_representable_discounted_strike(spot, rate):
    from decimal import Decimal

    with localcontext() as context:
        context.prec = 100
        discounted = float(Decimal.from_float(1e308) * (-Decimal.from_float(rate)).exp())
    call = european_call(spot, 1e308, 1, 0, rate)
    assert call.price == max(spot - discounted, 0)
    assert call.delta == (1 if spot > discounted else 0 if spot < discounted else 0.5)


@pytest.mark.parametrize("years", [2.0, 10.0, 1e100])
def test_overflowed_negative_rate_horizon_has_finite_zero_metrics(years):
    call = european_call(1, 1, years, 1, -1e308)
    assert call.price == call.delta == call.gamma == call.vega == 0


@pytest.mark.parametrize(
    "args,field,expected",
    [
        ((1e308, 1e308, 1, 1, -40), "price", 3.9089708239393476e-35),
        ((1e-309, 1e-309, 1, 10, -50), "gamma", 3.989422804014317e307),
        ((1e308, 1e308, 1, 1, 40), "vega", 2.6616325248110605e-49),
        ((1e300, 1e300, 1e-323, 0), "vega", 1.2540573331991177e138),
        ((1e300, 1e300, 1e-300, 1e-200), "price", 3.989422804014327e-51),
        ((1e300, 1e300, 1e-300, 1e-200), "gamma", 3.989422804014327e49),
        ((100, math.nextafter(100, math.inf), 1, 1e-16), "price", 3.499830834789947e-16),
        ((1e8, math.nextafter(1e8, math.inf), 1, 1e-14), "price", 3.9153599047548966e-7),
    ],
)
def test_representable_prices_and_greeks_survive_intermediate_range_limits(args, field, expected):
    assert getattr(european_call(*args), field) == pytest.approx(expected, rel=2e-13, abs=0)


def test_near_atm_premium_preserves_booking_units():
    call = european_call(1e8, math.nextafter(1e8, math.inf), 1, 1e-14)
    assert Instrument(9, 1, 1).price_units(call.price) == 392


@pytest.mark.parametrize("exponent", [100, 200, 300, 400, 500, 512])
def test_exact_drift_cancellation_survives_overflowed_total_variance(exponent):
    sigma = 2.0**exponent
    rate = -(2.0 ** (2 * exponent - 1))
    value = european_call(1, 1, 1e308, sigma, rate)
    assert value.price == value.delta == 0.5
    assert value.vega == pytest.approx(math.sqrt(1e308) / math.sqrt(2 * math.pi))
    assert value.gamma == pytest.approx(
        (1 / math.sqrt(2 * math.pi) / sigma) / math.sqrt(1e308), rel=2e-13, abs=0
    )


@pytest.mark.parametrize("rate", [-1e308, 1e308])
@pytest.mark.parametrize("sigma", [1.0, 1e308])
def test_finite_endpoint_products_saturate_without_unbounded_exponentiation(rate, sigma):
    value = european_call(1, 1, 1e308, sigma, rate)
    expected = 0 if rate < 0 and sigma == 1 else 1
    assert value.price == value.delta == expected
    assert value.gamma == value.vega == 0


@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parent.parent / "fixtures/black-scholes-finite-extremes.json").read_text()
    )["cases"],
    ids=lambda case: case["name"],
)
def test_finite_extremes_against_independent_high_precision_integral(case):
    # The fixture integrates vega instead of subtracting the implementation's
    # normal-tail legs. Relative/ULP tolerances retain sensitivity below 1e-300.
    metrics = european_call(*case["args"])
    for key, expected in case["expected"].items():
        actual = getattr(metrics, key)
        if expected is None or expected == 0:
            assert actual == expected, key
        else:
            assert actual == pytest.approx(expected, rel=2e-13, abs=2 * math.ulp(expected)), key


@pytest.mark.parametrize("sigma", [1e-20, 1e-200, math.ulp(0)])
def test_extended_pricing_is_independent_of_decimal_context(sigma):
    expected = european_call(1e308, 1e308, 1, sigma)
    with localcontext() as context:
        context.prec = 3
        context.Emax = 9
        context.Emin = -9
        assert european_call(1e308, 1e308, 1, sigma) == expected


@pytest.mark.parametrize("scale", [1e-300, 1.0, 100.0, 1e300])
@pytest.mark.parametrize("years", [math.ulp(0), 1e-300, 1.0, 1e300])
def test_zero_volatility_right_vega_scales_before_rounding(scale, years):
    from decimal import Decimal

    with localcontext() as context:
        context.prec = 100
        expected = float(
            Decimal(scale)
            * Decimal(years).sqrt()
            / Decimal("6.28318530717958647692528676655900576839433879875021").sqrt()
        )
    if math.isinf(expected):
        with pytest.raises(ValueError, match="Greek"):
            european_call(scale, scale, years, 0)
    else:
        assert european_call(scale, scale, years, 0).vega == pytest.approx(
            expected, rel=2e-15, abs=math.ulp(expected)
        )


@pytest.mark.parametrize("spot", [1e-100, 1.0, 1e100])
@pytest.mark.parametrize("sigma", [1e-20, 1e-80, 1e-100, 1e-200])
@pytest.mark.parametrize("distance", [math.nextafter(8.0, 0), 8.0, math.nextafter(8.0, math.inf)])
def test_tiny_premiums_are_continuous_across_normal_tail_algorithm_boundary(spot, sigma, distance):
    # phi(8) - 8*Phi(-8), independently evaluated at 280 decimal digits.
    # Adjacent binary64 distances change this constant by less than 2e-14.
    expected = spot * sigma * 7.550262411946499e-17
    value = european_call(spot, spot, 1, sigma, -distance * sigma)
    assert value.price == pytest.approx(expected, rel=5e-14, abs=2 * math.ulp(expected))
