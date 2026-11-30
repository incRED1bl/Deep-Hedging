"""Analytic limits and numerical derivatives, independent of simulator code.

AI assistance: ChatGPT; inputs and tolerances are explicit below.
"""

import json
import math
from pathlib import Path

import pytest

from finmath.finance import Instrument, european_call, funding_to_continuous_rate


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
    rate = funding_to_continuous_rate(0.06)
    at_boundary = spot == 42.0
    call = european_call(spot, 42.01, years, 0, rate)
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
    rate = funding_to_continuous_rate(0.25, 1)
    call = european_call(80, 100, 1, sigma, rate)
    assert call.delta == pytest.approx(0.5, abs=1e-12)
    assert call.price == pytest.approx(80 * sigma / math.sqrt(2 * math.pi), rel=1e-12, abs=0)

    daily_rate = funding_to_continuous_rate(0.06, 252)
    daily_call = european_call(42.0, 42.01, 1 / 252, sigma, daily_rate)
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
        rate = funding_to_continuous_rate(case["annual_simple_rate"], days_per_year)
        metrics = european_call(
            case["spot"],
            case["strike"],
            case["remaining_days"] / days_per_year,
            case["volatility"],
            rate,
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
    rate = funding_to_continuous_rate(-0.5, 1)
    call = european_call(64, 1, 6, sigma, rate)
    assert call.delta == pytest.approx(0.5, abs=1e-12)
    assert call.vega == pytest.approx(64 * math.sqrt(6 / (2 * math.pi)))
    assert call.gamma is None if sigma == 0 else call.gamma > 0
    assert call.price == pytest.approx(
        64 * math.erf(sigma * math.sqrt(6) / (2 * math.sqrt(2))), rel=1e-12, abs=0
    )
    for spot, delta in [(63.99, 0), (64.01, 1)]:
        assert european_call(spot, 1, 6, sigma, rate).delta == delta


def test_extreme_discount_retains_nonzero_tail_term() -> None:
    rate = funding_to_continuous_rate(-0.5, 1)
    call = european_call(1, 1, 1100, math.sqrt(2 * math.log(2)), rate)
    assert call.price == pytest.approx(0.4897905660739707, abs=2e-13)
    assert call.delta == pytest.approx(0.5, abs=1e-13)
    assert math.isfinite(call.gamma) and math.isfinite(call.vega)
    deterministic = european_call(1, 1, 1100, 0, rate)
    assert deterministic.price == deterministic.delta == deterministic.vega == 0


def test_funding_near_minus_one_uses_exact_integer_factor() -> None:
    # _rate_units matches the ledger's binary64 multiplication and half-away rounding.
    rate = funding_to_continuous_rate(-251.999999999, 252)
    expected = 252 * math.log(1 / 252_000_000_000)
    assert rate == expected
    call = european_call(252_000_000_000, 1, 1 / 252, 1e-4, rate)
    assert call.price == pytest.approx(633301.24, abs=0.02)
    assert call.delta == pytest.approx(0.50000125655, abs=1e-10)
    # A float rate which quantizes to funded=16, although daily_rate rounds to -1.
    annual_rate = math.nextafter(-100_000_000.0, 0)
    assert funding_to_continuous_rate(annual_rate, 100_000_000) == 100_000_000 * math.log(
        16 / 100_000_000_000_000_000
    )


@pytest.mark.parametrize("value", [-10.001, -12, -20, -30, -37])
def test_log_normal_tail_matches_independent_erfc(value: float) -> None:
    from finmath.finance.black_scholes import _log_cdf

    expected = math.log(0.5 * math.erfc(-value / math.sqrt(2)))
    assert _log_cdf(value) == pytest.approx(expected, abs=2e-13, rel=0)
