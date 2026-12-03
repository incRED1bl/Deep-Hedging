"""Regenerate the finite-extreme Black–Scholes fixture with mpmath 1.3.0.

AI assistance: OpenAI ChatGPT. The price oracle integrates total-volatility vega.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mpmath
from mpmath import mp, mpf

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/black-scholes-finite-extremes.json"
PRECISIONS = (80, 130)
MPMATH_VERSION = "1.3.0"


def _exact(value: float) -> mpf:
    numerator, denominator = value.as_integer_ratio()
    return mp.mpf(numerator) / denominator


def _time_value(spot: mpf, total_volatility: mpf, moneyness: mpf) -> mpf:
    # Substitute u = total_volatility * x and normalize the integrand at its
    # peak so absolute quadrature error does not obscure a tiny tail premium.
    scaled_moneyness = moneyness / total_volatility
    half_volatility = total_volatility / 2
    # The closest d1 gets to zero is at its root, its stationary point,
    # or the upper endpoint when that root or stationary point is outside.
    peak = min(mp.one, mp.sqrt(abs(scaled_moneyness) / half_volatility))
    peak_d1 = scaled_moneyness / peak + half_volatility * peak if peak else mp.zero
    peak_exponent = -(peak_d1**2) / 2

    def scaled_vega(x: mpf) -> mpf:
        if not x:
            return mp.zero if scaled_moneyness else mp.one
        d1 = scaled_moneyness / x + half_volatility * x
        return mp.exp(-(d1**2) / 2 - peak_exponent)

    intervals = [0, peak, 1] if 0 < peak < 1 else [0, 1]
    peak_density = mp.npdf(0) * mp.exp(peak_exponent)
    return spot * total_volatility * peak_density * mp.quad(scaled_vega, intervals)


def _call_metrics(args: list[float]) -> dict[str, mpf | None]:
    spot, strike, years, sigma, rate = map(_exact, args)
    moneyness = mp.log(spot / strike) + rate * years
    intrinsic = -spot * mp.expm1(-moneyness) if moneyness > 0 else mp.zero
    sqrt_years = mp.sqrt(years)
    total_volatility = sigma * sqrt_years
    if not total_volatility:
        return {
            "price": intrinsic,
            "delta": (mp.sign(moneyness) + 1) / 2,
            "gamma": mp.zero if moneyness else None,
            "vega": spot * sqrt_years * mp.npdf(0) if not moneyness else mp.zero,
        }

    d1 = moneyness / total_volatility + total_volatility / 2
    density = mp.npdf(d1)
    # Beyond 40 standard deviations the omitted CDF tail is less than
    # half the smallest subnormal. This also keeps extreme arguments out of erfc.
    delta = (mp.sign(d1) + 1) / 2 if abs(d1) >= 40 else mp.erfc(-d1 / mp.sqrt(2)) / 2
    return {
        "price": intrinsic + _time_value(spot, total_volatility, moneyness),
        "delta": delta,
        "gamma": density / (spot * total_volatility),
        "vega": spot * sqrt_years * density,
    }


def _binary64(value: mpf | None) -> float | None:
    if value is None:
        return None
    if value <= mp.mpf(2) ** -1075:
        return 0.0
    # Parse the full-precision decimal so subnormals round in a single step.
    return float(mp.nstr(value, mp.dps))


def _rounded_metrics(args: list[float], digits: int) -> dict[str, float | None]:
    with mp.workdps(digits):
        return {key: _binary64(value) for key, value in _call_metrics(args).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, nargs="?", default=FIXTURE)
    parser.add_argument("--write", action="store_true", help="Replace the fixture if it differs.")
    args = parser.parse_args()
    if mpmath.__version__ != MPMATH_VERSION:
        parser.exit(1, f"Install mpmath=={MPMATH_VERSION} to match fixture provenance.\n")

    original = args.fixture.read_text(encoding="utf-8")
    fixture = json.loads(original)
    low_digits, high_digits = PRECISIONS
    for case in fixture["cases"]:
        low = _rounded_metrics(case["args"], low_digits)
        high = _rounded_metrics(case["args"], high_digits)
        for key in high:
            if low[key] != high[key]:
                parser.exit(
                    1,
                    f"{case['name']}.{key} rounds differently at {low_digits} and "
                    f"{high_digits} digits ({low[key]!r} and {high[key]!r}).\n",
                )
        case["expected"] = high

    regenerated = json.dumps(fixture, indent=2, allow_nan=False) + "\n"
    if original != regenerated:
        if not args.write:
            parser.exit(
                1, "The fixture differs from the reference. Rerun with --write to update.\n"
            )
        with TemporaryDirectory(dir=args.fixture.parent) as directory:
            replacement = Path(directory) / args.fixture.name
            replacement.write_text(regenerated, encoding="utf-8")
            replacement.replace(args.fixture)
    print(f"Verified {len(fixture['cases'])} cases at {low_digits} and {high_digits} digits.")


if __name__ == "__main__":
    main()
