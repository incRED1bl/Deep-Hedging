"""Check causal replay, financial reconciliation and grouped-risk arithmetic.

AI assistance: ChatGPT. Expected amounts come from hand calculation and #5.
"""

import json
from math import cosh, inf, log, nextafter
from pathlib import Path
from sys import float_info

import pytest

from finmath.finance import Fill, HedgeAccount, Instrument, ShortCall
from finmath.training.replay import (
    COMMISSION_GRID,
    FEATURE_NAMES,
    RISK_AVERSION,
    ReplayConfig,
    ReplayEpisode,
    _directional_target_lots,
    entropic_risk,
    replay_booked_episode,
    replay_episode,
)


def test_observation_uses_previous_close_and_actual_position_after_partial_fill():
    rows = []

    def policy(row):
        rows.append(row)
        return 2.0 if len(rows) == 1 else -1.0

    episode = ReplayEpisode((100.0, 110.0, 90.0), (0.19, 0.21, 9.0), 100.0, 3.0)
    config = ReplayConfig(commission=0.001, size_shares=2, max_position_shares=1.25)
    result = replay_episode(episode, config, policy, fill_fractions=(0.5, 0.0))

    assert len(FEATURE_NAMES) == 6
    assert rows[0] == pytest.approx((0.0, 2 / 252, 0.19, 0.0, 1.0, 0.001))
    assert rows[1] == pytest.approx((log(1.1), 1 / 252, 0.21, 0.25, 1.0, 0.001))
    assert result.steps[0].target_shares == 1.25
    assert result.steps[0].filled_shares == 0.5
    assert result.steps[0].fee == pytest.approx(0.055)
    assert result.steps[1].filled_shares == 0
    assert result.steps[1].fee == 0
    assert result.payoff == 0
    assert result.terminal_stock_value == 45.0
    assert result.pnl == pytest.approx(-4.055)
    assert result.normalized_pnl == pytest.approx(-4.055 / 200)


@pytest.mark.parametrize("commission", COMMISSION_GRID)
@pytest.mark.parametrize("terminal_ticks", [9000, 10000, 11000])
def test_replay_matches_financial_oracle_for_partial_buy_sell_funding_and_payoff(
    commission, terminal_ticks
):
    instrument = Instrument(8, 1_000_000, 10_000)
    cash_scale = 10**instrument.cash_decimal_places
    rate = 0.252
    config = ReplayConfig(
        commission=commission, size_shares=2, annual_funding_rate=rate, max_order_shares=2.0
    )
    episode = ReplayEpisode((100.0, 100.0, terminal_ticks / 100), (0.2, 0.2, 0.2), 100.0, 2.50)

    def policy(row):
        return 1.0 if row[1] > 1 / 252 else 0.25

    # Prescribe independent actual fills: buy one share out of a two-share
    # order, then sell half a share. Count one commission per actual fill.
    oracle = HedgeAccount(instrument, 0).issue(ShortCall(2, 10_000, 250_000_000, 0, 2))
    options = {"commission": commission, "annual_funding_rate": rate}
    oracle = oracle.advance_day(10_000, (Fill(100, 10_000),), **options)
    first_day_cash = oracle.cash_units
    oracle = oracle.advance_day(terminal_ticks, (Fill(-50, terminal_ticks),), **options)
    oracle_pnl = oracle.pnl(0, terminal_ticks)

    book, book_pnl = replay_booked_episode(
        episode, config, policy, instrument, fill_fractions=(0.5, 1.0)
    )
    result = replay_episode(episode, config, policy, fill_fractions=(0.5, 1.0))

    assert book == oracle
    assert book_pnl == oracle_pnl
    assert result.steps[0].cash * cash_scale == pytest.approx(first_day_cash)
    assert result.steps[0].funding == pytest.approx(0.005)
    assert result.steps[1].funding < 0  # Negative cash remains outstanding.
    assert result.steps[1].cash * cash_scale == pytest.approx(oracle.cash_units)
    assert result.payoff == max(0, terminal_ticks - 10_000) * 2 / 100
    assert result.pnl * cash_scale == pytest.approx(oracle_pnl)
    assert result.normalized_pnl == pytest.approx(oracle_pnl / (200 * cash_scale))


def test_booked_replay_keeps_small_fees_and_does_not_cross_sub_lot_target():
    instrument = Instrument(8, 1_000_000, 10_000)
    episode = ReplayEpisode((100.0, 100.0, 100.0), (0.2,) * 3, 100.0, 0.0)
    config = ReplayConfig(commission=0.0005)
    account, pnl = replay_booked_episode(episode, config, lambda _: 0.019, instrument)

    # 0.019 share target permits a single 0.01-share buy. No further trades.
    # One-way 5 bps on the $1.00 fill = $0.0005 = 50_000 cash units.
    assert account.net_lots == 1
    assert pnl == -50_000


@pytest.mark.parametrize("fraction, filled_lots", [(0.3, 3), (nextafter(0.3, -inf), 2)])
@pytest.mark.parametrize("opening_lots, target", [(0, 0.1), (10, 0.0)])
def test_booked_partial_fills_truncate_decimal_fraction(
    fraction, filled_lots, opening_lots, target
):
    instrument = Instrument(8, 1_000_000, 10_000)
    episode = ReplayEpisode((100.0, 100.0), (0.2, 0.2), 100.0, 0.0)
    account, pnl = replay_booked_episode(
        episode,
        ReplayConfig(commission=0.001),
        lambda _: target,
        instrument,
        opening_lots=opening_lots,
        fill_fractions=(fraction,),
    )
    expected_lots = filled_lots if opening_lots == 0 else opening_lots - filled_lots
    assert account.net_lots == expected_lots
    assert pnl == -100_000 * filled_lots


@pytest.mark.parametrize("sign", [1, -1])
def test_requested_lots_match_market_on_either_side_of_position_limit(sign):
    orders = Path(__file__).resolve().parents[1] / "fixtures/position-limited-orders.json"
    for order in json.loads(orders.read_text()):
        target = sign * order["target_shares"]
        requested = sign * order["requested_lots"]
        assert _directional_target_lots(target, 0, 10_000) == requested
        assert _directional_target_lots(nextafter(target, 0.0), 0, 10_000) == requested - sign


@pytest.mark.parametrize("sign", [1, -1])
def test_directional_target_matches_market_fractional_and_alias_boundaries(sign):
    # The binary64 image of the 0.3-share boundary lies inside the exact third lot.
    assert _directional_target_lots(sign * 0.3, 0, 100_000) == sign * 3

    # These neighboring micro-lots share a binary64 image. Use the exact boundary.
    opening = (1 << 43) * 1_000_000
    aliased = nextafter(float(1 << 43), inf)
    assert _directional_target_lots(sign * aliased, sign * opening, 1) == sign * (opening + 1953)


def test_booked_partial_fill_preserves_integer_lots_beyond_float_precision():
    opening_lots = 10_000_000_000_000_009
    max_lots = 20_000_000_000_000_000
    account, _ = replay_booked_episode(
        ReplayEpisode((1.0, 1.0), (0.2, 0.2), 1.0, 0.0),
        ReplayConfig(commission=0, max_order_shares=max_lots, max_position_shares=max_lots),
        lambda _: 0.0,
        Instrument(0, 1, 1_000_000),
        opening_lots=opening_lots,
        fill_fractions=(0.3,),
    )
    assert account.net_lots == 7_000_000_000_000_007


@pytest.mark.parametrize(
    "terminal_ticks",
    [1_000_000_001, 1_000_000_002, 1_000_000_003],
)
def test_booked_replay_accepts_fine_tick_grid_with_float_division_rounding(terminal_ticks):
    instrument = Instrument(7, 1, 1_000_000)
    tick_size = 1e-7
    strike_ticks = 1_000_000_000
    terminal_price = terminal_ticks * tick_size
    if terminal_ticks == 1_000_000_002:
        assert terminal_price == 100.0000002

    episode = ReplayEpisode((100.0, terminal_price), (0.2, 0.2), 100.0, 0.0)
    config = ReplayConfig(commission=0.0)
    oracle = (
        HedgeAccount(instrument, 0)
        .issue(ShortCall(1, strike_ticks, 0, 0, 1))
        .advance_day(terminal_ticks, (Fill(1, terminal_ticks),), commission=0.0)
    )

    account, pnl = replay_booked_episode(episode, config, lambda _: 1.0, instrument)

    assert account == oracle
    assert account.cash_units == -terminal_ticks - (terminal_ticks - strike_ticks)
    assert pnl == oracle.pnl(0, terminal_ticks) == -(terminal_ticks - strike_ticks)


@pytest.mark.parametrize(
    "off_grid_price",
    [(1_000_000_002 + 0.5) * 1e-7, 100.00000025, 100.00000021],
)
def test_booked_replay_rejects_off_grid_price_between_fine_ticks(off_grid_price):
    instrument = Instrument(7, 1, 1_000_000)
    episode = ReplayEpisode((100.0, off_grid_price), (0.2, 0.2), 100.0, 0.0)
    config = ReplayConfig(commission=0.0)

    with pytest.raises(ValueError, match="grid-aligned"):
        replay_booked_episode(episode, config, lambda _: 1.0, instrument)


@pytest.mark.parametrize(
    "terminal_ticks",
    [4_200_000_000_000_000, 4_200_000_000_000_001, 4_200_000_000_000_002],
)
def test_booked_replay_checks_neighboring_ticks_when_division_rounds_to_half(terminal_ticks):
    instrument = Instrument(9, 1, 1_000_000)
    tick_size = 1e-9
    strike_ticks = 4_200_000_000_000_000
    strike_price = strike_ticks * tick_size
    terminal_price = terminal_ticks * tick_size
    if terminal_ticks == 4_200_000_000_000_001:
        assert terminal_price == 4200000.000000001
        assert terminal_price / tick_size == 4200000000000000.5
        assert round(terminal_price / tick_size) == terminal_ticks - 1
        assert (terminal_ticks - 1) * tick_size < terminal_price < (terminal_ticks + 1) * tick_size

    episode = ReplayEpisode((strike_price, terminal_price), (0.2, 0.2), strike_price, 0.0)
    config = ReplayConfig(commission=0.0)
    oracle = (
        HedgeAccount(instrument, 0)
        .issue(ShortCall(1, strike_ticks, 0, 0, 1))
        .advance_day(terminal_ticks, (Fill(1, terminal_ticks),), commission=0.0)
    )

    account, pnl = replay_booked_episode(episode, config, lambda _: 1.0, instrument)

    assert account == oracle
    assert account.cash_units == -terminal_ticks - (terminal_ticks - strike_ticks)
    assert pnl == oracle.pnl(0, terminal_ticks) == -(terminal_ticks - strike_ticks)


def test_booked_replay_rejects_half_tick_on_nanotick_grid():
    instrument = Instrument(9, 1, 1_000_000)
    off_grid_price = (1_000_000_000_000 + 0.5) * 1e-9
    episode = ReplayEpisode((1_000.0, off_grid_price), (0.2, 0.2), 1_000.0, 0.0)
    config = ReplayConfig(commission=0.0)

    with pytest.raises(ValueError, match="grid-aligned"):
        replay_booked_episode(episode, config, lambda _: 1.0, instrument)


def test_replay_validates_paths_controls_and_target_values():
    with pytest.raises(ValueError, match="volatility per close"):
        ReplayEpisode((100.0, 110.0), (0.2,), 100.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        ReplayEpisode((100.0, 0.0), (0.2, 0.2), 100.0, 0.0)
    with pytest.raises(ValueError, match="multiplier"):
        ReplayConfig(commission=0, annual_funding_rate=-252)
    valid = ReplayEpisode((100.0, 110.0), (0.2, 0.2), 100.0, 0.0)
    config = ReplayConfig(commission=0)
    with pytest.raises(ValueError, match="fill fraction"):
        replay_episode(valid, config, lambda _: 0.5, fill_fractions=(1.1,))
    with pytest.raises(ValueError, match="finite"):
        replay_episode(valid, config, lambda _: float("nan"))


@pytest.mark.parametrize(
    "days_per_year, annual_funding_rate",
    [(1, -0.9999999999), (1, -0.9999999996), (252, -251.9999999996)],
)
def test_replay_rejects_nonpositive_quantized_daily_funding_multiplier(
    days_per_year, annual_funding_rate
):
    with pytest.raises(ValueError, match="multiplier"):
        ReplayConfig(
            commission=0,
            days_per_year=days_per_year,
            annual_funding_rate=annual_funding_rate,
        )


@pytest.mark.parametrize(
    "days_per_year, annual_funding_rate",
    [
        (1, -0.9999999994),
        (252, -251.999999999),
        (100_000_000, nextafter(-100_000_000.0, 0)),
        (252, 0.252),
        (252, 0.0),
    ],
)
def test_replay_accepts_positive_quantized_daily_funding_multiplier(
    days_per_year, annual_funding_rate
):
    config = ReplayConfig(
        commission=0,
        days_per_year=days_per_year,
        annual_funding_rate=annual_funding_rate,
    )
    assert config.daily_funding_rate == annual_funding_rate / days_per_year


def test_entropic_risk_weights_groups_equally_and_uses_all_episodes():
    pnl = dict.fromkeys(COMMISSION_GRID, [0.0])
    pnl[0.0] = [-0.1, 0.1]
    pnl[0.004] = [-0.2] * 100
    expected = (log(cosh(0.1 * RISK_AVERSION)) / RISK_AVERSION + 0.2) / 5
    assert entropic_risk(pnl) == pytest.approx(expected)
    assert entropic_risk(dict.fromkeys(COMMISSION_GRID, [-1000.0, 1000.0])) == pytest.approx(
        1000.0 - log(2) / RISK_AVERSION
    )
    with pytest.raises(ValueError, match="five commission groups"):
        entropic_risk({0.0: [0.0]})
    for invalid in ([], [float("inf")], [float("-inf")], [float("nan")]):
        with pytest.raises(ValueError, match="finite normalized P&L"):
            entropic_risk(dict.fromkeys(COMMISSION_GRID, invalid))


@pytest.mark.parametrize(
    "pnl, expected",
    [
        ([1e307], -1e307),
        ([-1e307], 1e307),
        ([1e308, 1e308], -1e308),
        ([-1e308, -1e308], 1e308),
        ([float_info.max, float_info.max], -float_info.max),
        ([-float_info.max, -float_info.max], float_info.max),
        ([-float_info.max, float_info.max], float_info.max),
        ([float_info.max, 0.0], -log(2) / RISK_AVERSION),
    ],
)
def test_entropic_risk_preserves_finite_extreme_pnl(pnl, expected):
    assert entropic_risk(dict.fromkeys(COMMISSION_GRID, pnl)) == pytest.approx(expected)
