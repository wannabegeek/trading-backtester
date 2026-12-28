"""The 200-day rule: what it may see, when it trades and what that costs."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backtester.bitcoin_trend import COST, DAYS, run_trend

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def hourly(closes, opens=None, volume=None):
    """Hourly bars where every price in day i is closes[i], bar any changes."""
    n = len(closes) * 24
    c = np.repeat(np.asarray(closes, float), 24)
    o, v = c.copy(), np.ones(n)
    for i, x in (opens or {}).items():
        o[i] = x
    for i, x in (volume or {}).items():
        v[i] = x
    return pl.DataFrame({"timestamp": [T0 + timedelta(hours=i) for i in range(n)],
                         "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "close": c, "volume": v})


def day(i):
    return (T0 + timedelta(i)).date()


def test_constants():
    assert (DAYS, COST) == (200, 0.003)


def test_by_hand():
    # Day 3 sees closes 10, 11, 12: above their average, so buys at 01:00 for 13.
    # Day 4 sees 11, 12, 14: holds. Day 5 sees 12, 14, 9: below, so sells at 8.
    bars = hourly([10, 11, 12, 14, 9, 7, 7], opens={3 * 24 + 1: 13.0, 5 * 24 + 1: 8.0})
    run = run_trend(bars, days=3, cost=0.01)
    assert run.dates == [day(i) for i in (3, 4, 5, 6)]
    assert run.rule == pytest.approx([0.99 * 14 / 13 - 1, 9 / 14 - 1, 0.99 * 8 / 9 - 1, 0],
                                     abs=1e-12)
    assert run.hold == pytest.approx([0.99 * 14 / 13 - 1, 9 / 14 - 1, 7 / 9 - 1, 0], abs=1e-12)
    assert run.held == pytest.approx([23 / 24, 1, 1 / 24, 0])
    assert run.trades == 2


def test_ignores_later_prices():
    closes = 100 + np.cumsum(np.random.default_rng(1).normal(size=60))
    a = run_trend(hourly(closes), days=10)
    for d in (15, 30, 45):
        later = closes.copy()
        later[d:] = closes[d:][::-1] * 3
        b = run_trend(hourly(later), days=10)
        k = d - 10
        assert (a.held[:k + 1] == b.held[:k + 1]).all()   # day d is decided before any change
        assert a.rule[:k] == pytest.approx(b.rule[:k], abs=1e-12)


def test_trades_at_one():
    bars = hourly([10, 11, 12, 20], opens={3 * 24: 5.0, 3 * 24 + 1: 16.0, 3 * 24 + 2: 6.0})
    assert run_trend(bars, days=3, cost=0).rule == pytest.approx([20 / 16 - 1])


def test_empty_hours():
    opens = {3 * 24 + 1: 5.0, 3 * 24 + 2: 16.0}
    run = run_trend(hourly([10, 11, 12, 20], opens, {3 * 24 + 1: 0.0}), days=3, cost=0)
    assert run.rule == pytest.approx([20 / 16 - 1])
    assert run.held == pytest.approx([22 / 24])

    dead = {3 * 24 + h: 0.0 for h in range(24)}          # a whole day without trades
    run = run_trend(hourly([10, 11, 12, 20, 20], volume=dead), days=3, cost=0)
    assert run.held == pytest.approx([0, 23 / 24])
    only_midnight = {3 * 24 + h: 0.0 for h in range(1, 24)}
    run = run_trend(hourly([10, 11, 12, 20, 20], volume=only_midnight), days=3, cost=0)
    assert run.held[0] == 0


def test_sale_waits_for_a_trade():
    dead = {4 * 24 + h: 0.0 for h in range(24)}
    run = run_trend(hourly([10, 11, 12, 5, 5, 5], volume=dead), days=3, cost=0)
    assert run.held == pytest.approx([23 / 24, 1, 1 / 24])


def test_equal_is_cash():
    run = run_trend(hourly([10.0] * 8), days=3)
    assert run.trades == 0 and not run.held.any() and not run.rule.any()


def test_equal_is_cash_despite_rounding():
    run = run_trend(hourly([0.1] * 300))
    assert run.trades == 0


def test_costs_only_on_change():
    closes = 100 + np.cumsum(np.random.default_rng(2).normal(size=200))
    free, one, two = (run_trend(hourly(closes), days=10, cost=c) for c in (0, .003, .006))
    traded = np.diff(np.concatenate([[0], free.held == 1])) != 0
    traded |= (free.held > 0) & (free.held < 1)
    assert free.trades == one.trades == two.trades > 4
    assert one.rule[~traded] == pytest.approx(free.rule[~traded], abs=1e-12)
    changed = np.abs(one.rule - free.rule) > 1e-9
    assert changed.sum() == one.trades
    assert ((1 + two.rule[changed]) / (1 + free.rule[changed])) == pytest.approx(0.994)
    assert ((1 + one.rule[changed]) / (1 + free.rule[changed])) == pytest.approx(0.997)


def test_hold_pays_once():
    closes = 100 + np.cumsum(np.random.default_rng(3).normal(size=80))
    run = run_trend(hourly(closes), days=10)
    assert np.prod(1 + run.hold) == pytest.approx(closes[-1] / closes[10] * 0.997, abs=1e-12)


def test_always_above_equals_hold():
    run = run_trend(hourly(np.linspace(10, 50, 100)), days=20)
    assert run.trades == 1
    assert run.rule == pytest.approx(run.hold, abs=1e-15)


def test_start():
    bars = hourly(np.linspace(10, 50, 30))
    assert run_trend(bars, days=20).dates[0] == day(20)
    assert run_trend(bars, start=day(25), days=20).dates == [day(i) for i in range(25, 30)]
    with pytest.raises(ValueError, match="history"):
        run_trend(bars, start=day(19), days=20)


def test_missing_day_refused():
    bars = hourly(np.linspace(10, 50, 30)).filter(pl.col("timestamp").dt.date() != date(2024, 1, 9))
    with pytest.raises(ValueError, match="missing"):
        run_trend(bars, days=20)
