"""Time-of-day schedules: clock changes, weekends, direction and fill times."""

import numpy as np
import pytest
import torch

from backtester.engine import CostModel, Market, run_backtest
from backtester.strategies.sessions import RULES, Sessions, usd_exposure

H = np.timedelta64(1, "h")
FREE = CostModel(slippage_bps=0.0, use_spread=False)


def wanted(rule, pair, when, shift=0):
    return usd_exposure(np.array([when], dtype="datetime64[us]"), RULES[rule][pair], shift)[0]


def check(rule, pair, expected):
    got = {t: wanted(rule, pair, t) for t in expected}
    assert got == expected


def market(instrument="EURUSD", start="2024-01-08T00:00", n=96, price=1.1):
    ts = np.datetime64(start, "us") + np.arange(n) * H
    p = torch.full((n,), price, dtype=torch.float64)
    return Market(instrument, "1h", ts, p, p, p, p, torch.zeros_like(p))


@pytest.mark.parametrize("pair", ["EURUSD", "GBPUSD", "USDCHF"])
def test_home_hours_europe(pair):
    check("home_hours", pair, {
        "2024-01-10T06:00": 0, "2024-01-10T07:00": 1, "2024-01-10T12:00": 1,
        "2024-01-10T13:00": -1, "2024-01-10T20:00": -1, "2024-01-10T21:00": 0,
        "2024-07-10T05:00": 0, "2024-07-10T06:00": 1, "2024-07-10T12:00": -1,
        "2024-07-10T20:00": 0})


def test_clocks_four_hours_apart():
    check("home_hours", "EURUSD", {
        "2024-03-20T06:00": 0, "2024-03-20T07:00": 1, "2024-03-20T11:00": 1,
        "2024-03-20T12:00": -1})
    check("europe_fix", "EURUSD", {
        "2024-03-20T05:00": 0, "2024-03-20T06:00": 1, "2024-03-20T12:00": 0,
        "2024-03-20T15:00": 0, "2024-03-20T16:00": -1, "2024-03-20T20:00": 0})


def test_tokyo_and_sydney():
    check("home_hours", "USDJPY", {
        "2024-01-09T22:00": 0, "2024-01-09T23:00": 1, "2024-01-10T05:00": 1,
        "2024-01-10T06:00": 0, "2024-01-10T13:00": -1})
    check("home_hours", "AUDUSD", {
        "2024-01-09T22:00": 0, "2024-01-09T23:00": 1, "2024-01-10T04:00": 1,
        "2024-01-10T05:00": 0, "2024-07-09T23:00": 0, "2024-07-10T00:00": 1,
        "2024-07-10T06:00": 0})


def test_tokyo_fix():
    check("tokyo_fix", "EURUSD", {
        "2024-01-09T22:00": 0, "2024-01-09T23:00": 1, "2024-01-10T00:00": 1,
        "2024-01-10T01:00": -1, "2024-01-10T06:00": -1, "2024-01-10T07:00": 0,
        "2024-07-09T21:00": 0, "2024-07-09T22:00": 1, "2024-07-10T01:00": -1,
        "2024-07-10T06:00": 0})


def test_spring_clock_change():
    # New York skips 02:00 on Sunday 10 March 2024, the hour that ends the Tokyo window.
    check("tokyo_fix", "EURUSD", {"2024-03-10T21:00": 0, "2024-03-10T22:00": 1})


def test_weekend_flat():
    closed = np.arange(np.datetime64("2024-01-12T22:00", "us"),
                       np.datetime64("2024-01-14T22:00", "us"), H)
    for pairs in RULES.values():
        for windows in pairs.values():
            for shift in range(24):
                assert not usd_exposure(closed, windows, shift).any()


def test_shift():
    t = np.arange(np.datetime64("2024-01-09T06:00", "us"),
                  np.datetime64("2024-01-12T00:00", "us"), H)
    for pairs in RULES.values():
        for w in pairs.values():
            np.testing.assert_array_equal(usd_exposure(t, w, 3), usd_exposure(t - 3 * H, w))


def test_direction():
    for pair, sign in (("EURUSD", -1), ("USDJPY", 1)):
        m = market(pair)
        p = Sessions("europe_fix", pair).positions(m)
        i = int(np.flatnonzero(m.timestamps == np.datetime64("2024-01-10T06:00"))[0])
        assert p[i - 1] == 0 and p[i] == sign  # decided at 06:00's close, held from 07:00


def test_fills_at_the_window_open():
    m = market()
    r = run_backtest(m, Sessions("europe_fix", "EURUSD").positions(m), FREE)
    day = r.entry_times.astype("datetime64[D]") == np.datetime64("2024-01-10")
    held = r.positions.numpy()[day]
    hours = (r.entry_times[day] - np.datetime64("2024-01-10")) // H
    assert hours[held < 0].tolist() == [7, 8, 9, 10, 11, 12]  # long USD, 02:00-08:00 NY
    assert hours[held > 0].tolist() == [16, 17, 18, 19, 20]   # 16:00 London to 16:00 NY


def test_uses_no_prices():
    s = Sessions("home_hours", "EURUSD")
    assert torch.equal(s.positions(market()), s.positions(market(price=7.0)))


def test_unknown_pair():
    with pytest.raises(ValueError, match="home_hours.*USDCAD"):
        Sessions("home_hours", "USDCAD")
