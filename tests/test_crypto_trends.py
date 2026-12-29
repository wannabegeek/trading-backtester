"""The published trend rule: signals, sizes, monthly choice and the portfolio."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from backtester import crypto_trends as ct
from backtester.crypto_trends import Panel, choose, make_panel, signals, simulate, sizes

DAY = timedelta(1)


def panel(close, open_=None, volume=None, start=date(2018, 1, 1), names=None):
    close = np.asarray(close, float)
    if close.ndim == 1:
        close = close[:, None]
    if open_ is None:  # each day opens at the last close
        open_ = np.vstack([close[:1], close[:-1]])
        open_ = np.where(np.isnan(open_), close, open_)
    volume = np.full(close.shape, 1e7) if volume is None else np.asarray(volume, float)
    gone = np.isnan(close)
    return Panel([start + i * DAY for i in range(len(close))],
                 names or [f"C{i}" for i in range(close.shape[1])],
                 np.where(gone, np.nan, open_), close, np.where(gone, np.nan, volume))


def walk(days, coins, seed=0, sd=0.04, drift=0.0):
    r = np.random.default_rng(seed).normal(drift, sd, (days, coins))
    return 100 * np.exp(np.cumsum(r, 0))


# --- signals ---------------------------------------------------------------

def test_breakout_by_hand():
    # Length 3. Day 2: 12 is the high of 10,11,12 -> in, stop 11.
    # Day 3: 16 -> middle of 11..16 is 13.5. Day 4: 14 > 13.5, stay; middle of 12..16 is 14.
    # Day 5: 14 is at the stop -> out. Day 6: 13 no new high. Day 7: 15 is the high -> in.
    close = np.array([10, 11, 12, 16, 14, 14, 13, 15.0])
    assert signals(close, (3,))[:, 0].tolist() == [0, 0, 1, 1, 1, 0, 0, 1]


def test_stop_never_falls():
    # Length 3. In at 20. The stop climbs 15, 21, 25, 28; on day 6 the middle of 26..29 is
    # only 27.5, so the stop stays at 28 and the last close, 28, sells.
    close = np.array([10, 12, 20, 30, 26, 28, 29, 28.0])
    assert signals(close, (3,))[:, 0].tolist() == [0, 0, 1, 1, 1, 1, 1, 0]


def test_signals_skip_days_without_trades():
    close = np.array([10, 11, 12, np.nan, 16, 14, 14, 13, 15.0])
    assert signals(close, (3,))[:, 0].tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 1]


def test_no_signal_without_history():
    close = np.arange(1.0, 21)
    s = signals(close, (5, 10))
    assert s[:, 0].tolist() == [0] * 4 + [1] * 16
    assert s[:, 1].tolist() == [0] * 9 + [1] * 11


def test_size_by_hand():
    def size(yearly):
        d = yearly / np.sqrt(365)
        r = np.tile([d, -d], 100)
        close = np.cumprod(np.r_[1, 1 + r])
        return sizes(close[:, None])[-1, 0]

    assert size(0.5) == pytest.approx(0.5, rel=0.01)
    assert size(0.1) == 1
    assert np.isnan(sizes(np.linspace(1, 2, 90)[:, None])[-1, 0])  # 89 returns only


# --- choosing --------------------------------------------------------------

def test_needs_a_year():
    # First bar 2018-01-01: 364 days old on 2018-12-31, so not chosen until January's end.
    p = panel(walk(430, 1))
    ends = [p.dates[i] for i, got in choose(p).items() if got]
    assert ends[0] == date(2019, 1, 31)
    p = panel(walk(430, 1), start=date(2017, 12, 31))  # 365 days old
    ends = [p.dates[i] for i, got in choose(p).items() if got]
    assert ends[0] == date(2018, 12, 31)


def test_most_traded_chosen():
    volume = np.tile([5e6, 4e6, 3e6, 1.9e6], (500, 1))
    volume[-31, 2] = volume[-10, 2] = 1e12  # one huge day doesn't win a place
    p = panel(walk(500, 4), volume=volume, start=date(2017, 12, 17))
    assert p.dates[-1] == date(2019, 4, 30)
    assert choose(p, 2)[499] == [0, 1]
    assert choose(p, 20)[499] == [0, 1, 2]  # the last is under $2 million
    assert choose(p, 2, without=("C0",))[499] == [1, 2]


def test_month_must_be_complete_or_last():
    p = panel(walk(500, 1), start=date(2017, 12, 1))
    assert all((p.dates[i] + DAY).day == 1 for i in choose(p))


def test_coin_that_stopped_not_chosen():
    close = walk(500, 2)
    close[-5:, 1] = np.nan
    p = panel(close, start=date(2017, 12, 17))
    assert choose(p)[499] == [0]


def test_make_panel_keeps_split_names_apart():
    df = pl.DataFrame({"coin": ["LUNA", "LUNA#2"], "date": [date(2022, 5, 1), date(2022, 5, 3)],
                       "open": [80.0, 9.0], "high": [80.0, 9.0], "low": [80.0, 9.0],
                       "close": [80.0, 9.0], "volume": [1e6, 2e6]})
    p = make_panel(df)
    assert p.coins == ["LUNA", "LUNA#2"] and len(p.dates) == 3
    assert np.array_equal(p.close, [[80, np.nan], [np.nan, np.nan], [np.nan, 9]], equal_nan=True)


def test_new_coin_after_split_waits_its_own_year():
    close = np.column_stack([walk(900, 1)[:, 0], walk(900, 1, 1)[:, 0]])
    close[450:, 0] = np.nan
    close[:470, 1] = np.nan
    p = panel(close, names=["LUNA", "LUNA#2"])
    first = next(i for i, got in choose(p).items() if 1 in got)
    assert 470 + 365 <= first < 470 + 365 + 31


# --- the portfolio ---------------------------------------------------------

@pytest.fixture
def small(monkeypatch):
    """Short lookbacks, so that worked examples fit."""
    monkeypatch.setattr(ct, "HISTORY", 5)
    monkeypatch.setattr(ct, "MEDIAN_DAYS", 3)
    monkeypatch.setattr(ct, "MIN_MOVE", 0.0)
    fixed = np.array([])

    def use(weights):
        nonlocal fixed
        fixed = np.asarray(weights, float)
        monkeypatch.setattr(ct, "sizes", lambda close: np.broadcast_to(fixed, close.shape).copy())

    use(0.5)
    return use


JAN = date(2019, 1, 22)  # ten days, then February


def test_two_coins_by_hand(small):
    a = [100] * 10 + [110, 121] + [121] * 26 + [121, 121.0]
    b = [50] * 10 + [50, 40] + [40] * 26 + [40, 40.0]
    p = panel(np.column_stack([a, b]), start=JAN)
    r = simulate(p, False, cost=0.01, count=2, start=date(2019, 2, 1))
    # Chosen on 31 January, bought at the 1 February open: half of each half.
    spent = 0.25
    day1 = 1 - 2 * spent * 0.01 + spent * 0.1
    assert r.returns[0] == pytest.approx(day1 - 1, abs=1e-12)
    # 2 February: +10% and -20%. The holdings drift less than 20% from target, so no trades.
    day2 = day1 + 0.275 * 0.1 - 0.25 * 0.2
    assert r.returns[1] == pytest.approx(day2 / day1 - 1, abs=1e-12)
    # Month end, traded on 1 March's open. Holdings 0.3025 and 0.2, target a quarter of the
    # total each; the first is 21% over and the second 19.8% under, so only one trades.
    total, target = day2, day2 / 4
    assert abs(0.3025 - target) > 0.2 * target > abs(0.2 - target)
    i = r.dates.index(date(2019, 3, 1))
    assert r.returns[i] == pytest.approx(-(0.3025 - target) * 0.01 / total, abs=1e-12)
    assert r.trades == 3
    assert np.count_nonzero(r.returns) == 3


def test_fills_at_next_open(small):
    close = np.full(20, 100.0)
    close[10:] = 200
    open_ = np.r_[100, close[:-1]]
    open_[10] = 200  # the jump comes between 31 January's close and the open
    p = panel(close, open_[:, None], start=JAN)
    r = simulate(p, False, cost=0, count=1, start=date(2019, 2, 1))
    assert np.all(r.returns == 0) and r.trades == 1


@pytest.mark.parametrize("size, trades", [(0.5 / 1.19, 1), (0.5 / 1.21, 2), (0.5 * 1.3, 2)])
def test_threshold(small, monkeypatch, size, trades):
    w = np.full((20, 1), 0.5)
    w[14:] = size
    monkeypatch.setattr(ct, "sizes", lambda close: w)
    r = simulate(panel(np.full(20, 100.0), start=JAN), False, cost=0, count=1,
                 start=date(2019, 2, 1))
    assert r.trades == trades
    assert r.invested[-1] == pytest.approx(size if trades == 2 else 0.5)


def test_signal_change_always_trades(small, monkeypatch):
    s = np.zeros((20, 9))
    s[:, :8] = 1
    s[14:, 8] = 1  # one of nine: 12.5% more, under the threshold
    monkeypatch.setattr(ct, "signals", lambda close, lengths: s)
    r = simulate(panel(np.full(20, 100.0), start=JAN), True, cost=0, count=1,
                 start=date(2019, 2, 1))
    assert r.trades == 2
    assert r.invested[[0, 4, 5]] == pytest.approx([0.5 * 8 / 9] * 1 + [0.5 * 8 / 9, 0.5])


def test_month_end_trades_difference(small):
    # Nothing moves, so a coin that stays has nothing to trade.
    r = simulate(panel(np.full(100, 100.0), start=JAN), False, cost=0.01, count=1,
                 start=date(2019, 2, 1))
    assert r.trades == 1 and r.traded == pytest.approx(0.5)


def test_never_borrows(small):
    small(1.0)
    r = simulate(panel(walk(200, 3), start=JAN), False, cost=0.02, count=3,
                 start=date(2019, 2, 1))
    assert r.invested.max() <= 1 + 1e-12
    r = simulate(panel(np.full(20, 100.0), start=JAN), False, cost=0.02, count=1,
                 start=date(2019, 2, 1))
    assert np.prod(1 + r.returns) == pytest.approx(1 / 1.02)


def test_vanishing_coin(small):
    close = np.full((40, 2), 100.0)
    close[14, 1] = 1.0   # falls 99%, then never trades again
    close[15:, 1] = np.nan
    r = simulate(panel(close, start=JAN), False, cost=0.01, count=2, start=date(2019, 2, 1))
    assert r.profit["C1"] == pytest.approx(-0.25 * 0.99 - 0.25 * 0.01 - 0.0025 * 0.01)
    assert r.invested[4] == pytest.approx(0.25 / np.prod(1 + r.returns[:5]))


def test_waits_through_days_without_trades(small, monkeypatch):
    s = np.ones((20, 9))
    s[13:] = 0  # sell decided on day 13, but days 14 and 15 have no trades
    monkeypatch.setattr(ct, "signals", lambda close, lengths: s)
    close = np.full(20, 100.0)
    close[14:16] = np.nan
    close[16:] = 80
    r = simulate(panel(close, start=JAN), True, cost=0, count=1, start=date(2019, 2, 1))
    assert r.returns[4] == r.returns[5] == 0
    assert r.returns[6] == pytest.approx(-0.1)  # half held, sold at the reopening price of 80
    assert r.trades == 2 and r.invested[6] == 0


def test_dropped_mid_month(small):
    volume = np.full((45, 1), 1e7)
    volume[13:18] = 1e5  # the 3-day median falls under $1 million on day 14
    r = simulate(panel(np.full(45, 100.0), volume=volume, start=JAN), False, cost=0, count=1,
                 start=date(2019, 2, 1))
    first = r.dates[0]
    held = {first + timedelta(int(i)) for i in np.flatnonzero(r.invested)}
    # Out from day 15 (6 February), back only from the next month's start.
    assert held == {first + timedelta(i) for i in (*range(5), *range(28, len(r.dates)))}


def test_dropped_when_price_stands_still(small, monkeypatch):
    monkeypatch.setattr(ct, "MIN_MOVE", 0.005)
    close = 100 * np.cumprod(np.r_[np.tile([1.01, 1 / 1.01], 7), np.ones(6)])
    r = simulate(panel(close, start=JAN), False, cost=0, count=1, start=date(2019, 2, 1))
    assert r.invested[0] > 0 and r.invested[-1] == 0


def test_same_when_always_up(monkeypatch):
    p = panel(walk(900, 6, drift=0.001))
    hold = simulate(p, False, count=4)
    monkeypatch.setattr(ct, "signals", lambda close, lengths: np.ones((len(close), 9)))
    rule = simulate(p, True, count=4)
    assert np.array_equal(rule.returns, hold.returns) and rule.trades == hold.trades
    assert rule.profit == hold.profit


def test_spare_shares_are_cash(monkeypatch):
    monkeypatch.setattr(ct, "MIN_MOVE", 0.0)
    r = simulate(panel(walk(900, 5, sd=0.001)), False)  # calm, so each share is fully used
    assert 0.2 < r.invested.max() <= 5 / 20 * 1.1


def test_profits_add_up():
    close = walk(900, 8, sd=0.06)
    close[800:, 3] = np.nan
    for follow in (True, False):
        r = simulate(panel(close), follow, count=5)
        assert sum(r.profit.values()) == pytest.approx(np.prod(1 + r.returns) - 1, abs=1e-10)
        assert r.trades > 10


def test_later_prices_ignored():
    close, volume = walk(1000, 6, sd=0.05), np.random.default_rng(1).uniform(1e6, 9e6, (1000, 6))
    other, other_volume = close.copy(), volume.copy()
    other[900:] *= np.random.default_rng(2).uniform(0.3, 3, (100, 6))
    other_volume[900:] = other_volume[900:, ::-1] * 3
    a, b = panel(close, volume=volume), panel(other, volume=other_volume)
    for i in range(6):
        assert np.array_equal(signals(a.close[:, i])[:900], signals(b.close[:, i])[:900])
    assert np.array_equal(sizes(a.close)[:900], sizes(b.close)[:900], equal_nan=True)
    assert ({k: v for k, v in choose(a, 3).items() if k < 900}
            == {k: v for k, v in choose(b, 3).items() if k < 900})
    ra, rb = simulate(a, True, count=3), simulate(b, True, count=3)
    n = 900 - (ra.dates[0] - a.dates[0]).days
    assert np.array_equal(ra.returns[:n], rb.returns[:n])
    assert not np.array_equal(ra.returns, rb.returns)


def test_starts_on_the_right_day():
    r = simulate(panel(walk(900, 2)), False)
    assert r.dates[0] == date(2020, 1, 1) and r.invested[0] > 0
    with pytest.raises(ValueError, match="month"):
        simulate(panel(walk(900, 2)), False, start=date(2020, 1, 2))


def test_bitcoin_alone():
    p = panel(walk(900, 3), names=["AAA", "BTC", "ZZZ"])
    only = panel(p.close[:, [1]], names=["BTC"])
    r = ct.bitcoin_alone(p)
    assert np.array_equal(r.returns, simulate(only, False, count=1).returns)
    assert r.invested.mean() > 0.2 and set(r.profit) == {"BTC"}


def test_bitcoin_alone_never_dropped():
    quiet = np.random.default_rng(0).normal(0, 0.03, 900)
    quiet[760:800] /= 10  # a still spell in early 2020 that would drop any other coin
    p = panel(100 * np.exp(np.cumsum(quiet)), names=["BTC"])
    assert simulate(p, False, count=1).invested.min() == 0
    assert ct.bitcoin_alone(p).invested.min() > 0


def test_trades_ignore_their_own_day():
    # Only the last day's close and volume change, so what was traded at its open can't.
    close, volume = walk(1000, 5, sd=0.05), np.full((1000, 5), 5e6)
    for last in range(800, 1000, 7):
        a = panel(close[:last], volume=volume[:last])
        other, other_volume = close[:last].copy(), volume[:last].copy()
        other[-1] *= [3, 0.3, 2, 0.5, 1.5]
        other_volume[-1] = 1
        b = panel(other, a.open, other_volume)
        x, y = simulate(a, True, count=5), simulate(b, True, count=5)
        assert (x.traded, x.trades) == (y.traded, y.trades)


def test_frozen_rules():
    assert ct.LENGTHS == (5, 10, 20, 30, 60, 90, 150, 250, 360)
    assert (ct.TARGET, ct.VOL_DAYS, ct.MAX_SIZE, ct.COUNT) == (0.25, 90, 1.0, 20)
    assert (ct.HISTORY, ct.MEDIAN_DAYS, ct.MIN_ENTER, ct.MIN_STAY) == (365, 30, 2e6, 1e6)
    assert (ct.MIN_MOVE, ct.THRESHOLD, ct.COST) == (0.005, 0.20, 0.0030)
    assert ct.START == date(2020, 1, 1)
