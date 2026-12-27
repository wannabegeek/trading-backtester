"""Zone entries: labels, volume, and what is measured afterwards."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backtester import zone_volume as zv
from backtester.patterns.zones import Zone

N, T = 700, 650        # bars, and the usual entry bar
A = 0.01               # the ATR every hand-made bar gives
SUP = Zone(0.990, 0.9875, 0.9925, 2, None)
RES = Zone(1.010, 1.0075, 1.0125, 2, None)


def make(changes=None, volume=None, spread=0.0, n=N, start=datetime(2016, 1, 4, tzinfo=UTC)):
    """Bars at 1.0 with a range of 0.01; ``changes`` maps bar -> dict of o/h/l/c."""
    t, times = start, []
    while len(times) < n:   # trading hours only: closed Friday 22:00 to Sunday 22:00 UTC
        wd = t.weekday()
        if not (wd == 5 or (wd == 4 and t.hour >= 22) or (wd == 6 and t.hour < 22)):
            times.append(t)
        t += timedelta(hours=1)
    p = {"o": np.full(n, 1.0), "h": np.full(n, 1.005), "l": np.full(n, 0.995), "c": np.full(n, 1.0)}
    for bar, ch in (changes or {}).items():
        for k, v in ch.items():
            p[k][bar] = v
    vol = np.full(n, 100.0)
    for bar, v in (volume or {}).items():
        vol[bar] = v
    return frame(times, p["o"], p["h"], p["l"], p["c"], vol, spread)


def frame(times, o, h, lo, c, vol, spread):
    s = np.broadcast_to(spread, len(o))
    return pl.DataFrame({
        "instrument": "EURUSD", "timeframe": "1h",
        "timestamp": pl.Series(times).dt.cast_time_unit("us"),
        "open": o, "high": h, "low": lo, "close": c, "ask_open": o + s / 2, "bid_open": o - s / 2,
        "volume": vol})


@pytest.fixture
def zones(monkeypatch):
    """Use exactly these zones at every bar, and a flat ATR and chosen EMA."""
    def use(*zs, ema=None):
        class Fake:
            def __init__(self, *a, **k):
                pass

            def zones_near(self, t, near):
                return sorted(zs, key=lambda z: z.level)

        monkeypatch.setattr(zv, "ZoneFinder", Fake)
        monkeypatch.setattr(zv, "_atr", lambda h, lo, c: np.full(len(c), A))
        if ema is not None:
            monkeypatch.setattr(zv, "_ema", lambda c: np.full(len(c), ema))
    return use


def one(df):
    assert df.height == 1, df
    return df.row(0, named=True)


# ---- labels -----------------------------------------------------------------

@pytest.mark.parametrize("close, label", [
    (0.9930, "reject"), (0.9925, "inside"), (0.9900, "inside"), (0.9875, "inside"),
    (0.9870, "break")])
def test_labels(zones, close, label):
    zones(SUP)
    e = one(zv.find_entries(make({T: {"l": 0.986, "c": close}})))
    assert (e["bar"], e["side"], e["close_at"], e["pair"]) == (T, 1, label, "EURUSD")
    assert e["size"] == pytest.approx((1.005 - 0.986) / A)
    assert e["heavy"] is False


def test_touching_the_edge_counts(zones):
    zones(SUP)
    assert zv.find_entries(make({T: {"l": 0.9925}})).height == 1
    assert zv.find_entries(make({T: {"l": 0.9926}})).height == 0


@pytest.mark.parametrize("before", [0.9925, 0.9900, 0.9800])
def test_needs_close_outside_first(zones, before):
    zones(SUP)
    assert zv.find_entries(make({T - 1: {"c": before}, T: {"l": 0.979, "h": 0.985}})).height == 0


def test_first_zone_reached(zones):
    lower = Zone(0.980, 0.9775, 0.9825, 2, None)
    zones(SUP, lower)
    # 0.984 is below the upper zone but above the lower one
    assert one(zv.find_entries(make({T: {"l": 0.979, "c": 0.984}})))["close_at"] == "break"
    upper = Zone(1.020, 1.0175, 1.0225, 2, None)
    zones(RES, upper)
    e = one(zv.find_entries(make({T: {"h": 1.021, "c": 1.016}})))
    assert (e["side"], e["close_at"]) == (-1, "break")


def test_both_sides_skipped(zones):
    zones(SUP, RES)
    assert zv.find_entries(make({T: {"l": 0.989, "h": 1.011}})).height == 0


def test_cooldown(zones):
    zones(SUP)
    touch = {"l": 0.992}
    assert zv.find_entries(make({600: touch, 623: touch}))["bar"].to_list() == [600]
    assert zv.find_entries(make({600: touch, 624: touch}))["bar"].to_list() == [600, 624]


def test_needs_25_later_bars(zones):
    zones(SUP)
    assert zv.find_entries(make({N - 26: {"l": 0.992}})).height == 1
    assert zv.find_entries(make({N - 25: {"l": 0.992}})).height == 0


@pytest.mark.parametrize("volume, heavy", [(150.0, True), (149.0, False)])
@pytest.mark.parametrize("day", [datetime(2016, 3, 11, 15, tzinfo=UTC),    # before the change
                                 datetime(2016, 3, 15, 14, tzinfo=UTC)])   # after: 10:00 again
def test_heavy_same_hour(zones, day, volume, heavy):
    zones(SUP)
    bars = make(n=1500)
    ny = bars["timestamp"].dt.convert_time_zone("America/New_York").dt.hour().to_numpy()
    t = bars["timestamp"].to_list().index(day)
    assert ny[t] == 10
    vol = np.where(ny == 10, 100.0, 1000.0)
    vol[t] = volume
    low = bars["low"].to_numpy().copy()
    low[t] = 0.992
    e = one(zv.find_entries(bars.with_columns(volume=pl.Series(vol), low=pl.Series(low))))
    assert e["heavy"] is heavy


def walk(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    c = 1 + np.cumsum(rng.normal(0, 1e-3, n))
    o = np.r_[1.0, c[:-1]]
    h = np.maximum(o, c) + rng.exponential(5e-4, n)
    lo = np.minimum(o, c) - rng.exponential(5e-4, n)
    times = make(n=n)["timestamp"]
    return times, o, h, lo, c, rng.lognormal(0, 0.5, n)


def test_mirror():
    times, o, h, lo, c, v = walk()
    up = zv.find_entries(frame(times, o, h, lo, c, v, 0.0))
    down = zv.find_entries(frame(times, 2 - o, 2 - lo, 2 - h, 2 - c, v, 0.0))
    assert up.height > 50 and set(up["side"]) == {1, -1}
    assert (up["side"] == -down["side"]).all()
    same = ["bar", "close_at", "heavy", "ema_exit"]
    assert up.select(same).equals(down.select(same))
    for col in ("size", "reversal_gross", "ema_gross", "breakdown_gross"):
        a, b = up[col], down[col]
        assert (a.is_null() == b.is_null()).all()
        assert a.drop_nulls().to_numpy() == pytest.approx(b.drop_nulls().to_numpy(), abs=1e-6)


def test_labels_ignore_later_bars():
    times, o, h, lo, c, v = walk()
    base = zv.find_entries(frame(times, o, h, lo, c, v, 0.0))
    t = base["bar"][base.height // 2]
    k = np.arange(len(c)) > t
    shift = np.where(k, 0.05, 0.0)
    after = zv.find_entries(frame(times, o + shift, h + shift, lo + shift, c + shift,
                                  np.where(k, 50 * v, v), 0.0))
    cols = ["bar", "side", "close_at", "heavy", "size"]
    until = pl.col("bar") <= t
    assert base.filter(until).select(cols).equals(after.filter(until).select(cols))


# ---- outcomes ---------------------------------------------------------------

def test_moves(zones):
    zones(SUP)
    # In at the open after entry, out at the open 24 bars later.
    ch = {T: {"l": 0.991, "c": 0.994}, T + 1: {"o": 0.995}, T + 24: {"o": 1.5},
          T + 25: {"o": 1.015}}
    e = one(zv.find_entries(make(ch)))
    assert e["reversal_gross"] == pytest.approx(2.0)
    assert e["breakdown_gross"] == pytest.approx(-2.0)


# Entry at the open of T+1 = 1.0. Zone low 0.9875, so the stop is 0.9825; the EMA is at 1.0150.
QUIET = {b: {"h": 1.005, "l": 0.995} for b in range(T + 1, T + 26)}
ENTRY = {T: {"l": 0.991, "c": 0.995}}


@pytest.mark.parametrize("later, exit_, gross", [
    ({T + 5: {"h": 1.0150}}, "target", 1.5),
    ({T + 5: {"l": 0.9825}}, "stop", -1.75),
    ({T + 1: {"l": 0.9820}}, "stop", -1.75),
    ({T + 24: {"h": 1.0160}}, "target", 1.5),
    ({T + 5: {"h": 1.0200, "l": 0.9800}}, "stop", -1.75),
    ({T + 25: {"o": 1.004}}, "time", 0.4),
    ({T + 25: {"o": 1.004, "l": 0.9}}, "time", 0.4),
    ({T + 5: {"o": 0.975, "l": 0.974}}, "stop", -2.5),      # gaps through the stop
    ({T + 5: {"o": 1.020, "h": 1.021}}, "target", 1.5),     # gaps through the target
    ({T + 1: {"o": 0.980, "l": 0.979}}, "stop", 0.0),       # entry open already past the stop
    ({T + 1: {"o": 1.016, "h": 1.017}}, "target", 0.0),     # entry open already past the target
])
def test_ema_trade_exits(zones, later, exit_, gross):
    zones(SUP, ema=1.0150)
    ch = {b: dict(v) for b, v in {**QUIET, **ENTRY}.items()}
    for b, v in later.items():
        ch.setdefault(b, {}).update(v)
    e = one(zv.find_entries(make(ch)))
    assert e["ema_exit"] == exit_
    assert e["ema_gross"] == pytest.approx(gross)
    assert e["ema_trade"] == pytest.approx(gross, abs=0.01)  # slippage only


def test_stop_placement(zones):
    zones(SUP, ema=1.0150)
    # The bar's low (0.984) is below the zone's far edge, so the stop is 0.979.
    ch = {T: {"l": 0.984, "c": 0.995}, T + 5: {"l": 0.9791}}
    assert one(zv.find_entries(make(ch)))["ema_exit"] == "time"
    ch[T + 5] = {"l": 0.9789}
    e = one(zv.find_entries(make(ch)))
    assert e["ema_exit"] == "stop" and e["ema_gross"] == pytest.approx(-2.1)


@pytest.mark.parametrize("ema, trade", [(1.0049, False), (1.0050, True), (0.98, False)])
def test_ema_too_close(zones, ema, trade):
    zones(SUP, ema=ema)
    e = one(zv.find_entries(make(ENTRY)))
    assert (e["ema_trade"] is not None) is trade and (e["ema_exit"] is not None) is trade


def test_only_rejections_trade_the_ema(zones):
    zones(SUP, ema=1.05)
    assert one(zv.find_entries(make({T: {"l": 0.986, "c": 0.987}})))["ema_trade"] is None
    assert one(zv.find_entries(make({T: {"l": 0.986, "c": 0.990}})))["ema_trade"] is None


def test_costs_by_hand(zones):
    zones(SUP, ema=1.0150)
    spread = np.full(N, 9.0)                      # any other bar's spread would show
    spread[T + 1], spread[T + 6], spread[T + 25] = 0.0002, 0.0004, 0.0010
    ch = {**ENTRY, T + 6: {"h": 1.0160}, T + 25: {"o": 1.002}}
    e = one(zv.find_entries(make(ch, spread=spread)))
    move = (0.0001 + 0.0005 + 0.2e-4 * (1.0 + 1.002)) / A
    ema = (0.0001 + 0.0002 + 0.2e-4 * (1.0 + 1.0150)) / A
    assert e["reversal_gross"] - e["reversal"] == pytest.approx(move, abs=1e-12)
    assert e["breakdown_gross"] - e["breakdown"] == pytest.approx(move, abs=1e-12)
    assert e["ema_gross"] - e["ema_trade"] == pytest.approx(ema, abs=1e-12)


def test_24_bars_over_weekend(zones):
    zones(SUP)
    bars = make()
    friday = next(i for i in range(500, N) if bars["timestamp"][i].weekday() == 4
                  and bars["timestamp"][i].hour == 15)
    e = one(zv.find_entries(make({friday: {"l": 0.992}, friday + 25: {"o": 1.03}})))
    assert (bars["timestamp"][friday + 25] - e["time"]) > timedelta(hours=60)
    assert e["reversal_gross"] == pytest.approx(3.0)


# ---- the no-zone comparison -------------------------------------------------

def test_offset(zones):
    zones(SUP)
    touch = make({T - 1: {"o": 0.986, "h": 0.9865, "l": 0.985, "c": 0.986},
                  T: {"o": 0.986, "h": 0.987, "l": 0.981, "c": 0.984}})
    e = one(zv.find_entries(touch, offset=-1.0))        # the zone is now 0.9775 to 0.9825
    assert e["close_at"] == "reject"
    # A real zone overlaps where it would land, though the bar doesn't reach that one.
    zones(SUP, Zone(0.9765, 0.9750, 0.9780, 2, None))
    assert zv.find_entries(touch, offset=-1.0).height == 0


def test_zone_and_atr_from_the_bar_before(monkeypatch):
    asked = []

    class Fake:
        def __init__(self, *a, **k):
            pass

        def zones_near(self, t, near):
            asked.append(t)
            return [SUP] if t == T - 1 else []

    monkeypatch.setattr(zv, "ZoneFinder", Fake)
    # An ATR that differs at every bar: 0.01 at T - 1, 0.02 at T.
    monkeypatch.setattr(zv, "_atr", lambda h, lo, c: 0.01 * 2.0 ** (np.arange(len(c)) - (T - 1)))
    e = one(zv.find_entries(make({T: {"l": 0.991, "c": 0.995}, T + 25: {"o": 1.01}})))
    assert e["bar"] == T and T - 1 in asked
    assert e["size"] == pytest.approx((1.005 - 0.991) / 0.01)
    assert e["reversal_gross"] == pytest.approx(1.0)


def test_offset_bars_stay_clear_of_real_zones(zones):
    zones(SUP)  # moved down it is 0.9775 to 0.9825; the bar's high decides whether it meets SUP
    before = {"o": 0.986, "h": 0.9865, "l": 0.985, "c": 0.986}
    clear = {T - 1: before, T: {"o": 0.986, "h": 0.987, "l": 0.981, "c": 0.984}}
    assert zv.find_entries(make(clear), offset=-1.0)["bar"].to_list() == [T]
    meets = {T - 1: before, T: {**clear[T], "h": 0.9876}, T + 1: clear[T],
             T + 2: {"o": 0.986, "h": 0.987, "l": 0.981, "c": 0.984}}
    # Skipped, and without starting the 24-bar wait.
    assert zv.find_entries(make(meets), offset=-1.0)["bar"].to_list() == [T + 1]


def test_ema_target_is_the_entry_bars(monkeypatch, zones):
    zones(SUP)
    monkeypatch.setattr(zv, "_ema", lambda c: 1.0150 + 0.001 * (np.arange(len(c)) - T))
    e = one(zv.find_entries(make({**ENTRY, T + 5: {"h": 1.05}})))
    assert e["ema_gross"] == pytest.approx(1.5)


def test_indicators_are_the_agreed_ones():
    c = np.array([1.0, 2.0, 2.0])
    assert zv._ema(c)[1] == pytest.approx(1 + 2 / 51)
    assert zv._atr(c + 0.5, c - 0.5, c)[1] == pytest.approx(1 + 0.5 / 14)
    p = zv.ZONES
    assert (p.swing, p.lookback, p.tol, p.touches, p.use_density) == (3, 100, 0.5, 2, False)
    assert (zv.HEAVY, zv.HORIZON, zv.STOP_BUFFER, zv.MIN_EMA_GAP, zv.WARMUP) == (
        1.5, 24, 0.5, 1.0, 200)


def test_stop_buffer_uses_the_atr_before(monkeypatch, zones):
    zones(SUP, ema=1.0150)
    monkeypatch.setattr(zv, "_atr", lambda h, lo, c: np.where(np.arange(len(c)) >= T, 0.02, A))
    e = one(zv.find_entries(make({**ENTRY, T + 5: {"l": 0.9}})))
    assert e["ema_gross"] == pytest.approx(-1.75)  # stop at 0.9875 - 0.005
