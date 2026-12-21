import time

import numpy as np

from backtester.indicators import atr
from backtester.patterns.zones import Zone, ZoneFinder, ZoneParams, swing_points
from tests.test_rules import ohlc_market, random_walk


def finder_for(m, **kw):
    h, lo, c = (x.numpy() for x in (m.high, m.low, m.close))
    a = atr(m.high, m.low, m.close).numpy()
    return ZoneFinder(h, lo, c, a, ZoneParams(**kw))


def flat_finder(high, low, close, atr_value=1.0, **kw):
    n = len(close)
    return ZoneFinder(np.asarray(high, float), np.asarray(low, float),
                      np.asarray(close, float), np.full(n, atr_value), ZoneParams(**kw))


def test_swing_points_need_k_bars_each_side():
    high = np.array([1, 2, 3, 2, 1, 2, 5, 2, 1, 1, 1], float)
    low = -high
    sh, sl = swing_points(high, low, 2)
    assert np.flatnonzero(sh).tolist() == [2, 6]
    assert np.flatnonzero(sl).tolist() == [2, 6]
    assert not sh[:2].any() and not sh[-2:].any()


def test_swing_high_needs_strict_left_and_loose_right():
    high = np.array([1, 1, 3, 3, 1, 1, 1], float)
    sh, _ = swing_points(high, np.zeros(7), 2)
    assert np.flatnonzero(sh).tolist() == [2]


def _single_low(n=120):
    close = np.full(n, 10.0)
    low = np.full(n, 9.5)
    high = np.full(n, 10.5)
    low[50] = 5.0
    return high, low, close


def test_zone_uses_swing_only_k_bars_later():
    high, low, close = _single_low()
    f = flat_finder(high, low, close, swing=3, touches=1, use_density=False)
    assert not any(abs(z.level - 5.0) < 1e-9 for z in f.at(52))
    assert any(abs(z.level - 5.0) < 1e-9 for z in f.at(53))


def test_no_look_ahead_in_zones():
    m = random_walk()
    k = 900
    other = random_walk(seed=9)
    joined = ohlc_market(np.concatenate([
        m.close.numpy()[:k + 1],
        m.close.numpy()[k] * other.close.numpy()[k + 1:] / other.close.numpy()[k]]))
    assert finder_for(m, touches=2).at(k) == finder_for(joined, touches=2).at(k)
    assert finder_for(m, touches=2).at(k)


def test_clusters_merge_within_tolerance_and_count_touches():
    n = 150
    close = np.full(n, 10.0)
    low = np.full(n, 9.0)
    high = np.full(n, 11.0)
    for i, p in [(20, 5.0), (40, 5.1), (60, 4.9), (80, 2.0)]:
        low[i] = p
    f = flat_finder(high, low, close, swing=3, tol=0.5, touches=2, use_density=False)
    zones = [z for z in f.at(100) if z.level < 6]
    assert len(zones) == 1
    assert zones[0].touches == 3
    assert abs(zones[0].level - 5.0) < 1e-9
    assert zones[0].low < 5.0 < zones[0].high


def _lingering_setup(**kw):
    n = 200
    close = np.full(n, 10.0)
    close[:30] = 20.0
    high = close + 0.2
    low = close - 0.2
    for i, p in [(80, 9.0), (110, 9.0), (5, 19.0), (20, 19.0)]:
        low[i] = p
    return flat_finder(high, low, close, lookback=190, swing=3, touches=2, tol=0.5, **kw)


def test_lingering_zone_has_higher_confidence():
    zs = {round(z.level): z for z in _lingering_setup().at(190)}
    assert zs[9].confidence > zs[19].confidence
    assert all(0.0 <= z.confidence <= 1.0 for z in zs.values())


def test_use_density_false_keeps_low_confidence_zones():
    f = _lingering_setup(use_density=False, confidence=0.99)
    assert len(f.at(190)) >= 1


def test_confidence_threshold_drops_zones():
    base = _lingering_setup(confidence=0.0).at(190)
    kept = _lingering_setup(confidence=0.5).at(190)
    assert len(kept) < len(base)
    assert all(z.confidence >= 0.5 for z in kept)


def test_next_beyond_respects_min_distance():
    f = _lingering_setup(use_density=False)
    zs = f.at(190)
    assert [round(z.level) for z in zs] == [9, 19]
    up = f.next_beyond(190, 10.0, +1, 5.0)
    assert up is not None and round(up.level) == 19
    assert f.next_beyond(190, 10.0, +1, 12.0) is None
    dn = f.next_beyond(190, 12.0, -1, 2.0)
    assert dn is not None and round(dn.level) == 9
    assert f.next_beyond(190, 12.0, -1, 4.0) is None
    z = zs[0]
    assert f.containing(190, z.level) == z
    assert f.containing(190, 14.0) is None
    assert isinstance(z, Zone)


def test_early_bar_never_raises():
    f = _lingering_setup()
    assert f.at(0) == []
    assert f.at(3) == []


def test_zone_finder_is_fast():
    m = random_walk(25_000, seed=3)
    f = finder_for(m, swing=3, lookback=150)
    ts = np.random.default_rng(1).integers(200, 25_000, 500)
    t0 = time.perf_counter()
    for t in ts:
        f.at(int(t))
    assert time.perf_counter() - t0 < 0.5
