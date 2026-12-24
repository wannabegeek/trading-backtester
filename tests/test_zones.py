import time

import numpy as np
import pytest

from backtester.indicators import atr
from backtester.patterns.zones import Zone, ZoneFinder, ZoneParams, swing_points
from tests.test_rules import ohlc_market, random_walk


def finder_for(m, **kw):
    h, lo, c = (x.numpy() for x in (m.high, m.low, m.close))
    a = atr(m.high, m.low, m.close).numpy()
    return ZoneFinder(h, lo, c, a, ZoneParams(**kw))


def flat_finder(high, low, close, atr_value=1.0, with_confidence=False, **kw):
    n = len(close)
    return ZoneFinder(np.asarray(high, float), np.asarray(low, float),
                      np.asarray(close, float), np.full(n, atr_value), ZoneParams(**kw),
                      with_confidence=with_confidence)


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
    zs = {round(z.level): z for z in _lingering_setup(with_confidence=True).at(190)}
    assert zs[9].confidence > zs[19].confidence
    assert all(0.0 <= z.confidence <= 1.0 for z in zs.values())


def test_use_density_false_keeps_low_confidence_zones():
    f = _lingering_setup(use_density=False, confidence=0.99)
    assert len(f.at(190)) >= 1


def test_confidence_threshold_drops_zones():
    base = _lingering_setup(confidence=0.0).at(190)
    kept = _lingering_setup(confidence=0.5, with_confidence=True).at(190)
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


@pytest.mark.timing
def test_zone_finder_is_fast():
    m = random_walk(25_000, seed=3)
    f = finder_for(m, swing=3, lookback=150)
    ts = np.random.default_rng(1).integers(200, 25_000, 500)
    t0 = time.perf_counter()
    for t in ts:
        f.at(int(t))
    assert time.perf_counter() - t0 < 0.5


# ---- lazy, truncated density vs the straightforward one ----------------------------

def reference_zones(f: ZoneFinder, t: int) -> list[Zone]:
    """The zones at t with the full (untruncated) density, always computed."""
    p, a = f.params, f.atr[t]
    if not np.isfinite(a) or a <= 0:
        return []
    keep = (f._idx > t - p.lookback) & (f._idx <= t - p.swing)
    prices = np.sort(f._price[keep])
    if len(prices) == 0:
        return []
    tol = p.tol * a
    clusters = [c for c in np.split(prices, np.flatnonzero(np.diff(prices) >= tol) + 1)
                if len(c) >= p.touches]
    if not clusters:
        return []
    levels = np.array([c.mean() for c in clusters])
    window = f.close[max(0, t - p.lookback + 1):t + 1]
    h = p.bandwidth * a

    def density(x):
        z = (window[None, :] - x[:, None]) / h
        return np.exp(-0.5 * z * z).mean(axis=1)

    peak = density(np.linspace(window.min(), window.max(), ZoneFinder.GRID)).max()
    conf = np.clip(density(levels) / peak, 0.0, 1.0)
    return [Zone(float(lv), float(lv - tol / 2), float(lv + tol / 2), len(c), float(cf))
            for c, lv, cf in zip(clusters, levels, conf, strict=True)
            if not (p.use_density and cf < p.confidence)]


def _same(got, want, confidence):
    assert [(z.level, z.low, z.high, z.touches) for z in got] == \
        [(z.level, z.low, z.high, z.touches) for z in want]
    for g, w in zip(got, want, strict=True):
        if confidence:
            assert abs(g.confidence - w.confidence) <= 1e-12
        else:
            assert g.confidence is None


def test_lazy_truncated_density_matches_reference():
    m = random_walk(3000, seed=5)
    h, lo, c = (x.numpy() for x in (m.high, m.low, m.close))
    a = atr(m.high, m.low, m.close).numpy()
    ts = range(0, 3000, 5)
    for kw in ({"confidence": 0.0}, {"confidence": 0.3}, {"confidence": 0.6, "bandwidth": 0.1},
               {"confidence": 0.5, "use_density": False}, {"lookback": 600, "confidence": 0.4},
               {"confidence": 0.8, "bandwidth": 1.0}, {"confidence": 0.1, "tol": 1.5}):
        params = ZoneParams(swing=3, **{"lookback": 150, **kw})
        lazy = ZoneFinder(h, lo, c, a, params)
        full = ZoneFinder(h, lo, c, a, params, with_confidence=True)
        for t in ts:
            want = reference_zones(full, t)
            _same(full.at(t), want, True)
            _same(lazy.at(t), want, False)


def test_confidence_filter_drops_some_zones_on_random_data():
    m = random_walk(3000, seed=5)
    f = finder_for(m, swing=3, lookback=150, confidence=0.5)
    g = finder_for(m, swing=3, lookback=150)
    assert sum(len(f.at(t)) for t in range(200, 3000, 7)) < \
        sum(len(g.at(t)) for t in range(200, 3000, 7))


def test_peak_search_equals_full_grid():
    from backtester.patterns.zones import _density, _peak
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 3000))
        window = np.sort(np.cumsum(rng.normal(0, 1, n)) + rng.normal(0, 0.1, n))
        h = float(rng.uniform(0.05, 3.0))
        grid = np.linspace(window[0], window[-1], ZoneFinder.GRID)
        assert _peak(window, h, ZoneFinder.GRID) == _density(window, grid, h).max()


def test_density_of_one_point_equals_batch():
    from backtester.patterns.zones import _density
    rng = np.random.default_rng(4)
    for _ in range(200):
        window = np.sort(rng.normal(0, 1, int(rng.integers(1, 2000))))
        x = rng.normal(0, 2, 5)
        h = float(rng.uniform(0.01, 2.0))
        batch = _density(window, x, h)
        assert [_density(window, x[i:i + 1], h)[0] for i in range(5)] == batch.tolist()


def test_uncached_first_and_containing_equal_scan_over_at():
    m = random_walk(2000, seed=6)
    h, lo, c = (x.numpy() for x in (m.high, m.low, m.close))
    a = atr(m.high, m.low, m.close).numpy()
    rng = np.random.default_rng(2)
    for kw in ({"confidence": 0.0}, {"confidence": 0.4}, {"confidence": 0.7, "tol": 1.2}):
        params = ZoneParams(swing=3, lookback=150, **kw)
        scan = ZoneFinder(h, lo, c, a, params)
        hits = 0
        for t in range(160, 2000, 3):
            fast = ZoneFinder(h, lo, c, a, params)  # nothing cached at t
            zones = scan.at(t)
            p = lo[t] + rng.normal(0, 0.5) * a[t]
            want = next((z for z in zones if z.low <= p <= z.high), None)
            assert fast.containing(t, p) == want
            hits += want is not None
            p0, p1 = sorted(c[t] + rng.normal(0, 2, 2) * a[t])
            meets = lambda z, p0=p0, p1=p1: z.high >= p0 and z.low <= p1  # noqa: E731
            for reverse in (False, True):
                order = zones[::-1] if reverse else zones
                want = next((z for z in order if meets(z)), None)
                got = ZoneFinder(h, lo, c, a, params).first(t, meets, reverse=reverse,
                                                            near=(p0, p1))
                assert got == want
        assert hits > 20
