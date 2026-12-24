from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backtester.indicators import atr
from backtester.patterns.candles import (
    Candidate,
    at_zone,
    big_belt,
    big_shadow,
    kangaroo_tail,
    last_kiss,
    wammie_moolah,
)
from backtester.patterns.zones import Zone, ZoneFinder, ZoneParams
from tests.test_rules import random_walk


def bars(rows):
    """rows of (o, h, lo, c) -> four arrays plus a constant ATR of 1."""
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], np.ones(len(a))


def mirror(o, h, lo, c, a):
    return -o, -lo, -h, -c, a


FLAT = (10.0, 10.5, 9.5, 10.0)


def stub(zone, lookback=60):
    return SimpleNamespace(
        params=ZoneParams(lookback=lookback),
        at=lambda t: [zone],
        containing=lambda t, p: zone if zone.low <= p <= zone.high else None,
        first=lambda t, accept, reverse=False, near=None: zone if accept(zone) else None,
        zones_near=lambda t, near: [zone],
        keep=lambda t, zones: zones)


# ---- Kangaroo Tail --------------------------------------------------------------

def tail_rows(tail, lead=10):
    return [FLAT] * lead + [tail]


def test_kangaroo_tail_found():
    got = kangaroo_tail(*bars(tail_rows((9.8, 10.0, 7.0, 9.9))), size_mult=1.5)
    assert got == [Candidate(10, 1, 10.0, 6.9, 7.0)]


def test_kangaroo_tail_close_in_middle_third_not_found():
    assert kangaroo_tail(*bars(tail_rows((8.5, 10.0, 7.0, 8.6))), size_mult=1.5) == []


def test_kangaroo_tail_needs_room_to_the_left():
    assert kangaroo_tail(*bars(tail_rows((9.8, 10.0, 7.0, 9.9), lead=3)), size_mult=1.5) == []


def test_kangaroo_tail_too_small_not_found():
    assert kangaroo_tail(*bars(tail_rows((9.8, 10.0, 8.9, 9.9))), size_mult=1.5) == []


def test_kangaroo_tail_bearish_mirror():
    got = kangaroo_tail(*mirror(*bars(tail_rows((9.8, 10.0, 7.0, 9.9)))), size_mult=1.5)
    assert got == [Candidate(10, -1, -10.0, -6.9, -7.0)]


# ---- Big Shadow -----------------------------------------------------------------

def test_big_shadow_found():
    got = big_shadow(*bars([FLAT] * 6 + [(9.6, 10.9, 9.0, 10.8)]), room=5)
    assert got == [Candidate(6, 1, 10.9, 8.9, 9.0)]


def test_big_shadow_not_larger_than_recent_ranges():
    rows = [FLAT, FLAT, (10.0, 11.4, 9.0, 10.0)] + [FLAT] * 3 + [(9.6, 10.9, 9.0, 10.8)]
    assert big_shadow(*bars(rows), room=5) == []


def test_big_shadow_bearish_mirror():
    got = big_shadow(*mirror(*bars([FLAT] * 6 + [(9.6, 10.9, 9.0, 10.8)])), room=5)
    assert got == [Candidate(6, -1, -10.9, -8.9, -9.0)]


# ---- Big Belt -------------------------------------------------------------------

def test_big_belt_found_after_gap_down():
    got = big_belt(*bars([FLAT, (9.5, 11.0, 9.45, 10.9)]), size_mult=1.5)
    assert len(got) == 1 and got[0].bar == 1 and got[0].direction == 1
    assert got[0].entry == 11.0 and np.isclose(got[0].stop, 9.35)


def test_big_belt_not_found_without_gap():
    assert big_belt(*bars([FLAT, (10.0, 11.5, 9.95, 11.4)]), size_mult=1.5) == []


# ---- Wammie / Moolah ------------------------------------------------------------

ZONE = Zone(10.0, 9.75, 10.25, 2, 1.0)


def wammie_rows():
    rows = [(12.0, 12.2, 11.8, 12.0)] * 10
    rows += [(11.0, 11.5, 10.0, 10.5)]                      # u = 10: first touch of the zone
    rows += [(10.5, 12.0, 10.4, 11.9)] + [(12.0, 12.2, 11.8, 12.0)] * 8   # bounce >= 1.5 ATR
    rows += [(10.1, 10.7, 10.05, 10.6)]                     # t = 20: second touch, higher low
    return rows


def test_wammie_found():
    got = wammie_moolah(*bars(wammie_rows()), stub(ZONE), gap_min=5)
    assert got == [Candidate(20, 1, 10.7, 10.05 - 0.1, 10.05)]


def test_wammie_gap_min_too_large():
    assert wammie_moolah(*bars(wammie_rows()), stub(ZONE), gap_min=12) == []


def test_wammie_needs_a_bounce():
    rows = wammie_rows()
    rows[11:20] = [(10.5, 10.6, 10.4, 10.5)] * 9
    assert wammie_moolah(*bars(rows), stub(ZONE), gap_min=5) == []


def test_moolah_bearish_mirror():
    mz = Zone(-10.0, -10.25, -9.75, 2, 1.0)
    got = wammie_moolah(*mirror(*bars(wammie_rows())), stub(mz), gap_min=5)
    assert got == [Candidate(20, -1, -10.7, -10.05 + 0.1, -10.05)]


# ---- Last Kiss ------------------------------------------------------------------

def kiss_rows():
    rows = [(9.0, 9.2, 8.8, 9.0)] * 10
    rows += [(9.0, 11.0, 9.0, 10.8)]                          # u = 10 breaks above the zone
    rows += [(10.8, 11.2, 10.8, 11.0)] * 3                    # stays above
    rows += [(10.3, 11.1, 10.2, 10.9)]                        # t = 14 kisses the zone, bounces
    return rows


def test_last_kiss_found():
    got = last_kiss(*bars(kiss_rows()), stub(ZONE), kiss_bars=5)
    assert got == [Candidate(14, 1, 11.1, 9.75 - 0.1, 10.2)]


def test_last_kiss_return_takes_too_long():
    assert last_kiss(*bars(kiss_rows()), stub(ZONE), kiss_bars=3) == []


def test_last_kiss_bearish_mirror():
    mz = Zone(-10.0, -10.25, -9.75, 2, 1.0)
    got = last_kiss(*mirror(*bars(kiss_rows())), stub(mz), kiss_bars=5)
    assert got == [Candidate(14, -1, -11.1, -9.65, -10.2)]


# ---- at_zone --------------------------------------------------------------------

def test_at_zone_requires_zone_below_close_for_longs_above_for_shorts():
    f = stub(ZONE)  # level 10.0
    assert at_zone(f, Candidate(5, 1, 11.0, 9.0, 10.0), 10.5)
    assert not at_zone(f, Candidate(5, 1, 11.0, 9.0, 12.0), 10.5)
    assert not at_zone(f, Candidate(5, 1, 9.0, 11.0, 10.0), 9.5)
    assert at_zone(f, Candidate(5, -1, 9.0, 11.0, 10.0), 9.5)


def test_at_zone_level_between_close_and_entry_is_not_support():
    f = stub(ZONE)  # level 10.0: below the long's entry (high) 11.0 but above its close
    assert not at_zone(f, Candidate(5, 1, 11.0, 9.0, 10.0), 9.9)
    assert not at_zone(f, Candidate(5, -1, 9.0, 11.0, 10.0), 10.1)  # mirrored


# ---- no look-ahead --------------------------------------------------------------

def test_detectors_only_use_bars_up_to_t():
    k = 900
    m, other = random_walk(1500), random_walk(1500, seed=9)

    def series(mk, seed):
        # random_walk closes with random wicks (its own bars have none long enough for tails)
        o, c = mk.open.numpy(), mk.close.numpy()
        w = np.random.default_rng(seed).exponential(0.002, (2, len(c))) * c
        return [o, np.maximum(o, c) + w[0], np.minimum(o, c) - w[1], c]

    base, oth = series(m, 1), series(other, 2)
    joined = [np.concatenate([b[:k + 1], b[k] * x[k + 1:] / x[k]])
              for b, x in zip(base, oth, strict=True)]

    def run(arrs):
        o, h, lo, c = arrs
        a = atr(*(torch.tensor(x) for x in (h, lo, c))).numpy()
        f = ZoneFinder(h, lo, c, a, ZoneParams(swing=2, lookback=60, tol=1.0))
        return {
            "tail": kangaroo_tail(o, h, lo, c, a, size_mult=1.0),
            "shadow": big_shadow(o, h, lo, c, a, room=5),
            "belt": big_belt(o, h, lo, c, a, size_mult=0.5, gap=0.0),
            "wammie": wammie_moolah(o, h, lo, c, a, f, gap_min=3, bounce=0.5),
            "kiss": last_kiss(o, h, lo, c, a, f, kiss_bars=8),
        }

    a, b = run(base), run(joined)
    for name in a:
        early = [cd for cd in a[name] if cd.bar <= k]
        assert early, name
        assert early == [cd for cd in b[name] if cd.bar <= k], name


# ---- prefilters: the vectorised bar filters never drop a pattern ---------------------

def _walk_arrays(seed):
    from tests.test_pattern_strategies import pattern_walk
    m = pattern_walk(3000, seed=seed)
    o, h, lo, c = (x.numpy() for x in (m.open, m.high, m.low, m.close))
    return o, h, lo, c, atr(m.high, m.low, m.close).numpy()


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("zp", [dict(swing=3, lookback=60), dict(swing=2, lookback=200, tol=1.2),
                                dict(swing=5, lookback=120, tol=0.1, touches=3),
                                dict(swing=3, lookback=150, confidence=0.4)])
def test_prefiltered_wammie_and_kiss_match_full_scan(seed, zp):
    from backtester.patterns.candles import _kiss, _run, _wammie
    o, h, lo, c, a = _walk_arrays(seed)
    def fresh():  # an uncached finder, so the fast paths never reuse the scans' at(t)
        return ZoneFinder(h, lo, c, a, ZoneParams(**zp))

    for gap_min in (3, 10):
        got = wammie_moolah(o, h, lo, c, a, fresh(), gap_min=gap_min)
        want = _run(_wammie, o, h, lo, c, a, fresh(), gap_min=gap_min, bounce=1.0,
                    buffer=0.1, prefilter=False)
        assert got == want and want
    for kiss_bars in (2, 12):
        got = last_kiss(o, h, lo, c, a, fresh(), kiss_bars=kiss_bars)
        want = _run(_kiss, o, h, lo, c, a, fresh(), kiss_bars=kiss_bars, buffer=0.1,
                    prefilter=False)
        assert got == want and want
