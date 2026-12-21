"""Naked Forex candle and zone patterns. Each detector looks at bars <= t only.

Detectors are written for the bullish case. The bearish case runs the same code on mirrored
prices (o, h, lo, c -> -o, -lo, -h, -c) and maps the result back, so the two cannot drift apart.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from backtester.patterns.zones import Zone, ZoneFinder


@dataclass(frozen=True)
class Candidate:
    bar: int
    direction: int
    entry: float
    stop: float
    extreme: float  # the price that must sit in a zone, e.g. the tail's tip


class _Mirror:
    """A ZoneFinder seen through a sign flip (s=-1 mirrors prices)."""

    def __init__(self, finder: ZoneFinder, s: int):
        self.finder, self.s, self.params = finder, s, finder.params

    def _flip(self, z: Zone) -> Zone:
        if self.s > 0:
            return z
        return Zone(-z.level, -z.high, -z.low, z.touches, z.confidence)

    def at(self, t):
        return [self._flip(z) for z in self.finder.at(t)][::self.s]

    def containing(self, t, price):
        z = self.finder.containing(t, self.s * price)
        return None if z is None else self._flip(z)

    def zones_near(self, t, near):
        near = near if self.s > 0 else (-near[1], -near[0])
        return [self._flip(z) for z in self.finder.zones_near(t, near)][::self.s]

    def keep(self, t, zones):
        return [self._flip(z) for z in self.finder.keep(t, [self._flip(z) for z in zones])]

    def first(self, t, accept, near):
        """The first zone in ``at(t)`` order that ``accept``s (see ZoneFinder.first)."""
        near = near if self.s > 0 else (-near[1], -near[0])
        z = self.finder.first(t, lambda z: accept(self._flip(z)), reverse=self.s < 0,
                              near=near)
        return None if z is None else self._flip(z)


def _prev(x: np.ndarray, n: int, fn) -> np.ndarray:
    """out[t] = fn(x[t-n:t]) for t >= n, NaN before (so comparisons are False)."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        out[n:] = fn(sliding_window_view(x, n)[:len(x) - n], axis=1)
    return out


def _run(core, o, h, lo, c, atr, *args, **kw) -> list[Candidate]:
    arrs = [np.asarray(a, float) for a in (o, h, lo, c, atr)]
    out = []
    for s in (1, -1):
        so, sh, sl, sc = (arrs[0] * s, (arrs[1] if s > 0 else -arrs[2]),
                          (arrs[2] if s > 0 else -arrs[1]), arrs[3] * s)
        a = [so, sh, sl, sc, arrs[4]]
        extra = [_Mirror(x, s) if hasattr(x, "containing") else x for x in args]
        for t, entry, stop, extreme in core(*a, *extra, **kw):
            out.append(Candidate(int(t), s, s * entry, s * stop, s * extreme))
    out.sort(key=lambda cd: (cd.bar, -cd.direction))
    return out


def _bull(o, h, lo, c, atr, mask, start, buffer):
    mask = mask.copy()
    mask[:start] = False
    return [(t, h[t], lo[t] - buffer * atr[t], lo[t]) for t in np.flatnonzero(mask)]


def _kangaroo(o, h, lo, c, atr, *, size_mult, room, buffer):
    rng = h - lo
    m = (rng >= size_mult * atr) & (np.minimum(o, c) >= lo + rng * 2 / 3)
    m &= lo < _prev(lo, room, np.min)
    return _bull(o, h, lo, c, atr, m, room, buffer)


def kangaroo_tail(o, h, lo, c, atr, *, size_mult, room=7, buffer=0.1):
    return _run(_kangaroo, o, h, lo, c, atr, size_mult=size_mult, room=room, buffer=buffer)


def _shadow(o, h, lo, c, atr, *, room, buffer):
    rng = h - lo
    m = np.zeros(len(h), bool)
    m[1:] = (h[1:] > h[:-1]) & (lo[1:] < lo[:-1])
    m &= (rng > _prev(rng, room, np.max)) & (c >= lo + 0.75 * rng)
    return _bull(o, h, lo, c, atr, m, max(room, 1), buffer)


def big_shadow(o, h, lo, c, atr, *, room, buffer=0.1):
    return _run(_shadow, o, h, lo, c, atr, room=room, buffer=buffer)


def _belt(o, h, lo, c, atr, *, size_mult, gap, buffer):
    rng = h - lo
    m = np.zeros(len(h), bool)
    m[1:] = o[1:] <= c[:-1] - gap * atr[1:]
    m &= (o - lo <= 0.1 * rng) & (rng >= size_mult * atr) & (c > o)
    return _bull(o, h, lo, c, atr, m, 1, buffer)


def big_belt(o, h, lo, c, atr, *, size_mult, gap=0.05, buffer=0.1):
    return _run(_belt, o, h, lo, c, atr, size_mult=size_mult, gap=gap, buffer=buffer)


def _slack(x: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Allowance for rounding when a zone band's width is compared with tol * ATR."""
    return 1e-9 * (np.abs(x) + np.abs(width))


def _wammie_bars(o, h, lo, c, atr, *, lookback, gap_min, bounce) -> np.ndarray:
    """Bars that can be a Wammie, from conditions any zone would imply (a superset).

    The band's top is at least lo[t], so some bar after the first touch, which is at
    least t - lookback + 1, must reach lo[t] + bounce * ATR.
    """
    n = lookback - 2  # the bounce lies in h[t-n:t]
    if n < 1:
        return np.flatnonzero(np.zeros(len(c), bool))
    reach = sliding_window_view(np.concatenate([np.full(n, -np.inf), h]), n)[:len(h)].max(axis=1)
    ok = (c > o) & (np.arange(len(c)) >= max(gap_min, 2)) & (reach >= lo + bounce * atr)
    return np.flatnonzero(ok)


def _wammie(o, h, lo, c, atr, finder, *, gap_min, bounce, buffer, prefilter=True):
    """``prefilter=False`` is the plain scan, kept as the reference for tests."""
    lookback = finder.params.lookback
    out = []
    if not prefilter:
        for t in np.flatnonzero(c > o):
            z = next((z for z in finder.at(t) if z.low <= lo[t] <= z.high), None)
            if z is None or not c[t] > z.high:
                continue
            for u in range(t - gap_min, max(t - lookback, -1), -1):
                if (z.low <= lo[u] <= z.high and lo[t] >= lo[u] and u + 1 < t
                        and h[u + 1:t].max() >= z.high + bounce * atr[t]):
                    out.append((t, h[t], lo[t] - buffer * atr[t], lo[t]))
                    break
        return out
    for t in _wammie_bars(o, h, lo, c, atr, lookback=lookback, gap_min=gap_min,
                          bounce=bounce):
        first, last = max(t - lookback + 1, 0), min(t - gap_min, t - 2)  # u range
        if last < first:
            continue

        def wammie(z, t=t, first=first, last=last):
            if not c[t] > z.high:
                return False
            lu = lo[first:last + 1]
            touch = np.flatnonzero((z.low <= lu) & (lu <= z.high) & (lo[t] >= lu))
            # max h[u+1:t] only shrinks as u grows, so the earliest touch decides
            return bool(len(touch)) and h[first + touch[0] + 1:t].max() >= (
                z.high + bounce * atr[t])

        # The zone is the first one containing lo[t] that passes the confidence filter.
        # With a single candidate, test the (cheaper) pattern before the confidence.
        zs = [z for z in finder.zones_near(t, (lo[t], lo[t])) if z.low <= lo[t] <= z.high]
        if len(zs) == 1:
            ok = wammie(zs[0]) and bool(finder.keep(t, zs))
        else:
            kept = finder.keep(t, zs)
            ok = bool(kept) and wammie(kept[0])
        if ok:
            out.append((t, h[t], lo[t] - buffer * atr[t], lo[t]))
    return out


def wammie_moolah(o, h, lo, c, atr, finder, *, gap_min, bounce=1.0, buffer=0.1):
    return _run(_wammie, o, h, lo, c, atr, finder, gap_min=gap_min, bounce=bounce,
                buffer=buffer)


def _kiss_bars(o, h, lo, c, atr, *, kiss_bars, tol) -> np.ndarray:
    """Bars that can be a Last Kiss, from conditions any zone would imply (a superset).

    The zone top z lies in [max(c[u-1], lo[t]), min(c[u], c[t])) for the breakout bar u,
    and the closes since u stay above the zone bottom, z - tol * ATR.
    """
    n = len(c)
    ok = np.zeros(n, bool)
    since = np.full(n, np.inf)  # min(c[u:t])
    width = tol * atr
    for k in range(1, kiss_bars + 1):
        if k + 1 >= n:
            break
        cu, cprev = np.full(n, np.nan), np.full(n, np.nan)
        cu[k:], cprev[k + 1:] = c[:-k], c[:-k - 1]  # c[t-k], c[t-k-1] (u = t-k >= 1)
        since = np.fmin(since, cu)
        lower, upper = np.maximum(cprev, lo), np.minimum(cu, c)
        ok |= (lower < upper) & (since >= lower - width - _slack(lower, width))
    return np.flatnonzero(ok & (c > o) & (np.arange(n) >= 2))


def _kiss(o, h, lo, c, atr, finder, *, kiss_bars, buffer, prefilter=True):
    """``prefilter=False`` is the plain scan, kept as the reference for tests."""
    out = []
    if not prefilter:
        for t in np.flatnonzero((c > o) & (np.arange(len(c)) >= 2)):
            for z in finder.at(t):
                if not (lo[t] <= z.high < c[t]):
                    continue
                if any(c[u - 1] <= z.high < c[u] and c[u:t].min() >= z.low
                       for u in range(max(t - kiss_bars, 1), t)):
                    out.append((t, h[t], z.low - buffer * atr[t], lo[t]))
                    break
        return out
    for t in _kiss_bars(o, h, lo, c, atr, kiss_bars=kiss_bars, tol=finder.params.tol):
        us = range(max(t - kiss_bars, 1), t)
        z = finder.first(t, lambda z, t=t, us=us: (
            lo[t] <= z.high < c[t]
            and any(c[u - 1] <= z.high < c[u] and c[u:t].min() >= z.low for u in us)),
            near=(lo[t], c[t]))
        if z is not None:
            out.append((t, h[t], z.low - buffer * atr[t], lo[t]))
    return out


def last_kiss(o, h, lo, c, atr, finder, *, kiss_bars, buffer=0.1):
    return _run(_kiss, o, h, lo, c, atr, finder, kiss_bars=kiss_bars, buffer=buffer)


def at_zone(finder: ZoneFinder, cand: Candidate, close: float) -> bool:
    """The pattern's extreme sits in a zone that is support below the pattern bar's
    ``close`` (longs) or resistance above it (shorts)."""
    z = finder.containing(cand.bar, cand.extreme)
    if z is None:
        return False
    return z.level < close if cand.direction > 0 else z.level > close
