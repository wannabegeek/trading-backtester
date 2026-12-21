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


def _wammie(o, h, lo, c, atr, finder, *, gap_min, bounce, buffer):
    lookback = finder.params.lookback
    out = []
    for t in np.flatnonzero(c > o):
        z = finder.containing(t, lo[t])
        if z is None or not c[t] > z.high:
            continue
        for u in range(t - gap_min, max(t - lookback, -1), -1):
            if (z.low <= lo[u] <= z.high and lo[t] >= lo[u] and u + 1 < t
                    and h[u + 1:t].max() >= z.high + bounce * atr[t]):
                out.append((t, h[t], lo[t] - buffer * atr[t], lo[t]))
                break
    return out


def wammie_moolah(o, h, lo, c, atr, finder, *, gap_min, bounce=1.0, buffer=0.1):
    return _run(_wammie, o, h, lo, c, atr, finder, gap_min=gap_min, bounce=bounce,
                buffer=buffer)


def _kiss(o, h, lo, c, atr, finder, *, kiss_bars, buffer):
    out = []
    for t in np.flatnonzero((c > o) & (np.arange(len(c)) >= 2)):
        for z in finder.at(t):
            if not (lo[t] <= z.high < c[t]):
                continue
            if any(c[u - 1] <= z.high < c[u] and c[u:t].min() >= z.low
                   for u in range(max(t - kiss_bars, 1), t)):
                out.append((t, h[t], z.low - buffer * atr[t], lo[t]))
                break
    return out


def last_kiss(o, h, lo, c, atr, finder, *, kiss_bars, buffer=0.1):
    return _run(_kiss, o, h, lo, c, atr, finder, kiss_bars=kiss_bars, buffer=buffer)


def at_zone(finder: ZoneFinder, cand: Candidate) -> bool:
    z = finder.containing(cand.bar, cand.extreme)
    if z is None:
        return False
    return z.level < cand.entry if cand.direction > 0 else z.level > cand.entry
