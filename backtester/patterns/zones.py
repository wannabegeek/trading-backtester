"""Support/resistance zones from clustered swing points, with a density-based confidence.

A swing point at bar i needs `swing` bars after it to be confirmed, so it is only used from bar
i + swing on. Everything in `ZoneFinder.at(t)` depends on bars <= t only.

Confidence is lazy. `Zone.confidence` is only computed when the finder is built with
`with_confidence=True` (e.g. for display); otherwise it is None, meaning "not computed".
The `use_density` filter (with `confidence > 0`) still drops exactly the zones whose
confidence is below the threshold, computing the density only for the zones a caller
looks at. A threshold of 0 keeps every zone, so then no density is computed at all.
The density peak is found by branch and bound over the grid (see `_peak`).

The density sums a Gaussian kernel only over closes within CUTOFF bandwidths of each point;
the terms left out are below exp(-CUTOFF**2 / 2) ~ 5e-32 each, so the result matches the full
sum to well within 1e-12.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class ZoneParams:
    swing: int = 3
    lookback: int = 100
    tol: float = 0.5
    touches: int = 2
    bandwidth: float = 0.3
    confidence: float = 0.0
    use_density: bool = True


@dataclass(frozen=True)
class Zone:
    level: float
    low: float
    high: float
    touches: int
    confidence: float | None  # None: not computed (see module docstring)


def swing_points(high: np.ndarray, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean arrays marking swing highs and swing lows (k bars on each side required)."""
    n = len(high)
    sh = np.zeros(n, bool)
    sl = np.zeros(n, bool)
    if n < 2 * k + 1:
        return sh, sl
    hw = sliding_window_view(high, k)  # hw[j] = high[j:j+k]
    lw = sliding_window_view(low, k)
    centre = slice(k, n - k)
    before_h = hw[:n - 2 * k].max(axis=1)  # high[i-k:i] for i in k..n-k-1
    after_h = hw[k + 1:n - k + 1].max(axis=1)  # high[i+1:i+k+1]
    before_l = lw[:n - 2 * k].min(axis=1)
    after_l = lw[k + 1:n - k + 1].min(axis=1)
    sh[centre] = (high[centre] > before_h) & (high[centre] >= after_h)
    sl[centre] = (low[centre] < before_l) & (low[centre] <= after_l)
    return sh, sl


CUTOFF = 12.0
SUB = 4  # histogram bins per bandwidth, for the bounds on the density peak


def _density(window: np.ndarray, x: np.ndarray, h: float) -> np.ndarray:
    """Mean Gaussian kernel of the sorted ``window`` at each point of ``x`` (bandwidth h).

    Each point's terms are summed in window order (bincount, or cumsum for a single
    point: the same additions), so a point's value never depends on the others in ``x``.
    """
    if len(x) == 1:
        x0 = float(x[0])
        lo = window.searchsorted(x0 - CUTOFF * h, side="left")
        hi = window.searchsorted(x0 + CUTOFF * h, side="right")
        if hi <= lo:
            return np.zeros(1)
        z = (window[lo:hi] - x0) / h
        return np.exp(-0.5 * z * z).cumsum()[-1:] / len(window)
    lo = np.searchsorted(window, x - CUTOFF * h, side="left")
    hi = np.searchsorted(window, x + CUTOFF * h, side="right")
    counts = hi - lo
    owner = np.repeat(np.arange(len(x)), counts)
    idx = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts - lo, counts)
    z = (window[idx] - x[owner]) / h
    return np.bincount(owner, weights=np.exp(-0.5 * z * z), minlength=len(x)) / len(window)


_REACH = SUB * (int(CUTOFF) + 2)  # bins
_KMAX = np.exp(-0.5 * (np.maximum(np.abs(np.arange(-_REACH, _REACH + 1)) - 1, 0) / SUB) ** 2)
_TAIL = float(np.exp(-0.5 * ((_REACH - 1) / SUB) ** 2))  # bound for each close beyond reach


class _Peak:
    """The density peak (max over the grid of ``_density(window, grid, h)``), lazily.

    Closes are binned SUB per bandwidth. A grid point and a close whose bins are d apart
    are at least (d - 1) bin widths apart, which bounds the density in each bin from above
    (``upper``); grid points in the best bin give ``lower``, a value the peak reaches.
    Often these bounds settle a confidence test. ``exact`` evaluates only grid points in
    bins whose bound reaches ``lower``, and equals the full evaluation.
    """

    def __init__(self, window: np.ndarray, h: float, n_grid: int):
        self.window, self.h, self.n_grid = window, h, n_grid
        self.w = w = h / SUB
        n = len(window)
        counts = np.bincount(((window - window[0]) / w).astype(np.int64)).astype(float)
        self.bound = (np.convolve(counts, _KMAX)[_REACH:_REACH + len(counts)] + _TAIL * n) / n
        self.bound *= 1 + 1e-9  # rounding (e.g. a grid point binned one bin over)
        best = int(self.bound.argmax())
        self.upper = float(self.bound[best])
        # a few grid points around the best bin's middle (as np.linspace places them)
        step = (window[-1] - window[0]) / (n_grid - 1)
        mid = int(((best + 0.5) * w) / step) if step > 0 else 0
        idx = np.arange(max(0, mid - 2), min(n_grid, mid + 3))
        pts = idx * step + window[0]
        pts[idx == n_grid - 1] = window[-1]
        self.lower = float(_density(window, pts, h).max())
        self._exact: float | None = None

    @property
    def exact(self) -> float:
        if self._exact is None:
            window = self.window
            grid = np.linspace(window[0], window[-1], self.n_grid)
            gbin = np.minimum(((grid - window[0]) / self.w).astype(np.int64),
                              len(self.bound) - 1)
            todo = self.bound[gbin] >= self.lower
            self._exact = (max(self.lower, _density(window, grid[todo], self.h).max())
                           if todo.any() else self.lower)
        return self._exact


def _peak(window: np.ndarray, h: float, n_grid: int) -> float:
    return _Peak(window, h, n_grid).exact


class ZoneFinder:
    """Zones at any bar t, computed lazily. ``at(t)`` is cached per bar (callers ask it at
    few bars); the building blocks keep only the last bar, so memory stays small.

    ``first(t, accept, near=...)`` only builds the clusters whose band can meet the price
    range ``near`` and only computes the density for zones that ``accept`` takes, so a
    pattern can ask at every bar cheaply.
    """

    GRID = 200

    def __init__(self, high, low, close, atr, params: ZoneParams, *,
                 with_confidence: bool = False):
        self.params = params
        self._filter = params.use_density and params.confidence > 0
        self._with_confidence = with_confidence
        self.close = np.asarray(close, float)
        self.atr = np.asarray(atr, float)
        self._atr = self.atr.tolist()
        sh, sl = swing_points(np.asarray(high, float), np.asarray(low, float), params.swing)
        hi_idx, lo_idx = np.flatnonzero(sh), np.flatnonzero(sl)
        idx = np.concatenate([hi_idx, lo_idx])
        price = np.concatenate([np.asarray(high, float)[hi_idx], np.asarray(low, float)[lo_idx]])
        order = np.argsort(idx, kind="stable")
        self._idx = idx[order]
        self._price = price[order]
        bars = np.arange(len(self.close))
        # swing points usable at t: indices i with t - lookback < i <= t - swing
        self._lo = np.searchsorted(self._idx, bars - params.lookback, side="right").tolist()
        self._hi = np.searchsorted(self._idx, bars - params.swing, side="right").tolist()
        self._cache: dict[int, list[Zone]] = {}
        # one bar each: a pattern asks about a bar, then moves on (no unbounded growth)
        self._sorted_last: tuple[int, tuple | None] = (-1, None)
        self._peak_last: tuple[int, _Peak | None] = (-1, None)

    # ---- building blocks -------------------------------------------------------------

    def _sorted(self, t: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Sorted swing prices known at t, the cluster start indices plus the end, and the
        tolerance. Written for speed: patterns call it at most bars."""
        if self._sorted_last[0] == t:
            return self._sorted_last[1]
        out = None
        a = self._atr[t]
        lo, hi = self._lo[t], self._hi[t]
        if hi > lo and a > 0 and math.isfinite(a):
            prices = np.sort(self._price[lo:hi])
            tol = self.params.tol * a
            starts = ((prices[1:] - prices[:-1]) >= tol).nonzero()[0] + 1
            out = (prices, np.concatenate(([0], starts, [len(prices)])), tol)
        self._sorted_last = (t, out)
        return out

    def _zones(self, t: int, near: tuple[float, float] | None = None) -> list[Zone]:
        """Unfiltered zones (confidence None) by level, optionally only those whose band
        can meet the price range ``near``."""
        sp = self._sorted(t)
        if sp is None:
            return []
        prices, bounds, tol = sp
        k0, k1 = 0, len(bounds) - 1  # clusters k0 .. k1-1
        if near is not None:
            # a band meeting [p0, p1] has its level within tol/2 of it, and every level
            # lies within tol/2 of one of its cluster's prices
            reach = tol * (1 + 1e-9)
            i0 = int(prices.searchsorted(near[0] - reach, side="left"))
            i1 = int(prices.searchsorted(near[1] + reach, side="right"))
            if i0 >= i1:
                return []
            k0 = int(bounds.searchsorted(i0, side="right")) - 1
            k1 = int(bounds.searchsorted(i1 - 1, side="right"))
        half = tol / 2
        touches = self.params.touches
        add = np.add.reduce  # sums exactly as ndarray.mean does
        out = []
        cut = bounds[k0:k1 + 1].tolist()
        for b, e in zip(cut[:-1], cut[1:], strict=True):
            if e - b >= touches:
                level = float(add(prices[b:e]) / (e - b))
                out.append(Zone(level, level - half, level + half, e - b, None))
        return out

    def _peak(self, t: int) -> _Peak:
        """The density peak of the lookback window at t."""
        last_t, got = self._peak_last
        if last_t != t or got is None:
            p = self.params
            window = np.sort(self.close[max(0, t - p.lookback + 1):t + 1])
            got = _Peak(window, p.bandwidth * self.atr[t], self.GRID)
            self._peak_last = (t, got)
        return got

    def _finish(self, t: int, zones: list[Zone]) -> list[Zone]:
        """Apply the confidence filter, and fill in confidences when asked to.

        A zone's confidence is clip(density / peak, 0, 1); the filter drops it when that is
        below the threshold. The peak's bounds decide most zones: density / lower < thr
        means the zone fails (peak >= lower), density / upper >= thr that it passes.
        """
        if not zones or not (self._filter or self._with_confidence):
            return zones
        pk = self._peak(t)
        dens = _density(pk.window, np.array([z.level for z in zones]), pk.h)
        thr = self.params.confidence
        if self._with_confidence:
            conf = np.clip(dens / pk.exact, 0.0, 1.0)
            keep = ~(conf < thr) if self._filter else np.ones(len(zones), bool)
            return [replace(z, confidence=float(cf))
                    for z, cf, k in zip(zones, conf, keep, strict=True) if k]
        fail, ok = dens / pk.lower < thr, dens / pk.upper >= thr
        if not (fail | ok).all():
            ok = ~(np.clip(dens / pk.exact, 0.0, 1.0) < thr)
        return [z for z, k in zip(zones, ok, strict=True) if k]

    # ---- queries -------------------------------------------------------------------

    def at(self, t: int) -> list[Zone]:
        zones = self._cache.get(t)
        if zones is None:
            zones = self._cache[t] = self._finish(t, self._zones(t))
        return zones

    def levels(self, t: int) -> np.ndarray:
        """Levels of the zones at t (as in ``at``), without caching them (for charts)."""
        zones = self._cache.get(t)
        if zones is None:
            zones = self._finish(t, self._zones(t))
        return np.array([z.level for z in zones])

    def first(self, t: int, accept, reverse: bool = False,
              near: tuple[float, float] | None = None) -> Zone | None:
        """The first zone at t (by level; highest first with ``reverse``) that ``accept``s.

        ``near``, if given, is a price range every accepted zone's band must meet; it only
        saves work. The band is checked before the confidence, so the density is only
        computed for zones the caller would take.
        """
        if t in self._cache:
            zones = self._cache[t][::-1] if reverse else self._cache[t]
            return next((z for z in zones if accept(z)), None)
        zones = self._zones(t, near)
        for z in zones[::-1] if reverse else zones:
            if accept(z):
                kept = self._finish(t, [z])
                if kept:
                    return kept[0]
        return None

    def zones_near(self, t: int, near: tuple[float, float]) -> list[Zone]:
        """Zones at t before the confidence filter (confidence None), by level; only those
        whose band can meet the price range ``near`` are sure to be included."""
        return self._zones(t, near)

    def keep(self, t: int, zones: list[Zone]) -> list[Zone]:
        """The zones (from ``zones_near``) that pass the confidence filter, as in ``at``."""
        return self._finish(t, zones)

    def containing(self, t: int, price: float) -> Zone | None:
        return self.first(t, lambda z: z.low <= price <= z.high, near=(price, price))

    def next_beyond(self, t: int, price: float, direction: int,
                    min_distance: float) -> Zone | None:
        if direction > 0:
            cand = [z for z in self.at(t) if z.level - price >= min_distance]
            return min(cand, key=lambda z: z.level) if cand else None
        cand = [z for z in self.at(t) if price - z.level >= min_distance]
        return max(cand, key=lambda z: z.level) if cand else None
