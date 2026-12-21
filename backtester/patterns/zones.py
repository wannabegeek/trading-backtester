"""Support/resistance zones from clustered swing points, with a density-based confidence.

A swing point at bar i needs `swing` bars after it to be confirmed, so it is only used from bar
i + swing on. Everything in `ZoneFinder.at(t)` depends on bars <= t only.
"""

from dataclasses import dataclass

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
    confidence: float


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


class ZoneFinder:
    GRID = 200

    def __init__(self, high, low, close, atr, params: ZoneParams):
        self.params = params
        self.close = np.asarray(close, float)
        self.atr = np.asarray(atr, float)
        sh, sl = swing_points(np.asarray(high, float), np.asarray(low, float), params.swing)
        hi_idx, lo_idx = np.flatnonzero(sh), np.flatnonzero(sl)
        idx = np.concatenate([hi_idx, lo_idx])
        price = np.concatenate([np.asarray(high, float)[hi_idx], np.asarray(low, float)[lo_idx]])
        order = np.argsort(idx, kind="stable")
        self._idx = idx[order]
        self._price = price[order]
        self._cache: dict[int, list[Zone]] = {}

    def at(self, t: int) -> list[Zone]:
        zones = self._cache.get(t)
        if zones is None:
            zones = self._cache[t] = self._compute(t)
        return zones

    def _compute(self, t: int) -> list[Zone]:
        p = self.params
        a = self.atr[t]
        if not np.isfinite(a) or a <= 0:
            return []
        lo = np.searchsorted(self._idx, t - p.lookback, side="right")  # i > t - lookback
        hi = np.searchsorted(self._idx, t - p.swing, side="right")  # i <= t - swing
        if hi <= lo:
            return []
        prices = np.sort(self._price[lo:hi])
        tol = p.tol * a
        splits = np.flatnonzero(np.diff(prices) >= tol) + 1
        clusters = [c for c in np.split(prices, splits) if len(c) >= p.touches]
        if not clusters:
            return []
        levels = np.array([c.mean() for c in clusters])
        conf = self._density_confidence(t, levels, a)
        half = tol / 2
        zones = []
        for c, level, cf in zip(clusters, levels, conf, strict=True):
            if p.use_density and cf < p.confidence:
                continue
            zones.append(Zone(float(level), float(level - half), float(level + half),
                              len(c), float(cf)))
        return zones

    def _density_confidence(self, t: int, levels: np.ndarray, a: float) -> np.ndarray:
        p = self.params
        window = self.close[max(0, t - p.lookback + 1):t + 1]
        h = p.bandwidth * a
        grid = np.linspace(window.min(), window.max(), self.GRID)

        def density(x):
            z = (window[None, :] - x[:, None]) / h
            return np.exp(-0.5 * z * z).mean(axis=1)

        peak = density(grid).max()
        return np.clip(density(levels) / peak, 0.0, 1.0)

    def containing(self, t: int, price: float) -> Zone | None:
        for z in self.at(t):
            if z.low <= price <= z.high:
                return z
        return None

    def next_beyond(self, t: int, price: float, direction: int,
                    min_distance: float) -> Zone | None:
        if direction > 0:
            cand = [z for z in self.at(t) if z.level - price >= min_distance]
            return min(cand, key=lambda z: z.level) if cand else None
        cand = [z for z in self.at(t) if price - z.level >= min_distance]
        return max(cand, key=lambda z: z.level) if cand else None
