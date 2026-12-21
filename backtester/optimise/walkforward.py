"""Walk-forward folds: train on one window, validate on the next, roll forward.

    time ──────────────────────────────────────────────────────────▶
    Fold 0: [ train ......... ] gap [ validate ]
    Fold 1:        [ train ......... ] gap [ validate ]
    Fold 2:               [ train ......... ] gap [ validate ]

Window lengths are calendar time (so they mean the same thing on every
timeframe); the gap is a number of bars, at least the longest indicator
lookback. Validation windows sit on a fixed calendar grid, so they tile the
out-of-sample period exactly, with no overlap and no holes. Only full
validation windows are used. ``anchored=True`` keeps every training window
starting at the first bar, so it grows instead of rolling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_YEAR_US = 365.25 * 86400 * 1_000_000


@dataclass(frozen=True)
class Fold:
    index: int
    train: tuple[int, int]      # bar indices [start, end)
    validate: tuple[int, int]   # bar indices [start, end)


def _years(years: float) -> np.timedelta64:
    return np.timedelta64(round(years * _YEAR_US), "us")


def walk_forward_folds(timestamps: np.ndarray, train_years: float, validate_years: float,
                       gap_bars: int, anchored: bool = False) -> list[Fold]:
    if train_years <= 0 or validate_years <= 0:
        raise ValueError("window lengths must be positive")
    if gap_bars < 0:
        raise ValueError("gap_bars must be zero or more")
    t = np.asarray(timestamps).astype("datetime64[us]")
    n = len(t)
    train, val = _years(train_years), _years(validate_years)

    first_val = int(np.searchsorted(t, t[0] + train)) + gap_bars
    folds: list[Fold] = []
    if first_val < n:
        grid0 = t[first_val]
        k = 0
        while grid0 + (k + 1) * val <= t[-1]:
            v0 = first_val if k == 0 else int(np.searchsorted(t, grid0 + k * val))
            v1 = int(np.searchsorted(t, grid0 + (k + 1) * val))
            te = v0 - gap_bars
            ts = 0 if anchored else int(np.searchsorted(t, t[te] - train))
            folds.append(Fold(k, (ts, te), (v0, v1)))
            k += 1
    if not folds:
        span = (t[-1] - t[0]) / _years(1) if n else 0.0
        raise ValueError(
            f"not enough data for one fold: have {span:.1f} years, need "
            f"{train_years} train + {gap_bars} gap bars + {validate_years} validate")
    return folds


def reserve_fold(timestamps: np.ndarray, cutoff: np.datetime64, train_years: float,
                 gap_bars: int, anchored: bool = False, index: int = 0) -> Fold:
    """The fold for a reserve test: validate on every bar from ``cutoff`` on,
    after training on the ``train_years`` before it (less the gap), exactly as
    a walk-forward fold would. The training window uses only bars before the
    cutoff, so it can be worked out without loading the reserve."""
    if train_years <= 0 or gap_bars < 0:
        raise ValueError("need train_years > 0 and gap_bars >= 0")
    t = np.asarray(timestamps).astype("datetime64[us]")
    r0 = int(np.searchsorted(t, np.datetime64(cutoff, "us")))
    te = r0 - gap_bars
    if te <= 0:
        raise ValueError("no training bars before the reserve cutoff")
    ts = 0 if anchored else int(np.searchsorted(t, t[te] - _years(train_years)))
    if t[te] - t[ts] < _years(train_years) * 0.9:
        raise ValueError(f"not enough history before the cutoff for {train_years} years "
                         f"of training plus a {gap_bars}-bar gap")
    return Fold(index, (ts, te), (r0, len(t)))
