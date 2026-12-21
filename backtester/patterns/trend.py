"""Trend direction filters: EMA, ZLEMA and a higher-timeframe EMA.

Higher-timeframe buckets follow ``backtester.data.resample``: the FX day ends
at 17:00 New York time (DST-aware), 4-hour buckets are anchored to the same
close, and weekly buckets run from Sunday 17:00 to Friday 17:00 New York.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from backtester.data.resample import _SESSION_SHIFT, NY
from backtester.indicators.ema import ema, period_to_alpha, zlema

_US = {"1h": 3_600_000_000, "4h": 4 * 3_600_000_000, "1d": 24 * 3_600_000_000,
       "1w": 7 * 24 * 3_600_000_000}
_EVERY = {"4h": "4h", "1d": "1d", "1w": "1w"}
_NEXT = {"1h": "4h", "4h": "1d", "1d": "1w"}


def _session_time(timestamps: np.ndarray) -> np.ndarray:
    """UTC open times as New York wall-clock microseconds, shifted so sessions start at 00:00."""
    s = (pl.Series(np.asarray(timestamps).astype("datetime64[us]"))
         .dt.replace_time_zone("UTC").dt.convert_time_zone(NY).dt.replace_time_zone(None)
         .dt.offset_by(_SESSION_SHIFT))
    return s.to_numpy().astype("int64"), s


def _completed_buckets(timestamps: np.ndarray, close: np.ndarray, timeframe: str):
    """Closes of the next timeframe's buckets and the bar index at which each completes."""
    if timeframe not in _NEXT:
        raise ValueError(f"no higher timeframe than {timeframe!r}")
    target = _NEXT[timeframe]
    sess_us, sess = _session_time(timestamps)
    key = sess.dt.truncate(_EVERY[target]).to_numpy().astype("int64")
    # Bars are sorted, so each bucket is a contiguous run.
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    last = first + counts - 1
    ends = key[last] + _US[target]
    bar_closed = sess_us[last] + _US[timeframe]
    # Complete at the bucket's last bar if it closes with the bucket, else at the next bar.
    done = np.where(bar_closed >= ends, last, last + 1)
    keep = done < len(close)
    return close[last][keep], done[keep]


def bucket_closes(timestamps: np.ndarray, close: np.ndarray, timeframe: str) -> np.ndarray:
    """Closes of the completed next-timeframe buckets, in time order."""
    return _completed_buckets(timestamps, close, timeframe)[0]


def _sign(price: np.ndarray, avg: np.ndarray) -> np.ndarray:
    """Sign of price - avg, with float rounding noise (relative 1e-12) counted as equal."""
    diff = price - avg
    diff[np.abs(diff) <= 1e-12 * np.abs(price)] = 0.0
    return np.sign(diff).astype(np.int8)


def trend_direction(timestamps: np.ndarray, close: np.ndarray, timeframe: str, *,
                    kind: str, period: float) -> np.ndarray:
    """+1 / -1 / 0 (equal) per bar. ``kind`` is ``ema``, ``zlema`` or ``htf_ema``."""
    close = np.asarray(close, dtype=np.float64)
    if kind in ("ema", "zlema"):
        x = torch.from_numpy(close)
        avg = ema(x, period_to_alpha(period)) if kind == "ema" else zlema(x, period)
        return _sign(close, avg.numpy())
    if kind != "htf_ema":
        raise ValueError(f"unknown trend kind {kind!r}")
    bclose, done = _completed_buckets(timestamps, close, timeframe)
    out = np.zeros(len(close), dtype=np.int8)
    if len(bclose) == 0:
        return out
    avg = ema(torch.from_numpy(np.ascontiguousarray(bclose)), period_to_alpha(period)).numpy()
    sign = _sign(bclose, avg)
    count = np.searchsorted(done, np.arange(len(close)), side="right")
    has = count > 0
    out[has] = sign[count[has] - 1]
    return out
