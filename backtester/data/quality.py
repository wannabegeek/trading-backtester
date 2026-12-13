"""Data-quality checks on bars."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import polars as pl

_STEP = {"1h": timedelta(hours=1), "4h": timedelta(hours=4), "1d": timedelta(days=1)}
# Gaps longer than this are reported (FX weekends are ~48h, so allow for them).
_REPORT_GAP = {"1h": timedelta(hours=3), "4h": timedelta(hours=12), "1d": timedelta(days=4)}


@dataclass
class QualityReport:
    rows: int
    duplicates: int
    out_of_order: int
    bad_ohlc: int
    crossed_quotes: int
    gaps: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.duplicates or self.out_of_order or self.bad_ohlc or self.crossed_quotes)


def check_bars(df: pl.DataFrame) -> QualityReport:
    """Check one instrument/timeframe/source series."""
    if df.is_empty():
        return QualityReport(0, 0, 0, 0, 0)
    timeframes = df["timeframe"].unique().to_list()
    if len(timeframes) != 1:
        raise ValueError("check one timeframe at a time")
    tf = timeframes[0]
    ts = df["timestamp"]
    diffs = ts.diff().drop_nulls()
    bad_ohlc = 0
    for side in ("bid", "ask"):
        o, h, lo, c = (df[f"{side}_{k}"] for k in ("open", "high", "low", "close"))
        bad_ohlc += int(((h < o) | (h < c) | (lo > o) | (lo > c) | (h < lo)).sum())
    gaps = []
    if tf in _REPORT_GAP:
        prev = ts.shift(1)
        mask = (ts - prev) > _REPORT_GAP[tf]
        for a, b in zip(prev.filter(mask), ts.filter(mask), strict=True):
            gaps.append((a.isoformat(), b.isoformat()))
    return QualityReport(
        rows=df.height,
        duplicates=df.height - ts.n_unique(),
        out_of_order=int((diffs < timedelta(0)).sum()),
        bad_ohlc=bad_ohlc,
        crossed_quotes=int((df["ask_close"] < df["bid_close"]).sum()),
        gaps=gaps,
    )
