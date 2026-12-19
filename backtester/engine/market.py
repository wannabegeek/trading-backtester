"""Market data as tensors, ready for strategies and the engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from backtester.data.schema import with_mid


@dataclass(frozen=True)
class Market:
    """One instrument's bars. All tensors have length T and share a dtype."""

    instrument: str
    timeframe: str
    timestamps: np.ndarray          # datetime64[us], bar open times (UTC)
    open: torch.Tensor              # mid prices
    high: torch.Tensor
    low: torch.Tensor
    close: torch.Tensor
    spread_open: torch.Tensor       # ask_open - bid_open

    def __len__(self) -> int:
        return self.close.shape[0]

    @classmethod
    def from_bars(cls, bars: pl.DataFrame, dtype: torch.dtype = torch.float64) -> Market:
        if bars.is_empty():
            raise ValueError("no bars")
        for col, n in (("instrument", 1), ("timeframe", 1)):
            if bars[col].n_unique() != n:
                raise ValueError(f"bars must hold a single {col}")
        if "close" not in bars.columns:
            bars = with_mid(bars)
        bars = bars.sort("timestamp")
        t = lambda c: torch.tensor(bars[c].to_numpy(), dtype=dtype)  # noqa: E731
        return cls(
            instrument=bars["instrument"][0],
            timeframe=bars["timeframe"][0],
            timestamps=bars["timestamp"].dt.replace_time_zone(None).to_numpy(),
            open=t("open"), high=t("high"), low=t("low"), close=t("close"),
            spread_open=t("ask_open") - t("bid_open"),
        )

    def window(self, start: int, stop: int) -> Market:
        """Bars [start, stop) as a new Market."""
        sl = slice(start, stop)
        return Market(self.instrument, self.timeframe, self.timestamps[sl], self.open[sl],
                      self.high[sl], self.low[sl], self.close[sl], self.spread_open[sl])

    def periods_per_year(self) -> float:
        """Bars per year, measured from the data (so FX weekends are accounted for)."""
        if len(self) < 2:
            raise ValueError("need at least two bars")
        span = (self.timestamps[-1] - self.timestamps[0]) / np.timedelta64(1, "s")
        return (len(self) - 1) / (span / (365.25 * 86400))
