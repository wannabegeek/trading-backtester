"""Hold bitcoin above its 200-day average, otherwise cash; and simply holding it.

Each midnight UTC the rule compares the last price with the average of the last
200 daily closes, then trades at 01:00, or the next hour with a trade that day.
Returns run midnight to midnight, after costs. Cash earns nothing. Design:
docs/superpowers/specs/2026-12-28-bitcoin-trend-design.md
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from backtester.data.crypto import daily_closes

DAYS = 200
COST = 0.0030     # of the amount traded, per side: fees, spread and slippage
FIRST_HOUR = 1    # UTC


@dataclass
class TrendRun:
    dates: list[date]
    rule: np.ndarray  # daily returns after costs
    hold: np.ndarray
    held: np.ndarray  # share of each day in the coin
    trades: int


def _fills(bars: pl.DataFrame, days: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each day's first tradable hour and its open; NaN on days with none."""
    first = (bars.with_columns(date=pl.col("timestamp").dt.date(),
                               hour=pl.col("timestamp").dt.hour().cast(pl.Float64))
             .filter((pl.col("hour") >= FIRST_HOUR) & (pl.col("volume") > 0))
             .sort("timestamp").group_by("date").agg(pl.col("hour", "open").first()))
    got = days.join(first, on="date", how="left").sort("date").with_columns(
        pl.col("hour", "open").fill_null(float("nan")))
    return got["hour"].to_numpy(), got["open"].to_numpy()


def _follow(want: np.ndarray, before: np.ndarray, after: np.ndarray, hour: np.ndarray,
            price: np.ndarray, cost: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(daily returns, share of day held, trades) for a wish to hold, one per day.

    ``before`` and ``after`` are the prices at the midnights either side of the day.
    """
    out, held, trades, holding = np.zeros(len(want)), np.zeros(len(want)), 0, False
    for i, wish in enumerate(want):
        if wish == holding or np.isnan(price[i]):
            if holding:
                out[i], held[i] = after[i] / before[i] - 1, 1
        elif wish:
            out[i], held[i] = (1 - cost) * after[i] / price[i] - 1, 1 - hour[i] / 24
            holding, trades = True, trades + 1
        else:
            out[i], held[i] = (1 - cost) * price[i] / before[i] - 1, hour[i] / 24
            holding, trades = False, trades + 1
    return out, held, trades


def run_trend(bars: pl.DataFrame, start: date | None = None, days: int = DAYS,
              cost: float = COST) -> TrendRun:
    """The rule and holding, from ``start`` or the first midnight with enough closes."""
    bars = bars.sort("timestamp")
    closes = daily_closes(bars)
    dates, c = closes["date"].to_list(), closes["close"].to_numpy()
    if (dates[-1] - dates[0]).days + 1 != len(dates):
        raise ValueError("a day is missing from the bars")
    first = days if start is None else (start - dates[0]).days
    if first < days or first >= len(c):
        raise ValueError(f"not enough history for a {days}-day average on {start}")

    hour, price = _fills(bars, closes.select("date"))
    # Day i's decision sees closes up to day i - 1, the last one before its midnight.
    average = np.array([c[i - days:i].mean() for i in range(first, len(c))])
    before, after = c[first - 1:-1], c[first:]
    above = before > average * (1 + 1e-12)  # equal, give or take rounding, is cash
    args = before, after, hour[first:], price[first:], cost
    rule, held, trades = _follow(above, *args)
    hold, _, _ = _follow(np.ones(len(above), bool), *args)
    return TrendRun(dates[first:], rule, hold, held, trades)
