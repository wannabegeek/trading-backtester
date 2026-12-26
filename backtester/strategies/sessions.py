"""Fixed time-of-day rules: hold the dollar long or short during set hours.

The hours come from two papers and are not tuned (design:
docs/superpowers/specs/2026-12-26-time-of-day-design.md):

* ``home_hours``: a currency tends to fall during its own trading day
  (Breedon & Ranaldo, SNB working paper 2011-4).
* ``tokyo_fix`` / ``europe_fix``: the dollar tends to rise before the daily
  benchmark fixes and fall after them (Krohn, Mueller & Whelan, Bank of
  Canada working paper 2021-48).

Each edge of a window follows its own city's clock, so daylight saving is
handled even in the weeks when two cities change on different dates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from backtester.engine.market import Market
from backtester.strategies.base import Strategy, latch

NY, LON, TOK, SYD = ("America/New_York", "Europe/London", "Asia/Tokyo", "Australia/Sydney")
PAIRS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD")
HOUR = np.timedelta64(1, "h")


@dataclass(frozen=True)
class Edge:
    hour: int
    tz: str


@dataclass(frozen=True)
class Window:
    start: Edge
    end: Edge
    usd: int  # +1 long USD, -1 short USD


def _home(start: Edge, end: Edge) -> tuple[Window, ...]:
    return (Window(start, end, 1), Window(Edge(8, NY), Edge(16, NY), -1))


_EUROPE = _home(Edge(7, LON), Edge(8, NY))
_SYDNEY = _home(Edge(10, SYD), Edge(16, SYD))
_TOKYO_FIX = (Window(Edge(18, NY), Edge(10, TOK), 1), Window(Edge(10, TOK), Edge(2, NY), -1))
_EUROPE_FIX = (Window(Edge(2, NY), Edge(8, NY), 1), Window(Edge(16, LON), Edge(16, NY), -1))

RULES: dict[str, dict[str, tuple[Window, ...]]] = {
    # USDCAD is left out: both currencies share the same home hours.
    "home_hours": {"EURUSD": _EUROPE, "GBPUSD": _EUROPE, "USDCHF": _EUROPE,
                   "USDJPY": _home(Edge(8, TOK), Edge(15, TOK)),
                   "AUDUSD": _SYDNEY, "NZDUSD": _SYDNEY},
    "tokyo_fix": dict.fromkeys(PAIRS, _TOKYO_FIX),
    "europe_fix": dict.fromkeys(PAIRS, _EUROPE_FIX),
}


def local_times(times: np.ndarray, tz: str) -> pl.Series:
    """UTC times (naive datetime64) as times on ``tz``'s clock."""
    return (pl.Series(times.astype("datetime64[us]")).dt.replace_time_zone("UTC")
            .dt.convert_time_zone(tz))


def _hour(times: np.ndarray, tz: str) -> np.ndarray:
    return local_times(times, tz).dt.hour().to_numpy()


def _closed(times: np.ndarray) -> np.ndarray:
    """The FX weekend: Friday 17:00 to Sunday 17:00 New York."""
    ny = local_times(times, NY)
    day, hour = ny.dt.weekday().to_numpy(), ny.dt.hour().to_numpy()  # Monday = 1
    return ((day == 5) & (hour >= 17)) | (day == 6) | ((day == 7) & (hour < 17))


def usd_exposure(times: np.ndarray, windows: tuple[Window, ...], shift: int = 0) -> np.ndarray:
    """USD position (-1, 0, +1) wanted during the hour starting at each UTC time.

    ``shift`` moves every window that many hours later; the weekend stays put.
    """
    first = times.min().astype("datetime64[h]") - 72 * HOUR
    grid = np.arange(first, times.max().astype("datetime64[h]") + HOUR, HOUR)
    closed = _closed(grid)
    moved = grid - shift * HOUR
    usd = np.zeros(grid.size)
    for w in windows:
        on = (_hour(moved, w.start.tz) == w.start.hour) & ~closed
        # The weekend ends every window and starts none. Otherwise one ending at 02:00
        # New York would stay open on the Sunday when the clocks skip that hour.
        off = (_hour(moved, w.end.tz) == w.end.hour) | closed
        usd += w.usd * latch(on, off)
    return usd[(times.astype("datetime64[h]") - first) // HOUR]


class Sessions(Strategy):
    """One of ``RULES`` on one pair. Depends on the clock only, never on prices."""

    name = "sessions"

    def __init__(self, rule: str, instrument: str, shift: int = 0):
        super().__init__()
        if instrument not in RULES[rule]:
            raise ValueError(f"{rule} has no hours for {instrument}")
        self.rule, self.instrument, self.shift = rule, instrument, shift

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        # Decided at this bar's close and filled at the next open, so ask for the next hour.
        usd = usd_exposure(market.timestamps + HOUR, RULES[self.rule][self.instrument],
                           self.shift)
        sign = 1.0 if self.instrument.startswith("USD") else -1.0
        return torch.tensor(sign * usd + 0.0, dtype=market.close.dtype)

    def describe(self) -> dict[str, float | bool | str]:
        return {"rule": self.rule, "shift": self.shift}
