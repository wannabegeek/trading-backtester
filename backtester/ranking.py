"""Monthly currency rankings: buy the top three of eight, sell the bottom three.

Three fixed rules. ``carry`` ranks by central bank rate, ``momentum`` by the
past 12 months' return against USD including interest, and ``both`` holds half
of each. Every position is against USD, so a USD slot needs no trade.

Rankings use data up to the last business day of a month; trades happen at the
next business day's price. Each side adds up to 100% of capital, and positions
are reset every month. All returns are fractions of capital. Design:
docs/superpowers/specs/2026-12-27-currency-ranking-design.md
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from backtester.data.macro import CURRENCIES

RULES = ("carry", "momentum", "both")
SLOTS = 3                # bought, and the same number sold
LOOKBACK = 12            # months
SLIPPAGE_BPS = 0.2       # per side
BROKER_CUT = 0.005       # a year, of the size of every position
FIRST_RANKING = date(2000, 1, 31)
OLD_SPREAD = 2           # years before our bars start: this many times the first year's spread

NY = "America/New_York"
DAY = np.timedelta64(1, "D")


@dataclass
class MonthlyRun:
    rule: str
    months: np.ndarray    # datetime64[M], the month each return belongs to
    weights: np.ndarray   # months x currencies, share of capital
    spot: np.ndarray
    interest: np.ndarray  # before the broker's cut
    cut: np.ndarray       # cost, positive
    trading: np.ndarray   # cost, positive
    net: np.ndarray


def slot_weights(scores: np.ndarray) -> np.ndarray:
    """Weights for one ranking, highest score bought. Ties share their places."""
    n = scores.size
    places = np.zeros(n)
    places[:SLOTS], places[n - SLOTS:] = 1 / SLOTS, -1 / SLOTS
    ordered = -np.sort(-scores)
    return np.array([places[ordered == s].mean() for s in scores])


def spreads_by_year(bars: dict[str, pl.DataFrame]) -> dict[str, dict[int, float]]:
    """Median spread (bps) by year in the 11:00 New York hour, near the Fed's noon rate."""
    out = {}
    for cur, df in bars.items():
        local = pl.col("timestamp").dt.convert_time_zone(NY)
        by_year = dict(df.filter(local.dt.hour() == 11).group_by(local.dt.year().alias("year"))
                       .agg((pl.col("spread") / pl.col("close")).median() * 1e4)
                       .sort("year").iter_rows())
        first = min(by_year)
        out[cur] = {**{y: OLD_SPREAD * by_year[first] for y in range(1999, first)}, **by_year}
    return out


@dataclass
class _Panel:
    days: np.ndarray      # business days
    values: np.ndarray    # days x currencies
    first_day: np.datetime64
    rates: np.ndarray     # calendar days x currencies, percent
    paid: np.ndarray      # running total of interest over USD, before each calendar day

    @classmethod
    def build(cls, values: pl.DataFrame, rates: pl.DataFrame) -> _Panel:
        r = rates.select(CURRENCIES).to_numpy()
        daily = (r - r[:, :1]) / 100 / 365
        return cls(values["date"].to_numpy().astype("datetime64[D]"),
                   values.select(CURRENCIES).to_numpy(),
                   rates["date"].to_numpy().astype("datetime64[D]")[0], r,
                   np.vstack([np.zeros(r.shape[1]), np.cumsum(daily, axis=0)]))

    def rate_row(self, i: np.ndarray) -> np.ndarray:
        """Calendar-day rows for business-day rows ``i``."""
        return ((self.days[i] - self.first_day) / DAY).astype(int)

    def interest(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Interest over USD from day ``a`` up to but not including day ``b``."""
        return self.paid[self.rate_row(b)] - self.paid[self.rate_row(a)]

    def rankings(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows of every month's last business day, and which of them trade."""
        month = self.days.astype("datetime64[M]")
        ends = np.flatnonzero(np.append(month[1:] != month[:-1], True))
        use = np.flatnonzero((month[ends] >= np.datetime64(FIRST_RANKING, "M"))
                             & (ends + 2 < self.days.size))  # held at least a day
        return ends, use


def _scores(rule: str, p: _Panel) -> np.ndarray:
    ends, use = p.rankings()
    now = ends[use]
    if rule == "carry":
        return p.rates[p.rate_row(now)]
    if use.size and use[0] < LOOKBACK:
        raise ValueError(f"momentum needs {LOOKBACK} months of prices before the first ranking")
    before = ends[use - LOOKBACK]
    return p.values[now] / p.values[before] - 1 + p.interest(before, now)


def scores(rule: str, values: pl.DataFrame, rates: pl.DataFrame) -> np.ndarray:
    """What ``carry`` or ``momentum`` ranks by: months x currencies."""
    return _scores(rule, _Panel.build(values, rates))


def _weights(rule: str, p: _Panel, keep: np.ndarray) -> np.ndarray:
    if rule == "both":
        return (_weights("carry", p, keep) + _weights("momentum", p, keep)) / 2
    s = _scores(rule, p)
    w = np.zeros_like(s)
    for i, row in enumerate(s):
        w[i, keep] = slot_weights(row[keep])
    return w


def run_rule(rule: str, values: pl.DataFrame, rates: pl.DataFrame,
             spreads: dict[str, dict[int, float]], exclude: str | None = None) -> MonthlyRun:
    """One rule from its first ranking to the last price. ``exclude`` drops a currency."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    if exclude is not None and exclude not in CURRENCIES:
        raise ValueError(f"unknown currency {exclude!r}")
    p = _Panel.build(values, rates)
    w = _weights(rule, p, np.array([c != exclude for c in CURRENCIES]))

    ends, use = p.rankings()
    start = ends[use] + 1
    stop = np.append(start[1:], p.days.size - 1)
    growth = p.values[stop] / p.values[start]
    held_days = (p.days[stop] - p.days[start]) / DAY

    def side_cost(rows: np.ndarray) -> np.ndarray:  # per unit traded; USD is free
        years = p.days[rows].astype("datetime64[Y]").astype(int) + 1970
        return np.array([[0.0] + [(spreads[c][int(y)] / 2 + SLIPPAGE_BPS) * 1e-4
                                  for c in CURRENCIES[1:]] for y in years])

    drifted = w * growth
    traded = np.abs(w - np.vstack([np.zeros(w.shape[1]), drifted[:-1]]))
    trading = (traded * side_cost(start)).sum(axis=1)
    trading[-1] += (np.abs(drifted[-1]) * side_cost(stop[-1:])[0]).sum()

    spot = (w * (growth - 1)).sum(axis=1)
    interest = (w * p.interest(start, stop)).sum(axis=1)
    cut = BROKER_CUT * held_days / 365 * np.abs(w[:, 1:]).sum(axis=1)
    return MonthlyRun(rule, p.days[start].astype("datetime64[M]"), w, spot, interest, cut,
                      trading, spot + interest - cut - trading)
