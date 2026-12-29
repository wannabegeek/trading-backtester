"""Follow trends across the 20 most traded coins; and simply holding the same coins.

The rule is from Zarattini, Pagani and Barbon, "Catching Crypto Trends" (2025). One
simulator runs both sides, so they differ only by the trend signal. Everything is
decided at a day's close (midnight UTC) and traded at the next day's open. Cash earns
nothing and nothing is borrowed. Design:
docs/superpowers/specs/2026-12-29-crypto-trends-design.md
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

LENGTHS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
TARGET, VOL_DAYS, MAX_SIZE = 0.25, 90, 1.0
COUNT = 20
HISTORY = 365           # days since a coin's first trade
MEDIAN_DAYS = 30
MIN_ENTER, MIN_STAY = 2e6, 1e6  # median dollars traded a day
MIN_MOVE = 0.005        # median daily change, either way
THRESHOLD = 0.20        # of the target; smaller changes in size aren't traded
COST = 0.0030           # of the amount traded, per side
START = date(2020, 1, 1)


@dataclass
class Panel:
    """Days by coins. NaN where a coin had no trades that day."""
    dates: list[date]
    coins: list[str]
    open: np.ndarray
    close: np.ndarray
    volume: np.ndarray


@dataclass
class Run:
    dates: list[date]
    returns: np.ndarray       # daily, after costs
    invested: np.ndarray      # share of the money in coins at each close
    count: np.ndarray         # coins held at each close
    profit: dict[str, float]  # by coin, as a share of the starting money
    traded: float             # sum of trades, each as a share of the account then
    trades: int


def make_panel(coins: pl.DataFrame) -> Panel:
    dates = pl.date_range(coins["date"].min(), coins["date"].max(), "1d", eager=True)
    names = coins["coin"].unique().sort().to_list()

    def grid(column: str) -> np.ndarray:
        wide = coins.pivot(on="coin", index="date", values=column)
        return (pl.DataFrame({"date": dates}).join(wide, on="date", how="left").sort("date")
                .select(names).fill_null(float("nan")).to_numpy())

    return Panel(dates.to_list(), names, grid("open"), grid("close"), grid("volume"))


def signals(close: np.ndarray, lengths: tuple[int, ...] = LENGTHS) -> np.ndarray:
    """1 while each length is in a trend, else 0, for one coin. Days by lengths.

    In when the close is the highest of the last n. Out when it is at or below the stop:
    the middle of the last n closes' range at entry, raised each day it is higher.
    A day without trades keeps the day before's signal."""
    real = np.flatnonzero(~np.isnan(close))
    c, k = close[real], len(lengths)
    top, middle = np.full((len(c), k), np.inf), np.full((len(c), k), np.nan)
    for j, n in enumerate(lengths):
        if len(c) >= n:
            w = sliding_window_view(c, n)
            top[n - 1:, j] = w.max(1)
            middle[n - 1:, j] = (w.max(1) + w.min(1)) / 2
    got, on, stop = np.zeros((len(c), k)), np.zeros(k, bool), np.full(k, -np.inf)
    for i, x in enumerate(c):
        high = x >= top[i]
        was, on = on, high | (on & (x > stop))
        stop = np.where(on, np.where(was, np.maximum(stop, middle[i]), middle[i]), -np.inf)
        got[i] = on
    out = np.zeros((len(close), k))
    if len(real):
        last = np.searchsorted(real, np.arange(len(close)), side="right") - 1
        out[last >= 0] = got[last[last >= 0]]
    return out


def sizes(close: np.ndarray) -> np.ndarray:
    """Target volatility over each coin's own, at most 1. NaN until there is enough history."""
    out = np.full(close.shape, np.nan)
    for j in range(close.shape[1]):
        real = np.flatnonzero(~np.isnan(close[:, j]))
        if len(real) <= VOL_DAYS:
            continue
        c = close[real, j]
        sd = sliding_window_view(c[1:] / c[:-1] - 1, VOL_DAYS).std(1, ddof=1) * np.sqrt(365)
        size = np.minimum(TARGET / np.maximum(sd, 1e-12), MAX_SIZE)
        last = np.searchsorted(real, np.arange(len(close)), side="right") - 1
        ready = last >= VOL_DAYS
        out[ready, j] = size[last[ready] - VOL_DAYS]
    return out


def _median(x: np.ndarray) -> np.ndarray:
    """Over the last MEDIAN_DAYS calendar days. NaN until there are that many."""
    out = np.full(x.shape, np.nan)
    if len(x) >= MEDIAN_DAYS:
        out[MEDIAN_DAYS - 1:] = np.median(sliding_window_view(x, MEDIAN_DAYS, axis=0), axis=-1)
    return out


def _moves(close: np.ndarray) -> np.ndarray:
    """Size of each daily change; zero on a coin's first day and days without trades."""
    out = np.zeros(close.shape)
    for j in range(close.shape[1]):
        real = np.flatnonzero(~np.isnan(close[:, j]))
        out[real[1:], j] = np.abs(close[real[1:], j] / close[real[:-1], j] - 1)
    return out


def choose(panel: Panel, count: int = COUNT, without: tuple[str, ...] = ()
           ) -> dict[int, list[int]]:
    """The most traded coins at each month end, as {row: columns}, most traded first."""
    traded = _median(np.nan_to_num(panel.volume))
    real = ~np.isnan(panel.close)
    first = np.where(real.any(0), real.argmax(0), len(real))
    allowed = np.array([c not in without for c in panel.coins])
    out = {}
    for i, day in enumerate(panel.dates):
        if (day + timedelta(1)).day != 1:
            continue
        ok = allowed & real[i] & (i - first >= HISTORY) & (traded[i] >= MIN_ENTER)
        order = np.argsort(-np.nan_to_num(traded[i]), kind="stable")
        out[i] = [int(j) for j in order if ok[j]][:count]
    return out


def simulate(panel: Panel, follow: bool, cost: float = COST, count: int = COUNT,
             lengths: tuple[int, ...] = LENGTHS, without: tuple[str, ...] = (),
             start: date = START, drops: bool = True) -> Run:
    """The rule if ``follow``, otherwise holding the same coins, at the same sizes.

    ``drops`` sells coins that go quiet during a month, as the design asks of both."""
    chosen = choose(panel, count, without)
    first = (start - panel.dates[0]).days
    if first - 1 not in chosen:
        raise ValueError(f"{start} doesn't follow a month end in the data")
    n = len(panel.dates)
    size = sizes(panel.close)
    illiquid = ((_median(np.nan_to_num(panel.volume)) < MIN_STAY)
                | (_median(_moves(panel.close)) < MIN_MOVE))
    real = ~np.isnan(panel.close)
    final = n - 1 - real[::-1].argmax(0)  # each coin's last day with trades
    ever = {j for i, got in chosen.items() if i >= first - 1 for j in got}
    signal = {j: signals(panel.close[:, j], lengths) if follow else np.ones((n, len(lengths)))
              for j in ever}

    total = 1.0
    share: dict[int, float] = {}  # each chosen coin's part of the money, coin and cash
    held: dict[int, float] = {}   # value of each coin held
    price: dict[int, float] = {}  # at which it was valued
    acted: dict[int, np.ndarray] = {}  # the signals last traded on
    dropped: set[int] = set()
    profit = dict.fromkeys(ever, 0.0)
    returns, invested, traded, trades = np.zeros(n - first), np.zeros(n - first), 0.0, 0
    number = np.zeros(n - first, int)

    for i in range(first, n):
        t = i - 1  # when everything below was decided
        if t in chosen:
            share = {j: total / count for j in chosen[t]}
            acted = {j: s for j, s in acted.items() if j in share and j not in dropped}
            dropped = set()
        dropped |= {j for j in share if drops and illiquid[t, j]}
        before = total
        for j in sorted(share.keys() | held.keys()):
            if not real[i, j]:
                continue
            value, gain = held.get(j, 0.0), 0.0
            if value:
                gain = value * (panel.open[i, j] / price[j] - 1)
                value += gain
            mine = share.get(j, 0.0) + gain
            wanted, changed = 0.0, value > 0
            if j in share and j not in dropped and size[t, j] == size[t, j]:
                now = signal[j][t]
                wanted = size[t, j] * now.mean() * mine
                changed = j not in acted or not np.array_equal(now, acted[j])
                acted[j] = now
            move = 0.0
            if wanted == 0:
                move = -value
            elif (changed or abs(value - wanted) > THRESHOLD * wanted
                  or value > mine * (1 + 1e-9)):
                # The coin and the cost of trading it must fit in its share.
                room = mine - value
                move = min(wanted - value, room / (1 + cost if room > 0 else 1 - cost))
            if abs(move) > 1e-12 * before:
                gain -= abs(move) * cost
                value += move
                traded += abs(move) / before
                trades += 1
            up = value * (panel.close[i, j] / panel.open[i, j] - 1)
            value, gain = value + up, gain + up
            if value and i == final[j] and i < n - 1:  # it never trades again
                gain -= value * cost
                traded += value / before
                trades += 1
                value = 0.0
            if j in share:
                share[j] += gain
            profit[j] += gain
            total += gain
            price[j] = panel.close[i, j]
            if value > 0:
                held[j] = value
            else:
                held.pop(j, None)
        returns[i - first] = total / before - 1
        invested[i - first] = sum(held.values()) / total
        number[i - first] = len(held)
    return Run(panel.dates[first:], returns, invested, number,
               {panel.coins[j]: p for j, p in sorted(profit.items())}, traded, trades)


def bitcoin_alone(panel: Panel, cost: float = COST, start: date = START) -> Run:
    """Holding bitcoin only, with the same sizing. Never dropped for being quiet."""
    j = [panel.coins.index("BTC")]
    only = Panel(panel.dates, ["BTC"], panel.open[:, j], panel.close[:, j], panel.volume[:, j])
    return simulate(only, False, cost=cost, count=1, start=start, drops=False)
