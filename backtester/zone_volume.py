"""Entries into support and resistance zones, and what price does next.

One row per entry: how the bar closed (rejected, inside, broke through), whether
its volume was heavy for that hour of day, and three results in ATRs. Labels use
the entry bar and earlier only; results start at the next bar's open. Described
for support; resistance is the mirror image. Design:
docs/superpowers/specs/2026-12-27-zone-volume-design.md
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from backtester.indicators.classic import atr
from backtester.indicators.ema import ema, period_to_alpha
from backtester.patterns.zones import Zone, ZoneFinder, ZoneParams
from backtester.sessions_study import relative_volume

HEAVY = 1.5          # times the usual volume for the hour
HORIZON = 24         # bars held, and bars before the next entry
STOP_BUFFER = 0.5    # ATRs beyond the zone or the bar
MIN_EMA_GAP = 1.0    # ATRs from the close to the EMA
EMA_PERIOD = 50
WARMUP = 200
SLIPPAGE = 0.2e-4    # per side
ZONES = ZoneParams(use_density=False)

SCHEMA = {
    "pair": pl.String, "bar": pl.Int64, "time": pl.Datetime("us", "UTC"), "side": pl.Int64,
    "close_at": pl.String, "heavy": pl.Boolean, "size": pl.Float64,
    "reversal": pl.Float64, "reversal_gross": pl.Float64,
    "ema_trade": pl.Float64, "ema_gross": pl.Float64, "ema_exit": pl.String,
    "breakdown": pl.Float64, "breakdown_gross": pl.Float64,
}


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    return atr(*(torch.tensor(x) for x in (high, low, close))).numpy()


def _ema(close: np.ndarray) -> np.ndarray:
    return ema(torch.tensor(close), period_to_alpha(EMA_PERIOD)).numpy()


def _moved(zones: list[Zone], by: float) -> list[Zone]:
    """The zones moved by ``by``, without those that land on a real one."""
    out = [Zone(z.level + by, z.low + by, z.high + by, z.touches, None) for z in zones]
    return [m for m in out if not any(m.low <= z.high and z.low <= m.high for z in zones)]


def _entered(zones: list[Zone], before: float, high: float, low: float) -> tuple[int, Zone] | None:
    """(side, zone) for the first zone reached from outside; None if none, or both sides."""
    support = [z for z in zones if before > z.high >= low]
    resistance = [z for z in zones if before < z.low <= high]
    if bool(support) == bool(resistance):
        return None
    if support:
        return 1, max(support, key=lambda z: z.level)
    return -1, min(resistance, key=lambda z: z.level)


def _ema_trade(o: np.ndarray, h: np.ndarray, lo: np.ndarray, first: int, side: int,
               target: float, stop: float) -> tuple[int, float, str]:
    """(exit bar, exit price, reason) for a trade entered at the open of bar ``first``."""
    worst, best = (lo, h) if side > 0 else (h, lo)
    for b in range(first, first + HORIZON):
        if side * (o[b] - stop) <= 0:
            return b, o[b], "stop"
        if side * (o[b] - target) >= 0:
            return b, o[b] if b == first else target, "target"
        if side * (worst[b] - stop) <= 0:
            return b, stop, "stop"
        if side * (best[b] - target) >= 0:
            return b, target, "target"
    return first + HORIZON, o[first + HORIZON], "time"


def find_entries(bars: pl.DataFrame, offset: float = 0.0) -> pl.DataFrame:
    """Every zone entry in one pair's hourly bars. With ``offset``, zones are moved by that
    many ATRs and bars touching a real one are skipped, to compare with similar bars where
    there is no zone."""
    bars = bars.sort("timestamp")
    pair, times = bars["instrument"][0], bars["timestamp"]
    o, h, lo, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    half = (bars["ask_open"] - bars["bid_open"]).to_numpy() / 2
    rel = relative_volume(bars)["rel"].fill_null(float("nan")).to_numpy()
    a, line = _atr(h, lo, c), _ema(c)
    finder = ZoneFinder(h, lo, c, a, ZONES)

    rows, free = [], WARMUP
    for t in range(WARMUP, len(c) - HORIZON - 1):
        if t < free or not np.isfinite(rel[t]):
            continue
        unit, before = a[t - 1], c[t - 1]
        reach = (abs(offset) + 1) * unit if offset else 0.0
        zones = finder.zones_near(t - 1, (min(lo[t], before) - reach, max(h[t], before) + reach))
        if offset:
            if any(z.low <= h[t] and lo[t] <= z.high for z in zones):
                continue  # this bar touches a real zone
            zones = _moved(zones, offset * unit)
        got = _entered(zones, before, h[t], lo[t])
        if got is None:
            continue
        free = t + HORIZON
        side, z = got
        near, far, tip = (z.high, z.low, lo[t]) if side > 0 else (z.low, z.high, h[t])
        close_at = ("reject" if side * (c[t] - near) > 0 else
                    "break" if side * (c[t] - far) < 0 else "inside")

        first, last = t + 1, t + 1 + HORIZON
        paid = half[first] + SLIPPAGE * o[first]

        def cost(bar: int, price: float, paid=paid, unit=unit) -> float:
            return (paid + half[bar] + SLIPPAGE * price) / unit

        move, move_cost = side * (o[last] - o[first]) / unit, cost(last, o[last])
        net = gross = reason = None
        if close_at == "reject" and side * (line[t] - c[t]) >= MIN_EMA_GAP * unit * (1 - 1e-9):
            stop = side * min(side * far, side * tip) - side * STOP_BUFFER * unit
            b, price, reason = _ema_trade(o, h, lo, first, side, line[t], stop)
            gross = side * (price - o[first]) / unit
            net = gross - cost(b, price)
        rows.append((pair, t, times[t], side, close_at, bool(rel[t] >= HEAVY),
                     (h[t] - lo[t]) / unit, move - move_cost, move, net, gross, reason,
                     -move - move_cost, -move))
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")
