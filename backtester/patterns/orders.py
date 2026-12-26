"""Stop-order entry, stop/target exit simulator for pattern setups.

A setup at bar s places a stop order at its close. The order is live in bars
s+1 ... s+entry_bars and fills at max(open, entry) (mirrored for shorts). If
the entry bar also reaches the stop, the trade is stopped out in that bar.

Bars are mid prices; entry, stop and target are execution prices. With
``half_spread`` (per bar, e.g. ``spread_open / 2``) each level triggers on the side
that trades it: a long entry when the ask (mid + half spread) reaches it, long exits
when the bid does (shorts mirrored); gap checks use the bid/ask open the same way.
Fills at a level are recorded as the mid-equivalent (a buy at X as X - half spread,
a sell as X + half spread), and fills at the open as the mid open, because the
engine charges half a spread at every fill. Without it, triggers use mids.
From the next bar on: a gap through the stop exits at the open, a gap through
the target exits at the target, and a bar containing both stop and target is a
stop. After ``max_hold`` bars the trade exits at the next bar's open, unless that
open gaps through the stop (a stop at the open) or the target (a target exit).

With ``breakeven_at`` = f > 0, once a bar's high (bid, for a long) reaches f of the way
from the fill to the target, the stop moves to the fill price from the next bar on (the
order of the high and the low inside that bar is unknown). A trade then stopped at the
moved stop has reason "breakeven".

The result follows the engine convention: ``positions[b-1]`` is the position
held during bar b, and ``fills.entry[b]`` / ``fills.exit[b]`` are the intrabar
entry / exit prices of the position held during bar b (NaN: the open).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from backtester.engine import Fills


@dataclass(frozen=True)
class Setup:
    bar: int
    direction: int      # +1 long, -1 short
    entry: float
    stop: float
    target: float


@dataclass(frozen=True)
class TradeInfo:
    setup_bar: int
    entry_bar: int
    exit_bar: int       # -1 while open at the end
    direction: int
    entry: float
    exit: float         # nan while open at the end
    stop: float         # the setup's stop, before any break-even move
    target: float
    reason: str        # "stop" | "breakeven" | "target" | "time" | "open"


@dataclass
class SimResult:
    positions: np.ndarray
    fills: Fills
    trades: list[TradeInfo]


def _valid(s: Setup) -> bool:
    if s.direction == 1:
        return s.stop < s.entry < s.target
    if s.direction == -1:
        return s.target < s.entry < s.stop
    return False


def simulate(open: np.ndarray, high: np.ndarray, low: np.ndarray, setups: list[Setup],
             *, max_hold: int = 20, entry_bars: int = 1,
             long_only: bool = False, half_spread: np.ndarray | None = None,
             breakeven_at: float = 0.0) -> SimResult:
    if not 0.0 <= breakeven_at < 1.0:
        raise ValueError("breakeven_at must be in [0, 1)")
    T = len(open)
    hs = np.zeros(T) if half_spread is None else np.asarray(half_spread, dtype=float)
    pos = np.zeros(T)
    f_entry = np.full(T, np.nan)
    f_exit = np.full(T, np.nan)
    trades: list[TradeInfo] = []
    views = {1: (open, high, low), -1: (-open, -low, -high)}
    free = 0  # first setup bar that may place a new order

    for s in sorted(setups, key=lambda x: x.bar):
        if s.bar < free or s.bar >= T - 1 or not _valid(s):
            continue
        if long_only and s.direction != 1:
            continue
        d = s.direction
        # Work in the long view: price' = d * price (highs and lows swap for shorts).
        entry, stop, target = d * s.entry, d * s.stop, d * s.target
        Op, H, L = views[d]

        last = min(s.bar + entry_bars, T - 1)
        # In the long view the entry buys at the ask (mid + hs), exits sell at the bid.
        eb = next((b for b in range(s.bar + 1, last + 1) if H[b] + hs[b] >= entry), -1)
        if eb < 0:
            free = s.bar + entry_bars  # the order stays live through its last bar
            continue
        # recorded as mids: the engine charges the half spread at each fill
        fill = Op[eb] if Op[eb] + hs[eb] >= entry else entry - hs[eb]

        exit_bar, exit_px, reason, intrabar = -1, math.nan, "open", False
        # break-even: the price actually paid (the ask), and the bid level that moves the
        # stop there; ``stop_kind`` names a stop exit
        paid = fill + hs[eb]
        trigger = paid + breakeven_at * (target - paid) if breakeven_at > 0 else math.inf
        stop_kind = "stop"

        if L[eb] - hs[eb] <= stop:
            exit_bar, exit_px, reason, intrabar = eb, stop + hs[eb], "stop", True
        else:
            for b in range(eb + 1, T):
                # bar b-1 reached the trigger: the stop moves to the fill from bar b on
                if stop_kind == "stop" and H[b - 1] - hs[b - 1] >= trigger and paid > stop:
                    stop, stop_kind = paid, "breakeven"
                if Op[b] - hs[b] <= stop:
                    exit_bar, exit_px, reason = b, Op[b], stop_kind
                elif Op[b] - hs[b] >= target:
                    exit_bar, exit_px, reason, intrabar = b, target + hs[b], "target", True
                elif b - eb >= max_hold:
                    exit_bar, exit_px, reason = b, Op[b], "time"
                elif L[b] - hs[b] <= stop:
                    exit_bar, exit_px, reason, intrabar = b, stop + hs[b], stop_kind, True
                elif H[b] - hs[b] >= target:
                    exit_bar, exit_px, reason, intrabar = b, target + hs[b], "target", True
                else:
                    continue
                break

        last_held = (exit_bar if intrabar else exit_bar - 1) if exit_bar >= 0 else T - 1
        pos[eb - 1:last_held] = d
        f_entry[eb] = d * fill
        if intrabar:
            f_exit[exit_bar] = d * exit_px
        trades.append(TradeInfo(
            s.bar, eb, exit_bar, d, float(d * fill),
            float(d * exit_px) if exit_bar >= 0 else math.nan, s.stop, s.target, reason))
        # An intrabar exit in bar b holds the position through b, so the next order may
        # only be placed at b+1 to keep a flat step between trades.
        free = (exit_bar + 1 if intrabar else exit_bar) if exit_bar >= 0 else T

    fills = Fills(torch.tensor(f_entry, dtype=torch.float64),
                  torch.tensor(f_exit, dtype=torch.float64))
    return SimResult(pos, fills, trades)
