"""Naked Forex price-action strategies: candle and zone patterns traded with stop orders.

Each strategy finds pattern candidates (``backtester.patterns.candles``), keeps those
at a support/resistance zone (``backtester.patterns.zones``), sets a target at the next
zone beyond the entry (at least ``min_rr`` times the risk away, else ``target_r`` times
the risk), and simulates stop-order entries with stop/target/time exits
(``backtester.patterns.orders``). Every setup at bar t uses bars <= t only; its order
can fill from bar t+1. Distances are ATR multiples (Wilder, 14), so prices of any scale
give the same trades.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import ClassVar

import numpy as np
import torch

from backtester.engine.backtest import Fills
from backtester.engine.market import Market
from backtester.indicators import atr as wilder_atr
from backtester.patterns.candles import (
    Candidate,
    at_zone,
    big_belt,
    big_shadow,
    kangaroo_tail,
    last_kiss,
    wammie_moolah,
)
from backtester.patterns.orders import Setup, SimResult, simulate
from backtester.patterns.trend import trend_direction
from backtester.patterns.zones import ZoneFinder, ZoneParams
from backtester.strategies.base import IndicatorLine, Strategy

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _round(v):
    return round(v, 3) if isinstance(v, float) else v


class PatternStrategy(Strategy):
    """Base for the pattern strategies: subclasses supply ``candidates`` and
    ``pattern_params``; the rest (zones, targets, orders, charts) is shared."""

    needs_zone_check: ClassVar[bool] = True  # False: zones are part of the pattern itself

    def __init__(self, zone: ZoneParams, *, use_zones: bool = True, long_only: bool = False,
                 buffer: float = 0.1, min_rr: float = 1.0, target_r: float = 2.0,
                 max_hold: int = 20, entry_bars: int = 1, exit_scale: float = 1.0,
                 min_stop_spreads: float = 0.0, breakeven_at: float = 0.0):
        super().__init__()
        if min_rr <= 0 or target_r <= 0 or max_hold < 1 or entry_bars < 1 or buffer < 0:
            raise ValueError("need min_rr, target_r > 0, max_hold, entry_bars >= 1, buffer >= 0")
        if not exit_scale > 0 or not min_stop_spreads >= 0:
            raise ValueError("need exit_scale > 0 and min_stop_spreads >= 0")
        if not 0.0 <= breakeven_at < 1.0:
            raise ValueError("need 0 <= breakeven_at < 1")
        self.zone, self.use_zones, self.long_only = zone, bool(use_zones), bool(long_only)
        self.buffer, self.min_rr, self.target_r = float(buffer), float(min_rr), float(target_r)
        self.max_hold, self.entry_bars = int(max_hold), int(entry_bars)
        # both exits move away from (or towards) the entry by this factor, keeping the
        # reward:risk ratio; setups whose (scaled) stop is under this many spreads are skipped
        self.exit_scale, self.min_stop_spreads = float(exit_scale), float(min_stop_spreads)
        # once price gets this fraction of the way to the target, the stop moves to the fill
        self.breakeven_at = float(breakeven_at)
        # (market, setups, finder, simulation) for the last market seen, matched by identity
        self._cache: tuple[Market, list[Setup], ZoneFinder, SimResult] | None = None

    # ---- to implement --------------------------------------------------------------

    def candidates(self, o: np.ndarray, h: np.ndarray, l: np.ndarray,  # noqa: E741
                   c: np.ndarray, atr: np.ndarray, finder: ZoneFinder,
                   market: Market) -> list[Candidate]:
        raise NotImplementedError

    def pattern_params(self) -> dict[str, float | int | str]:
        return {}

    def extra_warmup(self) -> int:
        return 0

    # ---- shared ----------------------------------------------------------------

    def warmup(self) -> int:
        return self.zone.lookback + self.zone.swing + self.extra_warmup()

    @staticmethod
    def _arrays(market: Market) -> Arrays:
        with torch.no_grad():
            a = wilder_atr(market.high, market.low, market.close)
        return (market.open.numpy(), market.high.numpy(), market.low.numpy(),
                market.close.numpy(), a.numpy())

    def _compute(self, market: Market):
        if self._cache is not None and self._cache[0] is market:
            return self._cache
        o, h, lo, c, a = self._arrays(market)
        finder = ZoneFinder(h, lo, c, a, self.zone)
        w = self.warmup()
        spread = market.spread_open.numpy()  # the order fills from the next bar's open
        setups = []
        for cd in self.candidates(o, h, lo, c, a, finder, market):
            if cd.bar < w:
                continue
            if self.use_zones and self.needs_zone_check and not at_zone(finder, cd, c[cd.bar]):
                continue
            risk = abs(cd.entry - cd.stop)
            z = finder.next_beyond(cd.bar, cd.entry, cd.direction, self.min_rr * risk)
            target = z.level if z is not None else cd.entry + cd.direction * self.target_r * risk
            stop = cd.stop
            if self.exit_scale != 1.0:
                stop = cd.entry + self.exit_scale * (cd.stop - cd.entry)
                target = cd.entry + self.exit_scale * (target - cd.entry)
            if (self.min_stop_spreads > 0 and abs(cd.entry - stop)
                    < self.min_stop_spreads * spread[min(cd.bar + 1, len(spread) - 1)]):
                continue
            setups.append(Setup(cd.bar, cd.direction, cd.entry, stop, target))
        sim = simulate(o, h, lo, setups, max_hold=self.max_hold, entry_bars=self.entry_bars,
                       long_only=self.long_only, breakeven_at=self.breakeven_at,
                       half_spread=market.spread_open.numpy() / 2)
        self._cache = (market, setups, finder, sim)
        return self._cache

    def setups(self, market: Market) -> tuple[list[Setup], ZoneFinder]:
        _, setups, finder, _ = self._compute(market)
        return setups, finder

    def simulation(self, market: Market) -> SimResult:
        return self._compute(market)[3]

    def execution(self, market: Market) -> tuple[torch.Tensor, Fills]:
        sim = self.simulation(market)
        return torch.tensor(sim.positions, dtype=market.close.dtype), sim.fills

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        if soft:
            raise NotImplementedError(f"{self.name} has no soft (differentiable) positions")
        return self.execution(market)[0]

    def indicators(self, market: Market) -> dict[str, IndicatorLine]:
        _, _, finder, sim = self._compute(market)
        T = len(market)
        c = market.close.numpy()
        support, resistance = np.full(T, np.nan), np.full(T, np.nan)
        for t in range(self.zone.lookback, T):
            levels = finder.levels(t)
            below, above = levels[levels < c[t]], levels[levels > c[t]]
            if len(below):
                support[t] = below.max()
            if len(above):
                resistance[t] = above.min()
        stop, target = np.full(T, np.nan), np.full(T, np.nan)
        exits = sim.fills.exit.numpy()
        for x in sim.trades:
            if x.exit_bar < 0:
                last = T - 1
            else:  # an intrabar exit is held through its bar, an exit at the open is not
                last = x.exit_bar if not np.isnan(exits[x.exit_bar]) else x.exit_bar - 1
            stop[x.entry_bar:last + 1] = x.stop
            target[x.entry_bar:last + 1] = x.target
        t = lambda a: torch.tensor(a, dtype=market.close.dtype)  # noqa: E731
        return {"support": IndicatorLine(t(support), "zone"),
                "resistance": IndicatorLine(t(resistance), "zone"),
                "stop": IndicatorLine(t(stop), "stop", dash=True),
                "target": IndicatorLine(t(target), "target", dash=True)}

    def describe(self) -> dict[str, float | bool | str]:
        params = {**asdict(self.zone), **self.pattern_params(),
                  "use_zones": self.use_zones, "long_only": self.long_only,
                  "buffer": self.buffer, "min_rr": self.min_rr, "target_r": self.target_r,
                  "max_hold": self.max_hold, "entry_bars": self.entry_bars}
        # only when used, so runs logged before these existed describe themselves the same
        if self.exit_scale != 1.0:
            params["exit_scale"] = self.exit_scale
        if self.min_stop_spreads != 0.0:
            params["min_stop_spreads"] = self.min_stop_spreads
        if self.breakeven_at != 0.0:
            params["breakeven_at"] = self.breakeven_at
        return {k: _round(v) for k, v in params.items()}


class _ZoneDefined(PatternStrategy):
    """Patterns made of zones themselves: no zone filter to switch off."""

    needs_zone_check = False

    def __init__(self, zone: ZoneParams, **kw):
        if not kw.get("use_zones", True):
            raise ValueError(f"{self.name} is defined by zones; use_zones=False makes no sense")
        super().__init__(zone, **kw)


class KangarooTail(PatternStrategy):
    """A long tail poking beyond the last ``room`` bars into a zone; trade away from it."""

    name = "kangaroo_tail"

    def __init__(self, zone: ZoneParams, size_mult: float, room: int = 7, **kw):
        super().__init__(zone, **kw)
        self.size_mult, self.room = float(size_mult), int(room)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        return kangaroo_tail(o, h, l, c, atr, size_mult=self.size_mult, room=self.room,
                             buffer=self.buffer)

    def pattern_params(self):
        return {"size_mult": self.size_mult, "room": self.room}


class BigShadow(PatternStrategy):
    """An engulfing bar, the largest of the last ``room``, closing at its extreme."""

    name = "big_shadow"

    def __init__(self, zone: ZoneParams, room: int, **kw):
        super().__init__(zone, **kw)
        self.room = int(room)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        return big_shadow(o, h, l, c, atr, room=self.room, buffer=self.buffer)

    def pattern_params(self):
        return {"room": self.room}


class WammieMoolah(_ZoneDefined):
    """Double bottom (Wammie) or top (Moolah) at a zone, ``gap_min`` bars or more apart."""

    name = "wammie_moolah"

    def __init__(self, zone: ZoneParams, gap_min: int, **kw):
        super().__init__(zone, **kw)
        self.gap_min = int(gap_min)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        return wammie_moolah(o, h, l, c, atr, finder, gap_min=self.gap_min, buffer=self.buffer)

    def pattern_params(self):
        return {"gap_min": self.gap_min}


class LastKiss(_ZoneDefined):
    """A breakout through a zone, retested within ``kiss_bars`` bars."""

    name = "last_kiss"

    def __init__(self, zone: ZoneParams, kiss_bars: int, **kw):
        super().__init__(zone, **kw)
        self.kiss_bars = int(kiss_bars)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        return last_kiss(o, h, l, c, atr, finder, kiss_bars=self.kiss_bars, buffer=self.buffer)

    def pattern_params(self):
        return {"kiss_bars": self.kiss_bars}


class BigBelt(PatternStrategy):
    """A large bar that gaps and opens at its extreme, then runs the other way."""

    name = "big_belt"

    def __init__(self, zone: ZoneParams, size_mult: float, **kw):
        super().__init__(zone, **kw)
        self.size_mult = float(size_mult)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        return big_belt(o, h, l, c, atr, size_mult=self.size_mult, buffer=self.buffer)

    def pattern_params(self):
        return {"size_mult": self.size_mult}


TREND_KINDS = ("ema", "zlema", "htf_ema")


class TrendyKangaroo(PatternStrategy):
    """A kangaroo tail anywhere, in the direction of the trend (zones set the target).

    ``htf_bars`` is the number of bars in one higher-timeframe bar (4 for 1h, 6 for 4h,
    5 for 1d), used only for the ``htf_ema`` warm-up.
    """

    name = "trendy_kangaroo"
    needs_zone_check = False

    def __init__(self, zone: ZoneParams, trend_period: float, trend: str = "ema",
                 size_mult: float = 1.5, htf_bars: int = 6, **kw):
        super().__init__(zone, **kw)
        if trend not in TREND_KINDS:
            raise ValueError(f"unknown trend {trend!r}; choose from {', '.join(TREND_KINDS)}")
        if trend_period < 1 or htf_bars < 1:
            raise ValueError("need trend_period >= 1 and htf_bars >= 1")
        self.trend_period, self.trend = float(trend_period), trend
        self.size_mult, self.htf_bars = float(size_mult), int(htf_bars)

    def extra_warmup(self) -> int:
        bars = self.htf_bars if self.trend == "htf_ema" else 1
        return math.ceil(self.trend_period * 3 * bars)

    def candidates(self, o, h, l, c, atr, finder, market):  # noqa: E741
        trend = trend_direction(market.timestamps, c, market.timeframe, kind=self.trend,
                                period=self.trend_period)
        return [cd for cd in kangaroo_tail(o, h, l, c, atr, size_mult=self.size_mult,
                                           buffer=self.buffer)
                if trend[cd.bar] == cd.direction]

    def pattern_params(self):
        p = {"trend_period": self.trend_period, "trend": self.trend,
             "size_mult": self.size_mult}
        if self.trend == "htf_ema":
            p["htf_bars"] = self.htf_bars
        return p
