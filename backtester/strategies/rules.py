"""Rule-based strategies: mean reversion (RSI, Bollinger), breakout (Donchian), MACD.

RSI, Bollinger and Donchian hold a position from an entry rule until an exit
rule fires (see ``hold_positions``); MACD, like EMA crossover, is always in
the market on the side of its histogram. Every rule uses information up to
and including bar t's close; the engine fills at the next open.

Only hard positions are implemented for the rule strategies: their entries
and exits are thresholds on a state that carries over between bars, which
has no useful gradient. MACD has a soft version for gradient training.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from backtester.engine.market import Market
from backtester.indicators import bollinger, donchian, macd, rsi
from backtester.strategies.base import IndicatorLine, Strategy, hold_positions


class _RuleStrategy(Strategy):
    long_only: bool = False

    def rules(self, market: Market) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(long entry, long exit, short entry, short exit), one bool per bar."""
        raise NotImplementedError

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        if soft:
            raise NotImplementedError(f"{self.name} has no soft (differentiable) positions")
        le, lx, se, sx = self.rules(market)
        # no entries during the warm-up, so nothing opened then carries past it
        w = self.warmup()
        le, se = le.copy(), se.copy()
        le[:w] = se[:w] = False
        pos = hold_positions(le, lx, se, sx, long_only=self.long_only)
        return torch.tensor(pos, dtype=market.close.dtype)


Period = float | torch.Tensor


def _float(v: Period) -> float:
    return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)


def _prev(x: torch.Tensor, fill: float) -> np.ndarray:
    """x shifted one bar later (x_{t-1} at t), ``fill`` at t=0."""
    a = x.detach().numpy()
    return np.concatenate([[fill], a[:-1]])


class RSIReversion(_RuleStrategy):
    """Fade extremes: long when RSI < 50 - band, short when RSI > 50 + band,
    out when RSI gets back to 50."""

    name = "rsi_reversion"

    def __init__(self, period: float = 14.0, band: float = 20.0, *, long_only: bool = False,
                 warmup_factor: float = 5.0):
        super().__init__()
        if period < 1 or not 0 < band < 50:
            raise ValueError("need period >= 1 and 0 < band < 50")
        self.period, self.band = float(period), float(band)
        self.long_only, self.warmup_factor = long_only, warmup_factor

    def warmup(self) -> int:
        return math.ceil(self.warmup_factor * self.period)

    def _rsi(self, market: Market) -> torch.Tensor:
        with torch.no_grad():
            return rsi(market.close, self.period)

    def rules(self, market):
        r = self._rsi(market).numpy()
        return r < 50 - self.band, r >= 50, r > 50 + self.band, r <= 50

    def indicators(self, market):
        return {"RSI": IndicatorLine(self._rsi(market), "rsi", panel=True)}

    def panel_levels(self):
        return [50 - self.band, 50.0, 50 + self.band]

    def describe(self):
        return {"period": round(self.period, 3), "band": round(self.band, 3),
                "long_only": self.long_only}


class BollingerReversion(_RuleStrategy):
    """Fade moves outside the bands: long below the lower band, short above the
    upper, out when price gets back to the middle (the SMA)."""

    name = "bollinger_reversion"

    def __init__(self, window: int = 20, width: float = 2.0, *, long_only: bool = False):
        super().__init__()
        if window < 2 or width <= 0:
            raise ValueError("need window >= 2 and width > 0")
        self.window, self.width, self.long_only = int(window), float(width), long_only

    def warmup(self) -> int:
        return self.window

    def _bands(self, market):
        with torch.no_grad():
            return bollinger(market.close, self.window, self.width)

    def rules(self, market):
        lo, mid, hi = (b.numpy() for b in self._bands(market))
        c = market.close.numpy()
        return c < lo, c >= mid, c > hi, c <= mid

    def indicators(self, market):
        lo, mid, hi = self._bands(market)
        return {"upper band": IndicatorLine(hi, "band", dash=True),
                "middle": IndicatorLine(mid, "middle"),
                "lower band": IndicatorLine(lo, "band", dash=True)}

    def describe(self):
        return {"window": self.window, "width": round(self.width, 3),
                "long_only": self.long_only}


class DonchianBreakout(_RuleStrategy):
    """Trend following (as the Turtles did): long when the close breaks above the
    highest high of the previous ``entry`` bars, short below the lowest low; a
    long is closed when the close falls below the lowest low of the previous
    ``exit`` bars (exit <= entry), and a short mirrors that."""

    name = "donchian_breakout"

    def __init__(self, entry: int = 55, exit: int = 20, *, long_only: bool = False):
        super().__init__()
        if not 2 <= exit <= entry:
            raise ValueError("need 2 <= exit <= entry")
        self.entry, self.exit, self.long_only = int(entry), int(exit), long_only

    def warmup(self) -> int:
        return self.entry

    def _channels(self, market):
        with torch.no_grad():
            return (donchian(market.high, market.low, self.entry),
                    donchian(market.high, market.low, self.exit))

    def rules(self, market):
        (lo_n, hi_n), (lo_m, hi_m) = self._channels(market)
        c = market.close.numpy()
        hi_n, lo_n = _prev(hi_n, np.inf), _prev(lo_n, -np.inf)
        hi_m, lo_m = _prev(hi_m, np.inf), _prev(lo_m, -np.inf)
        return c > hi_n, c < lo_m, c < lo_n, c > hi_m

    def indicators(self, market):
        (lo_n, hi_n), (lo_m, hi_m) = self._channels(market)
        shift = lambda x: torch.tensor(_prev(x, float("nan")), dtype=x.dtype)  # noqa: E731
        return {"entry high": IndicatorLine(shift(hi_n), "entry"),
                "entry low": IndicatorLine(shift(lo_n), "entry"),
                "exit high": IndicatorLine(shift(hi_m), "exit", dash=True),
                "exit low": IndicatorLine(shift(lo_m), "exit", dash=True)}

    def describe(self):
        return {"entry": self.entry, "exit": self.exit, "long_only": self.long_only}


class MACDCrossover(Strategy):
    """Long when the MACD line is above its signal line, short when below."""

    name = "macd"

    def __init__(self, fast: Period = 12.0, slow: Period = 26.0, signal: Period = 9.0, *,
                 long_only: bool = False, sharpness: float = 20000.0,
                 warmup_factor: float = 3.0):
        super().__init__()
        if not 1 <= _float(fast) < _float(slow) or _float(signal) < 1:
            raise ValueError("need 1 <= fast < slow and signal >= 1")
        # floats, or tensors carrying a gradient (see the gradient search)
        self._periods = tuple(p if isinstance(p, torch.Tensor) and p.requires_grad else float(p)
                              for p in (fast, slow, signal))
        self.long_only, self.sharpness, self.warmup_factor = long_only, sharpness, warmup_factor

    @property
    def fast(self) -> float:
        return _float(self._periods[0])

    @property
    def slow(self) -> float:
        return _float(self._periods[1])

    @property
    def signal(self) -> float:
        return _float(self._periods[2])

    def warmup(self) -> int:
        return math.ceil(self.warmup_factor * (self.slow + self.signal))

    def _macd(self, market):
        return macd(market.close, *self._periods)

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        hist = self._macd(market)[2] / market.close
        if soft:
            k = self.sharpness
            pos = torch.sigmoid(k * hist) if self.long_only else torch.tanh(k * hist)
        else:
            hist = hist.detach()
            pos = (hist > 0).to(hist.dtype) if self.long_only else torch.sign(hist)
        live = torch.arange(len(market)) >= self.warmup()
        return pos * live.to(pos.dtype)

    def indicators(self, market):
        with torch.no_grad():
            line, sig, _ = self._macd(market)
        return {"MACD": IndicatorLine(line, "macd", panel=True),
                "signal": IndicatorLine(sig, "signal", panel=True, dash=True)}

    def panel_levels(self):
        return [0.0]

    def describe(self):
        return {"fast_period": round(self.fast, 3), "slow_period": round(self.slow, 3),
                "signal_period": round(self.signal, 3), "long_only": self.long_only}
