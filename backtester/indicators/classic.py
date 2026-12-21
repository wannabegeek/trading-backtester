"""Classic indicators: SMA, Bollinger Bands, RSI, MACD, ATR, Donchian channels.

All take and return 1-D PyTorch tensors of the same length as the input.

* Rolling-window indicators (SMA, rolling standard deviation, Bollinger,
  Donchian) use whole-bar windows and are computed with Polars; they are
  not differentiable in the window length. The first ``window - 1`` values
  use the bars available so far (a shorter window), so there are no NaNs;
  strategies stay flat through their warm-up anyway.
* Smoothed indicators (RSI, MACD, ATR) are built on the EMA filter, so they
  are differentiable in prices and in their smoothing factors, and accept a
  fractional period.

Definitions match the usual pandas recipes (checked in the tests):

* RSI (Wilder): average gain and loss smoothed with alpha = 1/period,
  seeded with the first change (``ewm(alpha=1/n, adjust=False)``);
  RSI = 100 - 100 / (1 + gain / loss).
* MACD: EMA(fast) - EMA(slow); signal = EMA(macd, signal period);
  histogram = macd - signal.
* ATR (Wilder): true range smoothed with alpha = 1/period.
"""

from __future__ import annotations

import polars as pl
import torch

from backtester.indicators.ema import ema, period_to_alpha


def _rolling(x: torch.Tensor, window: int, how: str) -> torch.Tensor:
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    if window < 1:
        raise ValueError("window must be >= 1")
    s = pl.Series(x.detach().cpu().numpy())
    out = getattr(s, f"rolling_{how}")(window_size=int(window), min_samples=1)
    if how == "std":
        out = out.fill_null(0.0)  # a one-bar window has no spread
    return torch.tensor(out.to_numpy(), dtype=x.dtype, device=x.device)


def sma(x: torch.Tensor, window: int) -> torch.Tensor:
    """Simple moving average of the last ``window`` bars."""
    return _rolling(x, window, "mean")


def rolling_std(x: torch.Tensor, window: int) -> torch.Tensor:
    """Sample standard deviation (ddof=1) of the last ``window`` bars."""
    return _rolling(x, window, "std")


def rolling_max(x: torch.Tensor, window: int) -> torch.Tensor:
    return _rolling(x, window, "max")


def rolling_min(x: torch.Tensor, window: int) -> torch.Tensor:
    return _rolling(x, window, "min")


def bollinger(close: torch.Tensor, window: int,
              width: float = 2.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(lower, middle, upper): SMA plus and minus ``width`` rolling standard deviations."""
    mid = sma(close, window)
    sd = rolling_std(close, window)
    return mid - width * sd, mid, mid + width * sd


def donchian(high: torch.Tensor, low: torch.Tensor,
             window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(lower, upper): lowest low and highest high of the last ``window`` bars,
    including the current one. Shift by one bar for a breakout rule."""
    return rolling_min(low, window), rolling_max(high, window)


def wilder(x: torch.Tensor, period: float | torch.Tensor) -> torch.Tensor:
    """Wilder's smoothing: an EMA with alpha = 1/period."""
    alpha = 1.0 / period
    return ema(x, alpha)


def rsi(close: torch.Tensor, period: float | torch.Tensor = 14.0) -> torch.Tensor:
    """Relative strength index, 0 to 100 (Wilder smoothing)."""
    change = torch.diff(close, prepend=close[:1])
    gain = change.clamp(min=0)
    loss = (-change).clamp(min=0)
    avg_gain, avg_loss = wilder(gain, period), wilder(loss, period)
    # 100 * g / (g + l) is the same as 100 - 100 / (1 + g / l), without dividing by 0
    total = avg_gain + avg_loss
    return torch.where(total > 0, 100 * avg_gain / total.clamp(min=1e-300),
                       torch.full_like(total, 50.0))


def macd(close: torch.Tensor, fast: float = 12.0, slow: float = 26.0,
         signal: float = 9.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(macd, signal, histogram), with the EMAs on the usual span convention."""
    line = ema(close, period_to_alpha(fast)) - ema(close, period_to_alpha(slow))
    sig = ema(line, period_to_alpha(signal))
    return line, sig, line - sig


def true_range(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor) -> torch.Tensor:
    """max(high - low, |high - previous close|, |low - previous close|); the
    first bar uses its own range."""
    prev = torch.cat([close[:1], close[:-1]])
    return torch.maximum(high - low, torch.maximum((high - prev).abs(), (low - prev).abs()))


def atr(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor,
        period: float = 14.0) -> torch.Tensor:
    """Average true range (Wilder smoothing)."""
    return wilder(true_range(high, low, close), period)
