"""EMA crossover: long when the fast average is above the slow one.

Parameters are the two smoothing factors, stored as logits so an optimiser
can move them freely while alpha stays in (0, 1). Either the classic EMA or
the bias-corrected EMA can be used.

Signal: s_t = (fast_t - slow_t) / close_t, a dimensionless gap.

* hard: +1 if s_t > 0, else -1 (or 0 when long-only)
* soft: tanh(sharpness * s_t) (or sigmoid when long-only)

The first ``warmup`` bars are flat, where warmup = warmup_factor x the slow
period, so the averages have settled before any trade.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from backtester.engine.market import Market
from backtester.indicators import (
    alpha_from_logit,
    alpha_to_period,
    bias_corrected_ema,
    ema,
    logit_from_period,
)
from backtester.strategies.base import IndicatorLine, Strategy


class EMACrossover(Strategy):
    name = "ema_crossover"

    def __init__(self, fast_period: float = 12.0, slow_period: float = 26.0, *,
                 bias_corrected: bool = False, long_only: bool = False,
                 sharpness: float = 2000.0, warmup_factor: float = 3.0):
        super().__init__()
        if fast_period >= slow_period:
            raise ValueError("fast_period must be shorter than slow_period")
        self.fast_logit = nn.Parameter(logit_from_period(fast_period))
        self.slow_logit = nn.Parameter(logit_from_period(slow_period))
        self.bias_corrected = bias_corrected
        self.long_only = long_only
        self.sharpness = sharpness
        self.warmup_factor = warmup_factor

    @property
    def fast_alpha(self) -> torch.Tensor:
        return alpha_from_logit(self.fast_logit)

    @property
    def slow_alpha(self) -> torch.Tensor:
        return alpha_from_logit(self.slow_logit)

    def warmup(self) -> int:
        slow = max(alpha_to_period(self.fast_alpha), alpha_to_period(self.slow_alpha))
        return math.ceil(self.warmup_factor * slow)

    def signal(self, market: Market) -> torch.Tensor:
        avg = bias_corrected_ema if self.bias_corrected else ema
        close = market.close
        fast = avg(close, self.fast_alpha.to(close.dtype))
        slow = avg(close, self.slow_alpha.to(close.dtype))
        return (fast - slow) / close

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        s = self.signal(market)
        if soft:
            k = self.sharpness
            pos = torch.sigmoid(k * s) if self.long_only else torch.tanh(k * s)
        else:
            s = s.detach()
            pos = (s > 0).to(s.dtype) if self.long_only else torch.sign(s)
        live = torch.arange(len(market)) >= self.warmup()
        return pos * live.to(pos.dtype)

    def indicators(self, market: Market) -> dict[str, IndicatorLine]:
        avg = bias_corrected_ema if self.bias_corrected else ema
        close = market.close
        with torch.no_grad():
            fast = avg(close, self.fast_alpha.to(close.dtype))
            slow = avg(close, self.slow_alpha.to(close.dtype))
        return {"fast EMA": IndicatorLine(fast, "fast"), "slow EMA": IndicatorLine(slow, "slow")}

    def describe(self) -> dict[str, float | bool | str]:
        return {
            "fast_period": round(alpha_to_period(self.fast_alpha), 3),
            "slow_period": round(alpha_to_period(self.slow_alpha), 3),
            "bias_corrected": self.bias_corrected,
            "long_only": self.long_only,
        }
