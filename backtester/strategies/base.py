"""Strategy interface.

A strategy is a ``torch.nn.Module`` whose tunable values are parameters, so
the same object can be optimised by gradient (PyTorch) or by search (Optuna
sets the parameters directly). ``positions`` returns one target position
in [-1, +1] per bar, decided from information up to and including that
bar's close; the engine fills it at the next bar's open.

* ``soft=True``: smooth positions for gradient training.
* ``soft=False``: hard positions (-1, 0, +1) for evaluation.
"""

from __future__ import annotations

import torch
from torch import nn

from backtester.engine.market import Market


class Strategy(nn.Module):
    name: str = "strategy"

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def warmup(self) -> int:
        """Bars of history the strategy needs before its first live position."""
        return 0

    def describe(self) -> dict[str, float | bool | str]:
        """Human-readable parameter values, for logs and reports."""
        return {}


class BuyAndHold(Strategy):
    """Baseline: long from the first bar to the last."""

    name = "buy_and_hold"

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        return torch.ones(len(market), dtype=market.close.dtype)
