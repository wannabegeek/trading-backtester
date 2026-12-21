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

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from backtester.engine.backtest import Fills
from backtester.engine.market import Market


@dataclass
class IndicatorLine:
    """An indicator series for charts, one value per bar.

    ``panel=False`` draws it over the price; ``panel=True`` in a panel below.
    Lines sharing a ``group`` share a colour (e.g. a band's upper and lower edge).
    """

    values: torch.Tensor
    group: str
    panel: bool = False
    dash: bool = False


def latch(on: np.ndarray, off: np.ndarray) -> np.ndarray:
    """True from each ``on`` bar up to (not including) the next ``off`` bar.

    ``on`` wins when both fire on the same bar.
    """
    idx = np.where(on | off, np.arange(on.size), -1)
    last = np.maximum.accumulate(idx)
    return np.where(last >= 0, on[np.clip(last, 0, None)], False)


def hold_positions(long_entry: np.ndarray, long_exit: np.ndarray, short_entry: np.ndarray,
                   short_exit: np.ndarray, long_only: bool = False) -> np.ndarray:
    """Positions (-1, 0, +1) from entry and exit rules, holding between them.

    An entry on one side also closes the other side, so the two never overlap;
    bars where both sides signal an entry are ignored. With ``long_only`` a
    short entry still closes a long, but no short is opened.
    """
    both = long_entry & short_entry
    le, se = long_entry & ~both, short_entry & ~both
    long = latch(le, long_exit | se)  # long only: a short signal still closes the long
    if long_only:
        return long.astype(float)
    short = latch(se, short_exit | le)
    return long.astype(float) - short.astype(float)


class Strategy(nn.Module):
    name: str = "strategy"

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def execution(self, market: Market) -> tuple[torch.Tensor, Fills | None]:
        """Hard positions plus optional intrabar fill prices, for evaluation."""
        return self.positions(market, soft=False), None

    def warmup(self) -> int:
        """Bars of history the strategy needs before its first live position."""
        return 0

    def describe(self) -> dict[str, float | bool | str]:
        """Human-readable parameter values, for logs and reports."""
        return {}

    def indicators(self, market: Market) -> dict[str, IndicatorLine]:
        """The series the strategy trades on, for charts (computed on ``market``)."""
        return {}

    def panel_levels(self) -> list[float]:
        """Reference levels for the indicator panel (e.g. RSI thresholds)."""
        return []


def summarise(params: dict[str, float | bool | str]) -> str:
    """Parameters as short text, e.g. 'fast 12.0, slow 26.0' (flags left out)."""
    return ", ".join(f"{k.replace('_period', '').replace('_', ' ')} {v:.4g}"
                     for k, v in params.items()
                     if isinstance(v, int | float) and not isinstance(v, bool))


class BuyAndHold(Strategy):
    """Baseline: long from the first bar to the last."""

    name = "buy_and_hold"

    def positions(self, market: Market, soft: bool = False) -> torch.Tensor:
        return torch.ones(len(market), dtype=market.close.dtype)
