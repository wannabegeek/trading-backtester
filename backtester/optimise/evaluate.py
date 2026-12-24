"""Backtest a strategy over one window of a longer market."""

from __future__ import annotations

import torch

from backtester.engine import BacktestResult, CostModel, Market, run_backtest
from backtester.strategies import Strategy


def backtest_window(strategy: Strategy, market: Market, start: int, end: int,
                    costs: CostModel | None = None, *, soft: bool = False) -> BacktestResult:
    """Backtest of the decisions made at bars [start, end): hard positions, or
    with ``soft=True`` soft ones with gradients kept (for training).

    Indicators warm up on the bars before ``start`` (as they would in live
    trading, where that history is known), so the window is live from its
    first bar instead of sitting flat through the warm-up. Only the window's
    own decisions are scored. Each decision is filled at the next bar's open
    and held to the open after, so the window reads opens up to bar end+1;
    near the end of the data the last decisions are dropped.
    """
    if not 0 <= start < end <= len(market):
        raise ValueError(f"bad window [{start}, {end}) for {len(market)} bars")
    lo = max(0, start - strategy.warmup())
    hi = min(len(market), end + 2)
    if soft:
        pos = strategy.positions(market.window(lo, hi), soft=True)
        fills = None
    else:
        with torch.no_grad():
            pos, fills = strategy.execution(market.window(lo, hi))
    if fills is not None:
        fills = fills.window(start - lo, hi - lo)
    return run_backtest(market.window(start, hi), pos[start - lo:], costs, fills)
