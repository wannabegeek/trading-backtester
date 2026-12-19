"""Baselines a strategy must beat on each validation window."""

from __future__ import annotations

import numpy as np
import torch

from backtester.engine import BacktestResult, CostModel, Market, run_backtest, trade_log
from backtester.metrics import sharpe_ratio
from backtester.strategies.random_entry import random_entry_positions


def random_entry_baseline(market: Market, start: int, end: int, strategy_result: BacktestResult,
                          costs: CostModel | None = None, *, runs: int = 100,
                          seed: int = 0) -> dict[str, float]:
    """Sharpe of ``runs`` random-entry backtests over the window [start, end).

    Each run matches the strategy's trade count and holding periods in that
    window (see ``random_entry_positions``). Reports the spread of their
    Sharpe ratios and the share of runs the strategy beat.
    """
    n = strategy_result.net.shape[0]
    sub = market.window(start, start + n + 2)
    trades = trade_log(strategy_result)
    rng = np.random.default_rng(seed)
    tail = torch.zeros(2, dtype=strategy_result.net.dtype)
    sharpes = []
    for _ in range(runs):
        pos = random_entry_positions(trades, n, rng, dtype=tail.dtype)
        r = run_backtest(sub, torch.cat([pos, tail]), costs)
        sharpes.append(sharpe_ratio(r.net.numpy(), r.periods_per_year))
    s = np.array(sharpes, dtype=float)
    s = np.where(np.isnan(s), 0.0, s)  # no trades / no variance: treat as zero edge
    own = sharpe_ratio(strategy_result.net.detach().numpy(), strategy_result.periods_per_year)
    own = 0.0 if np.isnan(own) else own
    return {
        "random_runs": float(runs),
        "random_sharpe_median": float(np.median(s)),
        "random_sharpe_p05": float(np.percentile(s, 5)),
        "random_sharpe_p95": float(np.percentile(s, 95)),
        "strategy_percentile": float(np.mean(s < own)),
    }
