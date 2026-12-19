"""Performance metrics.

``summary`` reports on a finished backtest (NumPy). ``sharpe`` and
``sortino`` in ``backtester.metrics.differentiable`` are differentiable versions for
use as training objectives.
"""

from backtester.metrics.report import sharpe_ratio, summary

__all__ = ["sharpe_ratio", "summary"]
