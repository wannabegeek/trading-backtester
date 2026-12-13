"""Performance metrics.

``summary`` reports on a finished backtest (NumPy). ``sharpe`` and
``sortino`` in ``backtester.metrics.differentiable`` are differentiable versions for
use as training objectives.
"""

from backtester.metrics.report import summary

__all__ = ["summary"]
