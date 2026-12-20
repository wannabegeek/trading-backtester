"""Summary metrics for a backtest."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from backtester.engine.backtest import BacktestResult
from backtester.engine.trades import trade_log
from backtester.metrics.deflated import psr

# (key in summary(), label, format) in display order.
METRIC_ROWS = [
    ("total_return", "Total return", "pct"), ("annual_return", "Annual return", "pct"),
    ("annual_volatility", "Annual volatility", "pct"), ("sharpe", "Sharpe", "num"),
    ("psr", "P(Sharpe > 0)", "pct"), ("sortino", "Sortino", "num"),
    ("max_drawdown", "Max drawdown", "pct"),
    ("calmar", "Calmar", "num"), ("trades", "Trades", "int"),
    ("win_rate", "Win rate", "pct"), ("profit_factor", "Profit factor", "num"),
    ("time_in_market", "Time in market", "pct"), ("total_costs", "Total costs", "pct"),
    ("years", "Years", "num"),
]


def format_metric(v: float | None, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return {"pct": f"{v:.2%}", "num": f"{v:.2f}", "int": f"{int(v)}"}[kind]


def max_drawdown(equity: np.ndarray) -> float:
    """Largest peak-to-trough fall, as a negative fraction (e.g. -0.12)."""
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float(np.min(equity / peak - 1))


def sharpe_ratio(net: np.ndarray, periods_per_year: float) -> float:
    """Annualised Sharpe ratio of per-bar returns (zero risk-free rate)."""
    if net.size < 2:
        return float("nan")
    std = float(net.std(ddof=1))
    return float(net.mean()) / std * math.sqrt(periods_per_year) if std > 0 else float("nan")


def summary(result: BacktestResult, trades: pl.DataFrame | None = None) -> dict[str, float]:
    r = result.detach()
    net = r.net.numpy()
    ppy = r.periods_per_year
    n = net.size
    equity = np.cumprod(1 + net)
    total = float(equity[-1] - 1) if n else 0.0
    years = n / ppy if ppy else float("nan")
    ann_return = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
    std = float(net.std(ddof=1)) if n > 1 else 0.0
    downside = float(np.sqrt(np.mean(np.minimum(net, 0) ** 2))) if n else 0.0
    mean = float(net.mean()) if n else 0.0
    mdd = max_drawdown(equity)

    trades = trade_log(result) if trades is None else trades
    wins = trades.filter(pl.col("net_return") > 0)["net_return"].sum()
    losses = -trades.filter(pl.col("net_return") < 0)["net_return"].sum()

    return {
        "total_return": total,
        "annual_return": ann_return,
        "annual_volatility": std * math.sqrt(ppy),
        "sharpe": sharpe_ratio(net, ppy),
        # probability the true Sharpe is above zero, given length, skew and kurtosis
        "psr": psr(net),
        "sortino": mean / downside * math.sqrt(ppy) if downside > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": ann_return / -mdd if mdd < 0 else float("nan"),
        "trades": float(trades.height),
        "win_rate": (trades["net_return"] > 0).mean() if trades.height else float("nan"),
        "profit_factor": wins / losses if losses > 0 else float("nan"),
        "time_in_market": float(np.mean(np.abs(r.positions.numpy()) > 0)),
        "total_costs": float(r.trading_cost.sum() + r.financing.sum()),
        "years": years,
    }
