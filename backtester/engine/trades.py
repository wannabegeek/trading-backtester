"""Turn a hard-position backtest into a trade log."""

from __future__ import annotations

import numpy as np
import polars as pl

from backtester.engine.backtest import BacktestResult

TRADE_SCHEMA = {
    "direction": pl.String, "size": pl.Float64,
    "entry_time": pl.Datetime("us", "UTC"), "exit_time": pl.Datetime("us", "UTC"),
    "entry_price": pl.Float64, "exit_price": pl.Float64, "bars": pl.Int64,
    "gross_return": pl.Float64, "costs": pl.Float64, "net_return": pl.Float64,
}


def trade_log(result: BacktestResult) -> pl.DataFrame:
    """One row per run of constant non-zero position.

    Returns are compounded over the trade's bars; costs include the entry
    cost, the exit cost (charged on the bar after the trade, where the
    position changes) and financing. A trade still open at the end has no
    exit cost.
    """
    r = result.detach()
    p = r.positions.numpy()
    gross = r.gross.numpy()
    trading, fin = r.trading_cost.numpy(), r.financing.numpy()
    prices, times = r.entry_prices.numpy(), r.entry_times
    exits = None if r.exit_prices is None else r.exit_prices.numpy()
    if np.isnan(p).any():
        raise ValueError("positions contain NaN")
    rows = []
    n = len(p)
    i = 0
    while i < n:
        if p[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and p[j + 1] == p[i]:
            j += 1
        seg = slice(i, j + 1)
        # Exit cost is charged at j+1 when the position changes; if the next
        # position is another non-zero (a flip) split that cost in half.
        exit_cost = 0.0
        if j + 1 < n:
            exit_cost = trading[j + 1] * (0.5 if p[j + 1] != 0 else 1.0)
        entry_cost = trading[i] * (0.5 if i > 0 and p[i - 1] != 0 else 1.0)
        costs = entry_cost + exit_cost + fin[seg].sum()
        net_ret = float(np.prod(1 + gross[seg]) - 1 - costs)
        exit_idx = min(j + 1, n - 1)
        rows.append({
            "direction": "long" if p[i] > 0 else "short",
            "size": float(abs(p[i])),
            "entry_time": times[i], "exit_time": times[exit_idx],
            "entry_price": float(prices[i]),
            "exit_price": (float("nan") if j + 1 >= n
                           else float(prices[j + 1] if exits is None else exits[j])),
            "bars": j - i + 1,
            "gross_return": float(np.prod(1 + gross[seg]) - 1),
            "costs": float(costs), "net_return": net_ret,
        })
        i = j + 1
    df = pl.DataFrame(rows, schema={k: v if k not in ("entry_time", "exit_time")
                                    else pl.Datetime("us") for k, v in TRADE_SCHEMA.items()})
    return df.with_columns(pl.col("entry_time", "exit_time").dt.replace_time_zone("UTC"))
