"""Command line: backtest EMA crossover on stored data, against buy-and-hold.

    python -m backtester.run EURUSD 4h --fast 12 --slow 26
    python -m backtester.run EURUSD 1d --fast 20 --slow 50 --bias-corrected --long-only

Loads bars through load_bars, so the locked reserve is never touched.
"""

from __future__ import annotations

import argparse
import math
import sys

from backtester.data import load_bars
from backtester.engine import CostModel, Market, run_backtest, trade_log
from backtester.metrics import summary
from backtester.strategies import BuyAndHold, EMACrossover

_ROWS = [
    ("total_return", "Total return", "pct"), ("annual_return", "Annual return", "pct"),
    ("annual_volatility", "Annual volatility", "pct"), ("sharpe", "Sharpe", "num"),
    ("sortino", "Sortino", "num"), ("max_drawdown", "Max drawdown", "pct"),
    ("calmar", "Calmar", "num"), ("trades", "Trades", "int"),
    ("win_rate", "Win rate", "pct"), ("profit_factor", "Profit factor", "num"),
    ("time_in_market", "Time in market", "pct"), ("total_costs", "Total costs", "pct"),
    ("years", "Years", "num"),
]


def _fmt(v: float, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return {"pct": f"{v:.2%}", "num": f"{v:.2f}", "int": f"{int(v)}"}[kind]


def format_table(columns: dict[str, dict[str, float]]) -> str:
    names = list(columns)
    width = max(len(label) for _, label, _ in _ROWS)
    lines = [" " * width + "".join(f"{n:>16}" for n in names)]
    for key, label, kind in _ROWS:
        lines.append(f"{label:<{width}}" + "".join(f"{_fmt(columns[n][key], kind):>16}"
                                                   for n in names))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instrument")
    p.add_argument("timeframe", choices=["1h", "4h", "1d"])
    p.add_argument("--fast", type=float, default=12)
    p.add_argument("--slow", type=float, default=26)
    p.add_argument("--bias-corrected", action="store_true")
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--start", help="ISO datetime with timezone, e.g. 2015-01-01T00:00:00Z")
    p.add_argument("--end", help="ISO datetime with timezone; default: the reserve cutoff")
    p.add_argument("--commission-bps", type=float, default=0.0)
    p.add_argument("--slippage-bps", type=float, default=0.2)
    p.add_argument("--swap-long", type=float, default=0.0, help="annual, e.g. 0.01 = 1%%")
    p.add_argument("--swap-short", type=float, default=0.0)
    p.add_argument("--trades", type=int, default=0, help="print the last N trades")
    args = p.parse_args(argv)

    bars = load_bars(args.instrument, args.timeframe, args.start, args.end)
    if bars.height < 3:
        print("Not enough bars. Have you run backtester.data.fetch?", file=sys.stderr)
        return 1
    market = Market.from_bars(bars)
    costs = CostModel(args.commission_bps, args.slippage_bps, args.swap_long, args.swap_short)

    strategy = EMACrossover(args.fast, args.slow, bias_corrected=args.bias_corrected,
                            long_only=args.long_only)
    result = run_backtest(market, strategy.positions(market), costs)
    trades = trade_log(result)
    baseline = run_backtest(market, BuyAndHold().positions(market), costs)

    print(f"{market.instrument} {market.timeframe}: {len(market)} bars, "
          f"{bars['timestamp'].min()} to {bars['timestamp'].max()}")
    print(f"Strategy: {strategy.describe()}\n")
    print(format_table({"EMA crossover": summary(result, trades),
                        "Buy and hold": summary(baseline)}))
    if args.trades:
        print()
        print(trades.tail(args.trades))
    return 0


if __name__ == "__main__":
    sys.exit(main())
