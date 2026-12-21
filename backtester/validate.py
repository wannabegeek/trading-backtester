"""Command line: walk-forward optimisation of a strategy, logged to MLflow.

    python -m backtester.validate EURUSD 4h
    python -m backtester.validate EURUSD 1h --train-years 3 --validate-years 0.5 --trials 200
    python -m backtester.validate GBPUSD 1d --strategy donchian_breakout --long-only
    python -m backtester.validate EURUSD 4h --strategy ema_crossover --space slow_max=400 \
        --space bias_corrected=true
    python -m backtester.validate EURUSD 4h --strategy macd --method gradient --restarts 10

Strategies: ema_crossover, macd, rsi_reversion, bollinger_reversion,
donchian_breakout. ``--space`` overrides a setting of the strategy's search
space (its ranges, e.g. slow_min / slow_max, and flags); an unknown setting
is an error that lists the valid ones.

``--method gradient`` tunes by gradient ascent on the soft-position Sharpe
instead of Optuna (ema_crossover and macd; see backtester.optimise.gradient).

For each fold, the search tunes the strategy on the training window and the
winner is judged, untouched, on the next window, against buy-and-hold and
random entries. Loads bars through load_bars, so the locked reserve is
never touched.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import fields

import optuna

from backtester.config import load_settings
from backtester.data import load_bars
from backtester.engine import CostModel, Market
from backtester.optimise.gradient import check_space
from backtester.optimise.runner import SearchSettings, WalkForwardResult, walk_forward
from backtester.optimise.search import SPACES, make_space
from backtester.run import format_table
from backtester.strategies.base import summarise

BARS_PER_DAY = {"1d": 1, "4h": 6, "1h": 24}


def fold_table(wf: WalkForwardResult) -> str:
    head = (f"{'fold':>4}  {'validate':<23}  {'train SR':>8}  {'deflated':>8}  {'val SR':>7}  "
            f"{'B&H SR':>7}  {'val trades':>10}  {'beats random':>12}  parameters")
    lines = [head]
    sr = lambda v: "-" if v is None or math.isnan(v) else f"{v:.2f}"  # noqa: E731
    for f in wf.folds:
        v0, v1 = (str(t.astype("datetime64[D]")) for t in f.validate_times)
        lines.append(
            f"{f.fold.index:>4}  {v0}..{v1}  {sr(f.train['sharpe']):>8}  "
            f"{f.deflation.get('deflated_sharpe', float('nan')):>8.0%}  "
            f"{sr(f.validate['sharpe']):>7}  {sr(f.buy_hold['sharpe']):>7}  "
            f"{int(f.validate['trades']):>10}  {f.random['strategy_percentile']:>12.0%}  "
            f"{summarise(f.params)}")
    return "\n".join(lines)


def _setting(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    return key.strip(), value.strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instrument")
    p.add_argument("timeframe", choices=["1h", "4h", "1d"])
    p.add_argument("--start", help="ISO datetime with timezone, e.g. 2012-01-01T00:00:00Z")
    p.add_argument("--end", help="ISO datetime with timezone; default: the reserve cutoff")
    p.add_argument("--train-years", type=float, default=4.0)
    p.add_argument("--validate-years", type=float, default=None,
                   help="default: 1, or 2 for pattern strategies on 1d")
    p.add_argument("--gap", type=int, help="gap in bars; default: the longest lookback searched")
    p.add_argument("--anchored", action="store_true", help="grow the training window")
    p.add_argument("--method", choices=["optuna", "gradient"], default="optuna",
                   help="how each training window is searched (gradient: ema_crossover, macd)")
    p.add_argument("--trials", type=int, default=100, help="Optuna trials per fold")
    p.add_argument("--restarts", type=int, default=10,
                   help="gradient: random starting points per fold")
    p.add_argument("--steps", type=int, default=60, help="gradient: Adam steps per start")
    p.add_argument("--lr", type=float, default=0.1, help="gradient: Adam learning rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-trades", type=int, default=None,
                   help="per training window; default: 10, or 5 for pattern strategies")
    p.add_argument("--random-runs", type=int, default=100)
    p.add_argument("--strategy", default="ema_crossover", choices=sorted(SPACES))
    p.add_argument("--space", type=_setting, action="append", default=[], metavar="KEY=VALUE",
                   help="override a search-space setting, e.g. slow_max=400 (repeatable)")
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--commission-bps", type=float, default=0.0)
    p.add_argument("--slippage-bps", type=float, default=0.2)
    p.add_argument("--swap-long", type=float, default=0.0, help="annual, e.g. 0.01 = 1%%")
    p.add_argument("--swap-short", type=float, default=0.0)
    p.add_argument("--experiment", default="walk_forward", help="MLflow experiment name")
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)

    overrides = dict(args.space)
    if args.long_only:
        overrides["long_only"] = "true"
    if "bars_per_day" in {f.name for f in fields(SPACES[args.strategy])}:
        overrides.setdefault("bars_per_day", str(BARS_PER_DAY[args.timeframe]))
    try:
        space = make_space(args.strategy, overrides)
        search = SearchSettings(args.method, n_trials=args.trials, restarts=args.restarts,
                                steps=args.steps, lr=args.lr)
        if args.method == "gradient":
            check_space(space)
    except (ValueError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    min_trades = space.default_min_trades if args.min_trades is None else args.min_trades
    validate_years = args.validate_years
    if validate_years is None:
        validate_years = space.daily_validate_years if args.timeframe == "1d" else 1.0

    bars = load_bars(args.instrument, args.timeframe, args.start, args.end)
    if bars.height < 3:
        print("Not enough bars. Have you run backtester.data.fetch?", file=sys.stderr)
        return 1
    market = Market.from_bars(bars)
    costs = CostModel(args.commission_bps, args.slippage_bps, args.swap_long, args.swap_short)
    print(f"{space.name} ({args.method}) on {market.instrument} {market.timeframe}: "
          f"{len(market)} bars, "
          f"{bars['timestamp'].min()} to {bars['timestamp'].max()}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        wf = walk_forward(market, space, costs, train_years=args.train_years,
                          validate_years=validate_years, gap_bars=args.gap,
                          anchored=args.anchored, seed=args.seed, search_settings=search,
                          min_trades=min_trades, random_runs=args.random_runs, log=print)
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"\n{len(wf.folds)} folds, {wf.trials_total} trials in total, gap {wf.gap_bars} bars\n")
    print(fold_table(wf))
    print("\ndeflated: probability the fold's training Sharpe beats the best of its trials "
          "by luck alone")
    print("\nOut of sample (validation windows stitched together):\n")
    print(format_table({"Walk-forward": wf.oos_summary, "Buy and hold": wf.buy_hold_oos_summary}))

    if not args.no_track:
        from backtester.tracking.mlflow_log import log_walk_forward, tracking_uri
        settings = load_settings()
        run_id = log_walk_forward(wf, settings=settings, experiment=args.experiment,
                                  extra_params={"bars_start": args.start or "none",
                                                "bars_end": args.end or "none"})
        print(f"\nLogged to MLflow run {run_id}. Browse with:\n"
              f"  mlflow ui --backend-store-uri {tracking_uri(settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
