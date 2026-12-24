"""Command line: the pooled out-of-sample summary of each pattern across pairs.

    python -m backtester.pooled                                  # every strategy / timeframe
    python -m backtester.pooled --strategy kangaroo_tail --timeframe 4h   # plus per pair

The latest run of each pair is combined into an equal-weight portfolio; see
``backtester.dashboard.pooled``.
"""

from __future__ import annotations

import argparse
import sys

import polars as pl

from backtester.config import load_settings
from backtester.dashboard.pooled import latest_per_pair, pair_table, pooled_table
from backtester.tracking.runs import list_runs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy")
    p.add_argument("--timeframe")
    args = p.parse_args(argv)
    runs = list_runs(load_settings())
    table = pooled_table(runs)
    if table.is_empty():
        print("No walk-forward runs logged yet.")
        return 0
    shown = table
    if args.strategy:
        shown = shown.filter(pl.col("Strategy") == args.strategy)
    if args.timeframe:
        shown = shown.filter(pl.col("Timeframe") == args.timeframe)
    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=80):
        print(shown.drop("Params"))
        if args.strategy and args.timeframe:
            for key, pair_runs in latest_per_pair(runs).items():
                if key[0] == args.strategy and key[2] == args.timeframe:
                    print(f"\n{key[1]} · {key[3]}")
                    print(pair_table(pair_runs).drop("run_id"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
