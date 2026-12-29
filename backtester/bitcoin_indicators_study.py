"""Command line: do the five indicator strategies beat simply holding bitcoin?

    python -m backtester.bitcoin_indicators_study              # judge and log to MLflow
    python -m backtester.bitcoin_indicators_study --no-track   # judge only

Ten tries, five strategies on daily and 4-hour bars, judged against a pass mark
set before any result was seen. There are deliberately no other options.
Design: docs/superpowers/specs/2026-12-28-bitcoin-indicators-design.md
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna
import polars as pl

from backtester.bitcoin_indicators import (
    COST,
    SEEDS,
    STRATEGIES,
    TIMEFRAMES,
    TRIALS,
    YEARS,
    Chosen,
    replay,
    tune,
)
from backtester.bitcoin_trend import TrendRun
from backtester.bitcoin_trend_study import Verdict, judge, sharpe, total, worst_fall, year_table
from backtester.config import Settings, load_settings
from backtester.data.crypto import crypto_market, load_crypto
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)

EXPERIMENT = "bitcoin_indicators_study"
SETTINGS_FILE = "indicator_settings.json"
MIN_CONFIDENCE = 0.995              # 5% shared between these ten and the 200-day rule
ETHER_FROM = {"1d": 2020, "4h": 2018}   # when even the slowest settings have enough history
WORKERS = 8


@dataclass
class Try:
    strategy: str
    timeframe: str
    chosen: Chosen
    btc: TrendRun
    seeds: list[TrendRun]
    double: TrendRun
    free: TrendRun
    eth: TrendRun
    verdict: Verdict


def _rows(strategy: str, timeframe: str, chosen: Chosen) -> list[dict]:
    return [{"strategy": strategy, "timeframe": timeframe, "seed": k, "year": y, "params": p}
            for (k, y), p in chosen.items()]


def log_try(t: Try, settings: Settings) -> str:
    """Log one try to the study's own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    created = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                                run_name=f"{t.strategy}_{t.timeframe}", tags=git_state())
    run_id, now = created.info.run_id, int(time.time() * 1000)
    metrics = {"confidence": t.verdict.confidence, "trades": t.btc.trades,
               "time_held": float(t.btc.held.mean()), "sharpe_no_costs": sharpe(t.free.rule),
               "total": total(t.btc.rule), "hold_total": total(t.btc.hold)}
    for name, (rule, hold) in t.verdict.figures.items():
        key = name.lower().replace(",", "").replace(" ", "_")
        metrics |= {key: rule, f"{key}_hold": hold}
    client.log_batch(run_id, params=_params({
        "strategy": t.strategy, "timeframe": t.timeframe, "cost": COST, "seeds": SEEDS,
        "trials": TRIALS, "start": t.btc.dates[0], "end": t.btc.dates[-1],
        "ether_start": t.eth.dates[0], "passed": t.verdict.passed,
        **{f"line_{k}": v for k, v in t.verdict.lines.items()},
    }), metrics=_metrics("", metrics, now))
    with tempfile.TemporaryDirectory() as tmp:
        csv, chosen = Path(tmp) / "daily_returns.csv", Path(tmp) / "settings.json"
        pl.DataFrame({"date": t.btc.dates, "rule": t.btc.rule, "hold": t.btc.hold,
                      "held": t.btc.held}).write_csv(csv)
        chosen.write_text(json.dumps(_rows(t.strategy, t.timeframe, t.chosen)))
        for path in (csv, chosen):
            client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def _verdict_row(t: Try) -> dict:
    row: dict = {"strategy": t.strategy, "bars": t.timeframe}
    for name, (rule, _) in t.verdict.figures.items():
        row[name] = rule
    return row | {"confidence": t.verdict.confidence,
                  "missed": ", ".join(k for k, ok in t.verdict.lines.items() if not ok) or "none"}


def _hold_row(t: Try) -> dict:
    return ({"strategy": "holding", "bars": t.timeframe}
            | {name: hold for name, (_, hold) in t.verdict.figures.items()}
            | {"confidence": None, "missed": ""})


def _info_row(t: Try) -> dict:
    each = np.nan_to_num([sharpe(r.rule) for r in t.seeds])
    return {"strategy": t.strategy, "bars": t.timeframe,
            "sharpe before costs": sharpe(t.free.rule), "total_x": 1 + total(t.btc.rule),
            "hold_total_x": 1 + total(t.btc.hold), "time_held": float(t.btc.held.mean()),
            "buys and sells": t.btc.trades, "lowest seed": each.min(),
            "median seed": np.median(each),
            "highest seed": each.max(), "ether fall": worst_fall(t.eth.rule),
            "failed searches": f"{sum(p is None for p in t.chosen.values())} of {len(t.chosen)}"}


def _settings_table(tries: list[Try]) -> pl.DataFrame:
    """The middle setting across seeds, and the range, for each year."""
    rows = []
    for t in tries:
        for year in YEARS:
            found = [p for (_, y), p in t.chosen.items() if y == year and p]
            text = [f"{k} {np.median(v):.3g} ({min(v):.3g} to {max(v):.3g})"
                    for k in (found[0] if found else ()) for v in [[p[k] for p in found]]]
            rows.append({"strategy": t.strategy, "bars": t.timeframe,
                         "traded": f"Jul {year} to Jun {year + 1}",
                         "settings": ", ".join(text) or "cash"})
    return pl.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    bars, ether = load_crypto("BTCUSD", settings), load_crypto("ETHUSD", settings)
    tries = []
    for timeframe in TIMEFRAMES:
        btc = crypto_market(bars, "BTCUSD", timeframe)
        eth = crypto_market(ether, "ETHUSD", timeframe)
        for strategy in STRATEGIES:
            chosen = tune(btc, strategy, seeds=SEEDS, trials=TRIALS, workers=WORKERS)
            run, seeds = replay(btc, strategy, chosen)
            double = replay(btc, strategy, chosen, cost=2 * COST)[0]
            free = replay(btc, strategy, chosen, cost=0.0)[0]
            other = replay(eth, strategy, chosen,
                           years=range(ETHER_FROM[timeframe], YEARS[-1] + 1))[0]
            tries.append(Try(strategy, timeframe, chosen, run, seeds, double, free, other,
                             judge(run, double, other, MIN_CONFIDENCE)))
            print(f"tuned {strategy} {timeframe}", file=sys.stderr)

    path = Path(settings.data_root) / "crypto" / SETTINGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r for t in tries
                                for r in _rows(t.strategy, t.timeframe, t.chosen)]))

    first = tries[0].btc.dates
    print(f"bitcoin {first[0]} to {first[-1]}, after costs")
    print("ether judged from", ", ".join(
        f"{t.eth.dates[0]} on {t.timeframe} bars" for t in tries[::len(STRATEGIES)]))
    print(f"needs {MIN_CONFIDENCE:.1%} confidence and at most two thirds of holding's worst fall")
    with pl.Config(tbl_rows=200, tbl_cols=-1, tbl_width_chars=300, float_precision=3,
                   fmt_str_lengths=120, tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True):
        rows = []
        for tf in TIMEFRAMES:
            same = [t for t in tries if t.timeframe == tf]
            rows += [_hold_row(same[0]), *map(_verdict_row, same)]
        print(pl.DataFrame(rows))
        print(f"{sum(t.verdict.passed for t in tries)} of {len(tries)} pass")
        print("\nInformation only")
        print(pl.DataFrame([_info_row(t) for t in tries]))
        years = year_table(tries[0].btc).select("year", holding="hold_pct")
        for t in tries:
            years = years.with_columns(
                year_table(t.btc)["rule_pct"].alias(f"{t.strategy} {t.timeframe}"))
        print("Calendar years, %; 2017 and 2025 are half years")
        print(years)
        print(_settings_table(tries))
    if not args.no_track:
        for t in tries:
            print("logged", t.strategy, t.timeframe, log_try(t, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
