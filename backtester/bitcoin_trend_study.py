"""Command line: does a 200-day trend rule on bitcoin beat simply holding it?

    python -m backtester.bitcoin_trend_study              # judge and log to MLflow
    python -m backtester.bitcoin_trend_study --no-track   # judge only

One fixed rule, nothing tuned, judged against a pass mark set before any result
was seen. There are deliberately no options for the average, costs or dates.
Design: docs/superpowers/specs/2026-12-28-bitcoin-trend-design.md
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from backtester.bitcoin_trend import COST, DAYS, TrendRun, run_trend
from backtester.config import Settings, load_settings
from backtester.data.crypto import load_crypto
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)

EXPERIMENT = "bitcoin_trend_study"
START = date(2013, 1, 1)
OTHER_AVERAGES = (100, 150, 250, 300)  # information only
RESAMPLES, BLOCK = 10_000, 90

# The pass mark. Frozen: see the design.
LINES = ("beats_holding", "smaller_fall", "halves", "double_costs", "ether")
MIN_CONFIDENCE = 0.95
MAX_FALL_RATIO = 2 / 3


@dataclass
class Verdict:
    confidence: float
    figures: dict[str, tuple[float, float]]  # name: (rule, holding)
    lines: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.lines.values())


def sharpe(returns: np.ndarray) -> float:
    """A year's worth, with no interest rate taken off. NaN if returns never vary."""
    sd = returns.std()
    return float(returns.mean() / sd * np.sqrt(365)) if sd > 0 else float("nan")


def worst_fall(returns: np.ndarray) -> float:
    """Largest fall from a peak, as a positive fraction, on daily values."""
    value = np.concatenate([[1.0], np.cumprod(1 + returns)])
    return float((1 - value / np.maximum.accumulate(value)).max())


def total(returns: np.ndarray) -> float:
    return float(np.prod(1 + returns) - 1)


def confidence(rule: np.ndarray, hold: np.ndarray, seed: int = 0) -> float:
    """Share of resamples, in blocks of days shared by both, where the rule's Sharpe is higher."""
    n = len(rule)
    size = min(BLOCK, n)
    blocks, rest = divmod(n, size)
    starts = np.random.default_rng(seed).integers(0, n, (RESAMPLES, blocks + (rest > 0)))

    def sharpes(x: np.ndarray) -> np.ndarray:
        sums = []
        for y in (x, x * x):
            run = np.concatenate([[0.0], np.cumsum(np.concatenate([y, y[:size]]))])
            got = (run[starts[:, :blocks] + size] - run[starts[:, :blocks]]).sum(1)
            if rest:
                got += run[starts[:, -1] + rest] - run[starts[:, -1]]
            sums.append(got / n)
        mean, var = sums[0], sums[1] - sums[0] ** 2
        return np.divide(mean, np.sqrt(np.maximum(var, 0)),
                         out=np.full(len(mean), np.nan), where=var > 1e-18)

    return float((sharpes(rule) > sharpes(hold)).mean())


def judge(btc: TrendRun, btc_double: TrendRun, eth: TrendRun,
          min_confidence: float = MIN_CONFIDENCE) -> Verdict:
    half = len(btc.rule) // 2
    figures = {
        "Sharpe": (sharpe(btc.rule), sharpe(btc.hold)),
        "worst fall": (worst_fall(btc.rule), worst_fall(btc.hold)),
        "Sharpe, first half": (sharpe(btc.rule[:half]), sharpe(btc.hold[:half])),
        "Sharpe, second half": (sharpe(btc.rule[half:]), sharpe(btc.hold[half:])),
        "Sharpe, double costs": (sharpe(btc_double.rule), sharpe(btc_double.hold)),
        "Sharpe, ether": (sharpe(eth.rule), sharpe(eth.hold)),
    }

    def better(name: str) -> bool:
        rule, hold = figures[name]
        return rule > hold  # False if either isn't a number

    sure = confidence(btc.rule, btc.hold)
    fall, hold_fall = figures["worst fall"]
    return Verdict(sure, figures, {
        "beats_holding": better("Sharpe") and sure >= min_confidence,
        "smaller_fall": fall <= MAX_FALL_RATIO * hold_fall * (1 + 1e-9),
        "halves": better("Sharpe, first half") and better("Sharpe, second half"),
        "double_costs": better("Sharpe, double costs"),
        "ether": better("Sharpe, ether"),
    })


def year_table(run: TrendRun) -> pl.DataFrame:
    def pct(k: str) -> pl.Expr:
        return ((1 + pl.col(k)).product() - 1) * 100

    return (pl.DataFrame({"year": [d.year for d in run.dates], "rule": run.rule,
                          "hold": run.hold, "held": run.held})
            .group_by("year").agg(pct("rule").alias("rule_pct"), pct("hold").alias("hold_pct"),
                                  (pl.col("held").mean() * 100).alias("time_held_pct"))
            .sort("year"))


def _row(name: str, run: TrendRun) -> dict:
    return {"": name, "sharpe": sharpe(run.rule), "hold_sharpe": sharpe(run.hold),
            "worst_fall": worst_fall(run.rule), "hold_fall": worst_fall(run.hold),
            "total_x": 1 + total(run.rule), "hold_total_x": 1 + total(run.hold),
            "time_held": float(run.held.mean()), "trades": run.trades}


def log_study(verdict: Verdict, run: TrendRun, settings: Settings) -> str:
    """Log to the study's own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    created = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                                run_name="bitcoin_trend", tags=git_state())
    run_id, now = created.info.run_id, int(time.time() * 1000)
    metrics = {"confidence": verdict.confidence, "trades": run.trades,
               "time_held": float(run.held.mean()),
               "total": total(run.rule), "hold_total": total(run.hold)}
    for name, (rule, hold) in verdict.figures.items():
        key = name.lower().replace(",", "").replace(" ", "_")
        metrics |= {key: rule, f"{key}_hold": hold}
    client.log_batch(run_id, params=_params({
        "days": DAYS, "cost": COST, "start": run.dates[0], "end": run.dates[-1],
        "passed": verdict.passed, **{f"line_{k}": v for k, v in verdict.lines.items()},
    }), metrics=_metrics("", metrics, now))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "daily_returns.csv"
        pl.DataFrame({"date": run.dates, "rule": run.rule, "hold": run.hold,
                      "held": run.held}).write_csv(path)
        client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()

    bars, ether = load_crypto("BTCUSD", settings), load_crypto("ETHUSD", settings)
    btc, double, eth = (run_trend(bars, START), run_trend(bars, START, cost=2 * COST),
                        run_trend(ether))
    v = judge(btc, double, eth)

    print(f"{btc.dates[0]} to {btc.dates[-1]}, after costs; ether from {eth.dates[0]}")
    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, float_precision=3,
                   fmt_str_lengths=60, tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True):
        print(pl.DataFrame([{"": k, "rule": r, "holding": h} for k, (r, h) in v.figures.items()]))
        print(f"confidence the rule's Sharpe is higher: {v.confidence:.1%} "
              f"(needs {MIN_CONFIDENCE:.0%})")
        for name, ok in v.lines.items():
            print(f"  {name:14} {'met' if ok else 'MISSED'}")
        print("PASS" if v.passed else "FAIL")
        print("\nInformation only")
        rows = [_row("bitcoin", btc), _row("bitcoin, double costs", double), _row("ether", eth)]
        rows += [_row(f"bitcoin, {d} days", run_trend(bars, START, days=d))
                 for d in OTHER_AVERAGES]
        print(pl.DataFrame(rows))
        print(year_table(btc))
    if not args.no_track:
        print("logged", log_study(v, btc, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
