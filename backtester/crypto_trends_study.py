"""Command line: does following trends across 20 coins beat simply holding them?

    python -m backtester.crypto_trends_study              # judge and log to MLflow
    python -m backtester.crypto_trends_study --no-track   # judge only

A published rule, nothing tuned, judged against a pass mark set before any result
was seen. There are deliberately no options for lengths, coins, costs or dates.
Design: docs/superpowers/specs/2026-12-29-crypto-trends-design.md
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from backtester.bitcoin_trend_study import Verdict, confidence, sharpe, total, worst_fall
from backtester.config import Settings, load_settings
from backtester.crypto_trends import (
    COST,
    COUNT,
    LENGTHS,
    Panel,
    Run,
    bitcoin_alone,
    choose,
    make_panel,
    simulate,
)
from backtester.data.coins import load_coins
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)

EXPERIMENT = "crypto_trends_study"
PAPER_COST = 0.0010       # information only
OTHER_COUNTS = (10, 30)   # information only

# The pass mark. Frozen: see the design.
LINES = ("beats_holding", "beats_bitcoin", "smaller_fall", "halves", "double_costs",
         "not_one_coin")
MIN_CONFIDENCE = 0.95
MAX_FALL_RATIO = 2 / 3


def judge(rule: Run, hold: Run, bitcoin: Run, rule_double: Run, hold_double: Run,
          rule_without: Run, hold_without: Run) -> Verdict:
    """``figures`` are (rule, what it is compared with)."""
    r, h = rule.returns, hold.returns
    half = len(r) // 2
    matched = h * (r.std() / h.std()) if h.std() > 0 else h
    figures = {
        "Sharpe": (sharpe(r), sharpe(h)),
        "Sharpe, against bitcoin": (sharpe(r), sharpe(bitcoin.returns)),
        "worst fall, matched": (worst_fall(r), worst_fall(matched)),
        "Sharpe, first half": (sharpe(r[:half]), sharpe(h[:half])),
        "Sharpe, second half": (sharpe(r[half:]), sharpe(h[half:])),
        "Sharpe, double costs": (sharpe(rule_double.returns), sharpe(hold_double.returns)),
        "Sharpe, best coin removed": (sharpe(rule_without.returns),
                                      sharpe(hold_without.returns)),
    }

    def better(name: str) -> bool:
        ours, other = figures[name]
        return ours > other  # False if either isn't a number

    sure = confidence(r, h)
    fall, other_fall = figures["worst fall, matched"]
    return Verdict(sure, figures, {
        "beats_holding": better("Sharpe") and sure >= MIN_CONFIDENCE,
        "beats_bitcoin": better("Sharpe, against bitcoin"),
        "smaller_fall": fall <= MAX_FALL_RATIO * other_fall * (1 + 1e-9),
        "halves": better("Sharpe, first half") and better("Sharpe, second half"),
        "double_costs": better("Sharpe, double costs"),
        "not_one_coin": better("Sharpe, best coin removed"),
    })


def _row(name: str, run: Run) -> dict:
    r = run.returns
    return {"": name, "sharpe": sharpe(r), "volatility_pct": float(r.std() * np.sqrt(365) * 100),
            "worst_fall_pct": worst_fall(r) * 100, "one_became": 1 + total(r),
            "invested_pct": float(run.invested.mean() * 100), "coins": float(run.count.mean()),
            "trades": run.trades, "traded": run.traded}


def _years(runs: dict[str, Run]) -> pl.DataFrame:
    dates = next(iter(runs.values())).dates
    return (pl.DataFrame({"year": [d.year for d in dates],
                          **{k: r.returns for k, r in runs.items()}})
            .group_by("year").agg(((pl.exclude("year") + 1).product() - 1) * 100).sort("year"))


def _chosen(panel: Panel, first_day) -> pl.DataFrame:
    return pl.DataFrame([{"month_end": panel.dates[i], "coins": len(got),
                          "names": " ".join(panel.coins[j] for j in got)}
                         for i, got in choose(panel).items()
                         if (first_day - panel.dates[i]).days <= 1])


def log_study(verdict: Verdict, runs: dict[str, Run], chosen: pl.DataFrame,
              settings: Settings) -> str:
    """Log to the study's own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    created = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                                run_name="crypto_trends", tags=git_state())
    run_id, now = created.info.run_id, int(time.time() * 1000)
    rule = runs["rule"]
    metrics = {"confidence": verdict.confidence, "trades": rule.trades,
               **{f"total_{k}": total(r.returns) for k, r in runs.items()}}
    for name, (ours, other) in verdict.figures.items():
        key = name.lower().replace(",", "").replace(" ", "_")
        metrics |= {key: ours, f"{key}_other": other}
    client.log_batch(run_id, params=_params({
        "lengths": LENGTHS, "coins": COUNT, "cost": COST, "start": rule.dates[0],
        "end": rule.dates[-1], "passed": verdict.passed,
        **{f"line_{k}": v for k, v in verdict.lines.items()},
    }), metrics=_metrics("", metrics, now))
    with tempfile.TemporaryDirectory() as tmp:
        daily = pl.DataFrame({"date": rule.dates, **{k: r.returns for k, r in runs.items()},
                              "invested": rule.invested, "coins": rule.count})
        for name, df in (("daily_returns", daily), ("chosen", chosen)):
            path = Path(tmp) / f"{name}.csv"
            df.write_csv(path)
            client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()

    panel = make_panel(load_coins(settings))
    rule, hold = simulate(panel, True), simulate(panel, False)
    best = max(rule.profit, key=rule.profit.get)
    runs = {"rule": rule, "hold": hold, "bitcoin": bitcoin_alone(panel),
            "rule_double": simulate(panel, True, cost=2 * COST),
            "hold_double": simulate(panel, False, cost=2 * COST),
            "rule_without": simulate(panel, True, without=(best,)),
            "hold_without": simulate(panel, False, without=(best,))}
    v = judge(**runs)

    print(f"{rule.dates[0]} to {rule.dates[-1]}, after costs")
    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, float_precision=3,
                   fmt_str_lengths=250, tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True):
        print(pl.DataFrame([{"": k, "rule": r, "compared with": h}
                            for k, (r, h) in v.figures.items()]))
        print(f"confidence the rule's Sharpe is higher: {v.confidence:.1%} "
              f"(needs {MIN_CONFIDENCE:.0%})")
        for name, ok in v.lines.items():
            print(f"  {name:14} {'met' if ok else 'MISSED'}")
        print("PASS" if v.passed else "FAIL")

        print("\nInformation only. Best coin removed:", best)
        rows = [_row(k, r) for k, r in runs.items()]
        for name, k in (("before costs", {"cost": 0.0}), ("paper's costs", {"cost": PAPER_COST}),
                        *((f"{c} coins", {"count": c}) for c in OTHER_COUNTS)):
            rows += [_row(f"{who}, {name}", simulate(panel, follow, **k))
                     for who, follow in (("rule", True), ("hold", False))]
        rows += [_row(f"rule, {n} days only", simulate(panel, True, lengths=(n,)))
                 for n in LENGTHS]
        print(pl.DataFrame(rows))
        print(_years({k: runs[k] for k in ("rule", "hold", "bitcoin")}))
        for who in ("rule", "hold"):
            made = sorted(runs[who].profit.items(), key=lambda x: x[1])
            print(f"{who}, most made and lost, % of starting money:",
                  ", ".join(f"{c} {100 * x:+.1f}" for c, x in (*made[:-6:-1], *made[:5])))
        chosen = _chosen(panel, rule.dates[0])
        print(chosen)
    if not args.no_track:
        print("logged", log_study(v, runs, chosen, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
