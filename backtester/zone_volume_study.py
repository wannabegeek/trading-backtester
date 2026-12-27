"""Command line: does heavy volume at a support or resistance zone mean anything?

    python -m backtester.zone_volume_study              # judge and log to MLflow
    python -m backtester.zone_volume_study --no-track   # judge only

Three fixed questions, nothing tuned, each judged against a pass mark set before
any result was seen. Heavy-volume entries are compared with normal-volume ones of
similar bar size. There are deliberately no options for zones, volume, EMA, pairs
or dates. Design: docs/superpowers/specs/2026-12-27-zone-volume-design.md
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from backtester.config import Settings, load_settings
from backtester.data.loader import load_bars
from backtester.strategies.sessions import PAIRS
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)
from backtester.zone_volume import (
    EMA_PERIOD,
    HEAVY,
    HORIZON,
    MIN_EMA_GAP,
    STOP_BUFFER,
    find_entries,
)

EXPERIMENT = "zone_volume_study"
QUESTIONS = {  # how the bar closed, and the result measured
    "reversal": ("reject", "reversal"),
    "ema": ("reject", "ema_trade"),
    "breakdown": ("break", "breakdown"),
}
GROSS = {"reversal": "reversal_gross", "ema_trade": "ema_gross", "breakdown": "breakdown_gross"}
BANDS = (1.0, 2.0, 3.0)  # bar size in ATRs
RESAMPLES = 10_000

# The pass mark. Frozen: see the design.
LINES = ("beats_normal", "profitable", "pairs", "halves")
MIN_CONFIDENCE = 1 - 0.05 / len(QUESTIONS)
MIN_PAIRS = 5


@dataclass
class Verdict:
    question: str
    n_heavy: int
    n_normal: int
    heavy_mean: float   # ATRs, after costs
    normal_mean: float  # the same, reweighted to the heavy bars' sizes
    left_out: int       # heavy entries with no normal ones of similar size
    confidence: float
    pairs_better: int
    lines: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.lines.values())


def _cells(events: pl.DataFrame) -> np.ndarray:
    """Cell number per event: size band, plus len(BANDS) + 1 if heavy."""
    band = np.digitize(events["size"].to_numpy(), BANDS)
    return band + (len(BANDS) + 1) * events["heavy"].to_numpy()


def _compare(total: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(heavy mean, reweighted normal mean, heavy left out) from sums and counts per cell,
    along the last axis. NaN when the two groups share no size band."""
    k = len(BANDS) + 1
    n_total, h_total, n_count, h_count = total[..., :k], total[..., k:], count[..., :k], (
        count[..., k:])
    shared = np.where(n_count > 0, h_count, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = shared.sum(-1)
        heavy = np.where(n_count > 0, h_total, 0).sum(-1) / size
        normal = (shared * np.where(n_count > 0, n_total / n_count, 0)).sum(-1) / size
    return heavy, normal, (h_count - shared).sum(-1)


def means(events: pl.DataFrame, column: str) -> tuple[float, float, int]:
    """(heavy mean, normal mean at the heavy bars' sizes, heavy entries left out)."""
    cell, k = _cells(events), 2 * (len(BANDS) + 1)
    total = np.bincount(cell, weights=events[column].to_numpy(), minlength=k)
    heavy, normal, out = _compare(total, np.bincount(cell, minlength=k))
    return float(heavy), float(normal), int(out)


def excess(events: pl.DataFrame, column: str) -> float:
    heavy, normal, _ = means(events, column)
    return heavy - normal


def confidence(events: pl.DataFrame, column: str, seed: int = 0) -> float:
    """Share of resamples of whole weeks, all pairs together, in which heavy beats normal."""
    monday = events["time"].dt.truncate("1w").dt.epoch("d").to_numpy()
    week = (monday - monday.min()) // 7
    weeks, k = int(week.max()) + 1, 2 * (len(BANDS) + 1)
    where = week * k + _cells(events)
    total = np.bincount(where, weights=events[column].to_numpy(), minlength=weeks * k)
    count = np.bincount(where, minlength=weeks * k)
    draws = np.random.default_rng(seed).multinomial(weeks, np.full(weeks, 1 / weeks), RESAMPLES)
    heavy, normal, _ = _compare(draws @ total.reshape(weeks, k), draws @ count.reshape(weeks, k))
    return float((heavy > normal).mean())


def select(question: str, events: pl.DataFrame) -> pl.DataFrame:
    close_at, column = QUESTIONS[question]
    return events.filter((pl.col("close_at") == close_at) & pl.col(column).is_not_null())


def judge(question: str, events: pl.DataFrame, middle: datetime) -> Verdict:
    """``middle`` is the midpoint of the period, for the halves line."""
    column, e = QUESTIONS[question][1], select(question, events)
    if not e[column].is_finite().all():
        raise ValueError(f"{column} has results that are not numbers")
    heavy, normal, left_out = means(e, column)
    sure = confidence(e, column)
    better = sum(excess(e.filter(pl.col("pair") == p), column) > 0 for p in PAIRS)
    halves = [excess(e.filter(cond), column) > 0
              for cond in (pl.col("time") < middle, pl.col("time") >= middle)]
    n_heavy = int(e["heavy"].sum())
    profit = e.filter(pl.col("heavy"))[column].mean()
    return Verdict(question, n_heavy, e.height - n_heavy, heavy, normal, left_out, sure, better, {
        "beats_normal": sure >= MIN_CONFIDENCE,
        "profitable": profit is not None and profit > 0,
        "pairs": better >= MIN_PAIRS,
        "halves": all(halves),
    })


# ---- information only: none of this can change a verdict --------------------

def _row(e: pl.DataFrame, column: str) -> dict[str, float]:
    heavy, normal, _ = means(e, column) if e.height else (math.nan, math.nan, 0)
    return {"heavy_n": int(e["heavy"].sum()), "heavy": heavy, "normal": normal,
            "difference": heavy - normal}


def split_table(question: str, events: pl.DataFrame, by: pl.Expr) -> pl.DataFrame:
    column, e = QUESTIONS[question][1], select(question, events).with_columns(group=by)
    return pl.DataFrame([{"group": str(g), **_row(e.filter(pl.col("group") == g), column)}
                         for g in e["group"].unique().sort()])


def details_table(events: pl.DataFrame, moved: dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows = []
    for q, (_, column) in QUESTIONS.items():
        rows.append({"what": f"{q}, before costs", **_row(select(q, events), GROSS[column])})
        rows += [{"what": f"{q}, {name}", **_row(select(q, e), column)}
                 for name, e in moved.items()]
    inside = events.filter(pl.col("close_at") == "inside")
    rows += [{"what": f"closed inside, {c}", **_row(inside, c)} for c in ("reversal", "breakdown")]
    return pl.DataFrame(rows)


def exit_table(events: pl.DataFrame) -> pl.DataFrame:
    e = select("ema", events)
    groups = (("heavy", e.filter(pl.col("heavy"))), ("normal", e.filter(~pl.col("heavy"))))
    return pl.DataFrame([{
        "volume": name, "trades": g.height,
        **{x: (g["ema_exit"] == x).mean() for x in ("target", "stop", "time")}}
        for name, g in groups])


def verdict_table(verdicts: list[Verdict]) -> pl.DataFrame:
    return pl.DataFrame([{
        "question": v.question, "heavy_n": v.n_heavy, "normal_n": v.n_normal,
        "heavy": v.heavy_mean, "normal": v.normal_mean, "left_out": v.left_out,
        "confidence": v.confidence, "pairs_better": f"{v.pairs_better}/{len(PAIRS)}",
        **{k: "pass" if v.lines[k] else "FAIL" for k in LINES},
        "verdict": "PASS" if v.passed else "FAIL",
    } for v in verdicts])


def log_study(verdict: Verdict, events: pl.DataFrame, settings: Settings) -> str:
    """Log one question to the study's own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                            run_name=verdict.question, tags=git_state())
    run_id, now = run.info.run_id, int(time.time() * 1000)
    client.log_batch(run_id, params=_params({
        "question": verdict.question, "pairs": ",".join(PAIRS), "heavy": HEAVY,
        "horizon": HORIZON, "ema_period": EMA_PERIOD, "stop_buffer": STOP_BUFFER,
        "min_ema_gap": MIN_EMA_GAP, "passed": verdict.passed,
        **{f"line_{k}": v for k, v in verdict.lines.items()},
    }), metrics=_metrics("", {
        "heavy_mean": verdict.heavy_mean, "normal_mean": verdict.normal_mean,
        "confidence": verdict.confidence, "pairs_better": verdict.pairs_better,
        "n_heavy": verdict.n_heavy, "n_normal": verdict.n_normal, "left_out": verdict.left_out,
    }, now))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "entries.csv"
        select(verdict.question, events).write_csv(path)
        client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()

    bars = [load_bars(pair, "1h", settings=settings) for pair in PAIRS]
    first = min(b["timestamp"].min() for b in bars)
    last = max(b["timestamp"].max() for b in bars)
    events = pl.concat([find_entries(b) for b in bars])
    moved = {f"no zone ({by:+.0f} ATR)": pl.concat([find_entries(b, by) for b in bars])
             for by in (1.0, -1.0)}
    verdicts = [judge(q, events, first + (last - first) / 2) for q in QUESTIONS]

    print(f"{first:%Y-%m-%d} to {last:%Y-%m-%d}; results in ATRs, after costs unless stated")
    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, float_precision=3,
                   fmt_str_lengths=60, tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True):
        print(verdict_table(verdicts))
        print("\nInformation only")
        print(details_table(events, moved))
        print("\nHow the EMA trades ended (share; not adjusted for bar size)")
        print(exit_table(events))
        for q in QUESTIONS:
            print(f"\n{q}, by pair and by year")
            print(split_table(q, events, pl.col("pair")))
            print(split_table(q, events, pl.col("time").dt.year()))
    if not args.no_track:
        for v in verdicts:
            print(f"logged {v.question}: {log_study(v, events, settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
