"""Metrics: Train / Validate / Reserve side by side, and the per-fold results."""

import math

import polars as pl
import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.app_state import current_replay
from backtester.dashboard.charts import metrics_table
from backtester.dashboard.reserve import load_report, tests_for
from backtester.strategies.base import summarise

rep = current_replay()
run = rep.run
st.title(f"Metrics · {run.instrument} {run.timeframe}")

scope = st.selectbox(
    "Scope", ["all", *range(len(rep.folds))], key="metrics_scope",
    format_func=lambda v: "All folds" if v == "all" else f"Fold {rep.folds[v].fold.index}")


def mean_of(summaries: list[dict[str, float]]) -> dict[str, float]:
    keys = summaries[0].keys()
    out = {}
    for k in keys:
        vals = [s[k] for s in summaries if not math.isnan(s[k])]
        out[k] = sum(vals) / len(vals) if vals else float("nan")
    return out


if scope == "all":
    train = mean_of([f.train_summary for f in rep.folds])
    validate, bh = rep.oos_summary, rep.buy_hold_oos_summary
    st.caption("**Train** is the average over the folds' training windows (they overlap, so "
               "they can't be joined). **Validate** is the out-of-sample record: every "
               "validation window, stitched together.")
else:
    f = rep.folds[scope]
    train, validate, bh = f.train_summary, f.validate_summary, f.buy_hold_summary

# the run's first reserve test, if it has had one (see the Reserve report)
mine, _ = tests_for(load_settings(), run)
res = load_report(mine[0]).summary if mine and scope == "all" else None

gap = validate["sharpe"] - train["sharpe"]
c = st.columns(3)
c[0].metric("Train Sharpe", f"{train['sharpe']:.2f}")
c[1].metric("Validate Sharpe", f"{validate['sharpe']:.2f}", f"{gap:+.2f} vs train",
            help="A large drop from Train to Validate is the main sign of overfitting.")
if res is not None:
    c[2].metric("Reserve Sharpe", f"{res['sharpe']:.2f}",
                f"{res['sharpe'] - validate['sharpe']:+.2f} vs validate",
                help="The one-off test on the locked reserve; see the Reserve report.")
else:
    c[2].metric("Reserve Sharpe", "not tested" if not mine else "all folds only",
                help="The locked reserve is tested once, by hand, with "
                     "`python -m backtester.reserve`; see the Reserve report.")

st.dataframe(metrics_table({"Train": train, "Validate": validate, "Reserve": res,
                            "Buy and hold (validate)": bh}),
             hide_index=True, width="stretch", height="content")

st.subheader("Folds")
rows = []
for f in rep.folds:
    v0, v1 = f.fold.validate
    rows.append({
        "Fold": f.fold.index,
        "Validate from": str(rep.market.timestamps[v0])[:10],
        "Validate to": str(rep.market.timestamps[v1 - 1])[:10],
        "Train Sharpe": f.train_summary["sharpe"],
        "Deflated": f.logged.get("deflated_sharpe", float("nan")) * 100,
        "Validate Sharpe": f.validate_summary["sharpe"],
        "Buy-and-hold Sharpe": f.buy_hold_summary["sharpe"],
        "Trades": int(f.validate_summary["trades"]),
        "Beats random": f.logged.get("strategy_percentile", float("nan")) * 100,
        "Parameters": summarise(f.params),
    })
st.dataframe(
    pl.DataFrame(rows), hide_index=True, width="stretch",
    column_config={
        "Train Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Validate Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Buy-and-hold Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Deflated": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=100,
            help="Probability the training Sharpe beats the best its search would have "
                 "found by luck (see Robustness)."),
        "Beats random": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=100,
            help="Share of random-entry runs (same trade count and holding periods) "
                 "the strategy beat in that validation window."),
    })
