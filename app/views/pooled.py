"""Pooled: each strategy's out-of-sample record across pairs, as one equal-weight portfolio."""

import polars as pl
import streamlit as st

from backtester.dashboard import charts
from backtester.dashboard.app_state import runs
from backtester.dashboard.pooled import (
    UNIVERSE,
    latest_per_pair,
    pair_table,
    pooled_result,
    pooled_returns,
    pooled_table,
)

st.title("Pooled across pairs")
found = runs()
table = pooled_table(found)

f0, f1 = st.columns(2)
strategies = f0.multiselect("Strategy", sorted(table["Strategy"].unique()), key="pool_strategy")
tfs = f1.multiselect("Timeframe", ["1h", "4h", "1d"], key="pool_tf")
shown = table
if strategies:
    shown = shown.filter(pl.col("Strategy").is_in(strategies))
if tfs:
    shown = shown.filter(pl.col("Timeframe").is_in(tfs))
shown = shown.with_columns(
    pl.col("Candidate").replace_strict({True: "✓", False: ""}).alias("Reserve candidate"),
    pl.col("P(Sharpe > 0)", "Deflated") * 100)

st.caption("The latest run of each pair, out of sample only, combined into an equal-weight "
           "portfolio (a pair that is not trading contributes zero). **Deflated** counts every "
           "logged run. A reserve candidate is deflated 95% or better and positive on most "
           f"pairs run and on at least {UNIVERSE // 2 + 1} of the {UNIVERSE} majors. Select a "
           "row for the per-pair breakdown and the pooled equity curve.")
event = st.dataframe(
    shown, key="pooled_table", on_select="rerun", selection_mode="single-row",
    hide_index=True, width="stretch", height="content",
    column_order=["Strategy", "Method", "Timeframe", "Pairs", "Positive pairs", "Pooled Sharpe",
                  "P(Sharpe > 0)", "Deflated", "Trades", "Beats random", "Reserve candidate",
                  "Setup"],
    column_config={
        "Pooled Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "P(Sharpe > 0)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                         max_value=100),
        "Deflated": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                    max_value=100),
        "Beats random": st.column_config.NumberColumn(format="percent"),
    })
rows = event.selection.rows
if rows:
    row = shown.row(rows[0], named=True)
    key = (row["Strategy"], row["Method"], row["Timeframe"], row["Setup"], row["Params"])
    pair_runs = latest_per_pair(found)[key]
    st.subheader(f"{key[0]} {key[2]}: per pair")
    st.dataframe(pair_table(pair_runs).drop("run_id"), hide_index=True, width="stretch",
                 height="content",
                 column_config={
                     "OOS Sharpe": st.column_config.NumberColumn(format="%.2f"),
                     "Beats random": st.column_config.NumberColumn(format="percent")})
    pooled = pooled_returns(pair_runs)
    if pooled.height >= 2:
        st.plotly_chart(charts.equity_chart(pooled_result(pooled), None,
                                            title="Pooled equity, out of sample",
                                            name="Equal-weight pairs"), width="stretch")
