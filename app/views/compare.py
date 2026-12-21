"""Compare: every logged run, ranked on out-of-sample results only."""

import polars as pl
import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.app_state import runs
from backtester.dashboard.compare import compare_table, luck_threshold, oos_stats


@st.cache_data(show_spinner=False, max_entries=1000)
def _stats(run_id: str, data_root: str, _run) -> dict | None:
    return oos_stats(_run)


st.title("Compare runs")
found = runs()
root = str(load_settings().data_root)
table = compare_table(found, {r.run_id: _stats(r.run_id, root, r) for r in found})

c = st.columns(3)
c[0].metric("Runs logged", len(found))
c[1].metric("Luck threshold", f"{luck_threshold(found):.2f}",
            help="The out-of-sample Sharpe the best of this many runs would show with no real "
                 "edge, given how much their Sharpes vary. Every configuration you try is "
                 "another draw at the same years.")
c[2].metric("Best out-of-sample Sharpe",
            "-" if table.is_empty() or table["OOS Sharpe"][0] is None
            else f"{table['OOS Sharpe'][0]:.2f}")

f0, f1, f2, f3 = st.columns(4)
strategies = f0.multiselect("Strategy", sorted(table["Strategy"].unique()), key="cmp_strategy")
inst = f1.multiselect("Instrument", sorted(table["Instrument"].unique()), key="cmp_inst")
tfs = f2.multiselect("Timeframe", ["1h", "4h", "1d"], key="cmp_tf")
methods = f3.multiselect("Method", ["optuna", "gradient"], key="cmp_method")
shown = table
if methods:
    shown = shown.filter(pl.col("Method").is_in(methods))
if strategies:
    shown = shown.filter(pl.col("Strategy").is_in(strategies))
if inst:
    shown = shown.filter(pl.col("Instrument").is_in(inst))
if tfs:
    shown = shown.filter(pl.col("Timeframe").is_in(tfs))
st.session_state["compare_ids"] = shown["run_id"].to_list()


def _select() -> None:
    rows = st.session_state["compare_table"].selection.rows
    if rows:
        st.session_state["run_id"] = st.session_state["compare_ids"][rows[0]]


st.caption("Ranked by out-of-sample (validation) Sharpe; the reserve is never used here. "
           "**Deflated** is the chance a run's true Sharpe beats the luck threshold, which "
           "counts every logged run, filtered or not. Select a row to open that run on the "
           "other pages.")
pct = lambda label: st.column_config.NumberColumn(label, format="percent")  # noqa: E731
st.dataframe(
    shown.with_columns(pl.col("P(Sharpe > 0)", "Deflated") * 100),
    key="compare_table", on_select=_select, selection_mode="single-row",
    hide_index=True, width="stretch", height="content",
    column_order=["Strategy", "Method", "Instrument", "Timeframe", "OOS Sharpe", "P(Sharpe > 0)",
                  "Deflated", "Buy-and-hold Sharpe", "OOS return", "Max drawdown", "Trials",
                  "Folds", "OOS from", "OOS to", "Setup", "Logged"],
    column_config={
        "OOS Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Buy-and-hold Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "P(Sharpe > 0)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                         max_value=100),
        "Deflated": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                    max_value=100),
        "OOS return": pct("OOS return"), "Max drawdown": pct("Max drawdown"),
    })
sel = st.session_state.get("run_id")
if sel in shown["run_id"].to_list():
    st.caption(f"Selected in the sidebar: run `{sel[:8]}`.")
