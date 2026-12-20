"""Trades: candles with the EMAs, entries and exits, and the trade log."""

from datetime import UTC, datetime

import numpy as np
import polars as pl
import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.app_state import current_replay
from backtester.dashboard.charts import price_chart
from backtester.dashboard.replay import ema_lines
from backtester.data import load_bars

TIMEFRAMES = ["1h", "4h", "1d"]
BAR = {"1h": np.timedelta64(1, "h"), "4h": np.timedelta64(4, "h"), "1d": np.timedelta64(1, "D")}


@st.cache_data(show_spinner=False, max_entries=16)
def _bars(instrument: str, tf: str, start: datetime, end: datetime, data_root: str):
    return load_bars(instrument, tf, start, end, settings=load_settings())


def _utc(t: np.datetime64) -> datetime:
    return t.astype("datetime64[us]").astype(datetime).replace(tzinfo=UTC)


rep = current_replay()
run = rep.run
st.title(f"Trades · {run.instrument} {run.timeframe}")

c1, c2, c3 = st.columns([3, 2, 1])
fi = c1.selectbox(
    "Fold", range(len(rep.folds)), key="trades_fold",
    format_func=lambda i: (f"Fold {rep.folds[i].fold.index}: validate "
                           f"{rep.market.timestamps[rep.folds[i].fold.validate[0]]:.10}"))
section = c2.segmented_control("Period", ["Validate", "Train"], default="Validate",
                               key="trades_period") or "Validate"
tf = c3.selectbox("Chart timeframe", TIMEFRAMES, index=TIMEFRAMES.index(run.timeframe),
                  key="chart_tf")

f = rep.folds[fi]
start, end = f.fold.validate if section == "Validate" else f.fold.train
trades = f.validate_trades if section == "Validate" else f.train_trades
summ = f.validate_summary if section == "Validate" else f.train_summary
ts = rep.market.timestamps

m1, m2, m3, m4 = st.columns(4)
m1.metric("EMA periods (fast / slow)", f"{f.params['fast_period']:.1f} / "
                                       f"{f.params['slow_period']:.1f}")
m2.metric("Sharpe", f"{summ['sharpe']:.2f}")
m3.metric("Trades", f"{int(summ['trades'])}")
m4.metric("Total return", f"{summ['total_return']:.1%}")

# The table's selection is known before it's drawn, so the chart can zoom to it.
selected = st.session_state.get("trade_table", {}).get("selection", {}).get("rows", [])
x_range = None
if selected and selected[0] < trades.height:
    tr = trades.row(selected[0], named=True)
    t0 = np.datetime64(tr["entry_time"].replace(tzinfo=None), "us")
    t1 = np.datetime64(tr["exit_time"].replace(tzinfo=None), "us")
    pad = max(t1 - t0, 40 * BAR[run.timeframe])
    x_range = (str(t0 - pad), str(t1 + pad))

if tf == run.timeframe:
    bars = rep.bars[start:end]
    fast, slow = ema_lines(f.strategy, rep.market, start, end)
    lines = {"fast EMA": fast.numpy(), "slow EMA": slow.numpy()}
else:
    last = ts[end - 1] + BAR[run.timeframe]
    bars = _bars(run.instrument, tf, _utc(ts[start]), _utc(last), str(load_settings().data_root))
    lines = {}
    st.caption(f"The EMAs are computed on {run.timeframe} bars, so they're only drawn on the "
               f"{run.timeframe} chart.")

if bars.height > 12_000 and x_range is None:
    st.caption("A long window: drag to zoom, or select a trade below to jump to it.")
st.plotly_chart(price_chart(bars, lines, trades, x_range), width="stretch",
                config={"scrollZoom": True})

st.subheader(f"{section} trades")
table = trades.select(
    "direction", "entry_time", "exit_time", "bars", "entry_price", "exit_price",
    (pl.col("net_return") * 100).alias("net_return_pct"),
    (pl.col("costs") * 100).alias("costs_pct"),
)
st.dataframe(
    table, key="trade_table", on_select="rerun", selection_mode="single-row",
    hide_index=True, width="stretch",
    column_config={
        "entry_time": st.column_config.DatetimeColumn("Entry", format="YYYY-MM-DD HH:mm"),
        "exit_time": st.column_config.DatetimeColumn("Exit", format="YYYY-MM-DD HH:mm"),
        "entry_price": st.column_config.NumberColumn("Entry price", format="%.5f"),
        "exit_price": st.column_config.NumberColumn("Exit price", format="%.5f"),
        "net_return_pct": st.column_config.NumberColumn("Net return", format="%.2f%%"),
        "costs_pct": st.column_config.NumberColumn("Costs", format="%.3f%%"),
        "bars": st.column_config.NumberColumn("Bars held"),
        "direction": st.column_config.TextColumn("Side"),
    },
)
st.caption("Select a trade to zoom the chart to it.")
