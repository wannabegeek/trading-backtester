"""Performance: out-of-sample equity vs buy-and-hold, drawdown, monthly returns."""

import polars as pl
import streamlit as st

from backtester.dashboard.app_state import current_replay
from backtester.dashboard.charts import (
    drawdown_chart,
    equity_chart,
    monthly_heatmap,
    monthly_returns,
)

rep = current_replay()
run = rep.run
st.title(f"Performance · {run.instrument} {run.timeframe}")
st.caption("Out of sample only: each fold's validation window, traded with the parameters "
           "tuned on the window before it, stitched end to end.")

s, b = rep.oos_summary, rep.buy_hold_oos_summary
c = st.columns(4)
c[0].metric("Sharpe", f"{s['sharpe']:.2f}", f"{s['sharpe'] - b['sharpe']:+.2f} vs buy and hold")
c[1].metric("Annual return", f"{s['annual_return']:.1%}",
            f"{(s['annual_return'] - b['annual_return']) * 100:+.1f} pts vs buy and hold")
c[2].metric("Max drawdown", f"{s['max_drawdown']:.1%}")
c[3].metric("Years", f"{s['years']:.1f}")

st.plotly_chart(equity_chart(rep.oos, rep.buy_hold_oos), width="stretch")
st.plotly_chart(drawdown_chart(rep.oos), width="stretch")

monthly = monthly_returns(rep.oos.entry_times, rep.oos.net.detach().numpy())
st.plotly_chart(monthly_heatmap(monthly, "Monthly returns, out of sample"), width="stretch")
with st.expander("Monthly returns as a table"):
    st.dataframe(
        monthly.with_columns((pl.col("return") * 100).alias("return_pct")).drop("return"),
        hide_index=True,
        column_config={"return_pct": st.column_config.NumberColumn("Return", format="%.2f%%")})
