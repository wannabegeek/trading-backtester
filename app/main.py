"""Backtester dashboard.

    streamlit run app/main.py

Pick a logged walk-forward run in the sidebar; every page shows that run.
"""

import streamlit as st

from backtester.dashboard.app_state import run_picker

st.set_page_config(page_title="Backtester", page_icon=":material/monitoring:", layout="wide")
run_picker()
st.navigation([
    st.Page("views/trades.py", title="Trades", icon=":material/candlestick_chart:"),
    st.Page("views/performance.py", title="Performance", icon=":material/show_chart:"),
    st.Page("views/metrics.py", title="Metrics", icon=":material/table_chart:"),
    st.Page("views/robustness.py", title="Robustness", icon=":material/grid_on:"),
    st.Page("views/compare.py", title="Compare", icon=":material/leaderboard:"),
    st.Page("views/pooled.py", title="Pooled", icon=":material/merge:"),
    st.Page("views/reserve.py", title="Reserve report", icon=":material/lock:"),
]).run()
