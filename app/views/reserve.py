"""Reserve report: the one-off test on the locked reserve, if it has been run.

Built from what the test logged; this page never loads reserve bars.
"""

import polars as pl
import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.app_state import current_run
from backtester.dashboard.charts import drawdown_chart, equity_chart, metrics_table
from backtester.dashboard.reserve import load_report, tests_for, tests_table
from backtester.data.holdout import HoldoutGuard
from backtester.reserve import list_reserve_tests, when

settings = load_settings()
run = current_run()
st.title(f"Reserve report · {run.instrument} {run.timeframe}")
cutoff = settings.holdout.cutoff.strftime("%Y-%m-%d")
st.caption(f"Every bar from {cutoff} on is locked away from tuning and validation. Each "
           "strategy is meant to be tested on it once per instrument and timeframe; this "
           "page shows that test and can't run it.")

mine, same = tests_for(settings, run)
if not mine:
    others = [r for r in same if r not in mine]
    if others:
        st.warning(f"{run.strategy} on {run.instrument} {run.timeframe} has already been "
                   f"tested on the reserve from another walk-forward run "
                   f"({len(others)} time(s), first on {when(others[0])}). Testing this run "
                   "too needs a reason, and it will be numbered.",
                   icon=":material/warning:")
    else:
        st.info("This run hasn't been tested on the reserve. When you're done changing the "
                "strategy, run the test once from the command line; it re-tunes on the "
                "window just before the cutoff and then trades the whole reserve:",
                icon=":material/lock:")
    st.code(f"python -m backtester.reserve {run.run_id[:8]}            # shows the plan\n"
            f"python -m backtester.reserve {run.run_id[:8]} --confirm  # runs it, once",
            language="bash")
else:
    if len(same) > 1:
        st.warning(f"This combination has been tested on the reserve {len(same)} times. "
                   "Only the first test is a clean out-of-sample result; later ones were "
                   "run after seeing it.", icon=":material/warning:")
    pick = st.selectbox("Test", range(len(mine)), key=f"reserve_test_{run.run_id}",
                        format_func=lambda i: f"Attempt {int(mine[i].metrics.get('attempt', 1))}"
                                              f" · {when(mine[i])}") if len(mine) > 1 else 0
    info = mine[pick]
    rep = load_report(info)
    for w in rep.warnings:
        st.warning(w, icon=":material/warning:")
    p = info.params
    st.markdown(f"**Attempt {rep.attempt}** · tested {when(info)} at commit "
                f"`{info.tags.get('git_commit', '?')[:7]}`  \n"
                f"Re-tuned on {p['train_start']} to {p['train_end']} ({p['trials']} trials): "
                f"**{p['parameters']}**  \nTraded the reserve, {p['reserve_start']} to "
                f"{p['reserve_end']}, untouched.")
    if rep.attempt > 1:
        st.caption(f"Reason for repeating: {p.get('again_reason', '')}")

    s, b, v = rep.summary, rep.buy_hold_summary, rep.validate_summary
    c = st.columns(4)
    c[0].metric("Reserve Sharpe", f"{s['sharpe']:.2f}",
                f"{s['sharpe'] - v['sharpe']:+.2f} vs validate",
                help="Validate is the walk-forward run's out-of-sample Sharpe. A reserve "
                     "result far below it means the validation result didn't hold up.")
    c[1].metric("Buy-and-hold Sharpe", f"{b['sharpe']:.2f}")
    beat = info.metrics.get("strategy_percentile")
    c[2].metric("Beats random", "-" if beat is None else f"{beat:.0%}",
                help="Share of random-entry runs (same trade count and holding periods) "
                     "the strategy beat on the reserve.")
    c[3].metric("Trades", f"{int(s['trades'])}")

    st.plotly_chart(equity_chart(rep.strategy, rep.buy_hold, "Equity on the reserve",
                                 name="Strategy"), width="stretch")
    st.plotly_chart(drawdown_chart(rep.strategy, "Drawdown on the reserve"), width="stretch")
    st.dataframe(metrics_table({"Train": rep.train_summary, "Validate": v, "Reserve": s,
                                "Buy and hold (reserve)": b}),
                 hide_index=True, width="stretch", height="content")
    with st.expander(f"Reserve trades ({rep.trades.height})"):
        st.dataframe(rep.trades, hide_index=True, width="stretch")

st.subheader("All reserve tests")
everything = list_reserve_tests(settings)
if everything:
    st.dataframe(tests_table(everything), hide_index=True, width="stretch", height="content",
                 column_config={k: st.column_config.NumberColumn(format="%.2f") for k in
                                ("Validate Sharpe", "Reserve Sharpe", "Buy-and-hold Sharpe")})
else:
    st.caption("None yet.")

log = HoldoutGuard(settings.holdout).access_log()
with st.expander(f"Reserve access log ({len(log)} entries)"):
    st.caption("Every load of reserve bars, from any code, with the reason given.")
    if log:
        st.dataframe(pl.DataFrame(log[::-1]), hide_index=True, width="stretch")
