"""Robustness: is the result real? Deflated Sharpe, folds, parameter landscape."""

import math

import numpy as np
import polars as pl
import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.app_state import current_replay
from backtester.dashboard.charts import fold_sharpe_chart, landscape_heatmap
from backtester.optimise.landscape import (
    grid_dims,
    neighbourhood_sharpe,
    parameter_grid,
    rank_correlation,
)

rep = current_replay()
run = rep.run
st.title(f"Robustness · {run.instrument} {run.timeframe}")

nan = float("nan")
deflated = [f.logged.get("deflated_sharpe", nan) for f in rep.folds]
known = [d for d in deflated if math.isfinite(d)]

c = st.columns(4)
c[0].metric("Trials", f"{int(run.metrics.get('trials_total', 0)):,}",
            help="Parameter sets tried across all folds. The more you try, the better the "
                 "best one looks by luck.")
c[1].metric("Out-of-sample Sharpe", f"{rep.oos_summary['sharpe']:.2f}")
c[2].metric("P(out-of-sample Sharpe > 0)", f"{rep.oos_summary['psr']:.0%}",
            help="Probabilistic Sharpe ratio: the chance the true Sharpe is above zero, given "
                 "how long the record is and how skewed and fat-tailed its returns are. "
                 "Above 95% is the usual bar.")
c[3].metric("Folds passing deflation", f"{sum(d > 0.95 for d in known)} / {len(known)}"
            if known else "not logged",
            help="Folds whose winning training Sharpe beats, with 95% confidence, the best "
                 "Sharpe its search would have found by luck alone.")

st.plotly_chart(fold_sharpe_chart(
    [f.fold.index for f in rep.folds], [f.train_summary["sharpe"] for f in rep.folds],
    [f.validate_summary["sharpe"] for f in rep.folds],
    [f.buy_hold_summary["sharpe"] for f in rep.folds]), width="stretch")

st.subheader("Deflated Sharpe by fold")
if not known:
    st.info("This run was logged before trials were recorded, so it has no deflated Sharpe. "
            "Run `python -m backtester.validate` again to get one.")
else:
    st.caption("**Luck threshold**: the training Sharpe the best of that many trials would "
               "reach with no real edge. **Deflated**: the probability the chosen parameters' "
               "true Sharpe is above it.")
    st.dataframe(pl.DataFrame([{
        "Fold": f.fold.index,
        "Trials": None if rep.trials is None else rep.trials.filter(
            pl.col("fold") == f.fold.index).height,
        "Train Sharpe": f.train_summary["sharpe"],
        "Luck threshold": f.logged.get("expected_max_sharpe", nan),
        "Deflated": d * 100, "Validate Sharpe": f.validate_summary["sharpe"],
    } for f, d in zip(rep.folds, deflated, strict=True)]), hide_index=True, width="stretch",
        height="content",
        column_config={
            "Train Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Luck threshold": st.column_config.NumberColumn(format="%.2f"),
            "Validate Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Deflated": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                        max_value=100),
        })

st.subheader("Parameter landscape")
st.caption("Sharpe for a regular grid of the strategy's settings, on the fold's training "
           "window and on its validation window. A trustworthy result sits on a broad blue "
           "plateau in training that stays blue in validation; a lone spike is luck.")


@st.cache_data(show_spinner="Backtesting the parameter grid...", max_entries=32)
def _grid(run_id: str, fold: int, data_root: str, _rep=rep) -> pl.DataFrame:
    f = next(x for x in _rep.folds if x.fold.index == fold)
    return parameter_grid(_rep.space, _rep.market,
                          {"train": f.fold.train, "validate": f.fold.validate}, _rep.costs,
                          fixed=f.search_params)


fi = st.selectbox("Fold", range(len(rep.folds)), key="robust_fold",
                  format_func=lambda i: f"Fold {rep.folds[i].fold.index}")
f = rep.folds[fi]
if not f.search_params:
    st.info("This run predates exact-parameter logging, so its landscape can't be drawn. "
            "Run `python -m backtester.validate` again to get one.")
    st.stop()
x_dim, y_dim = grid_dims(rep.space)
others = [d.name for d in rep.space.dimensions()[2:]]
if others:
    st.caption(f"The grid varies {x_dim.name} and {y_dim.name}; "
               + ", ".join(f"{n} is held at {f.search_params[n]:.4g}" for n in others) + ".")
grid = _grid(run.run_id, f.fold.index, str(load_settings().data_root), rep)
chosen = f.search_params
log_x = x_dim.log

near = neighbourhood_sharpe(grid, "train_sharpe", chosen, log_x=log_x)
rho = rank_correlation(grid, "train_sharpe", "validate_sharpe")
k = st.columns(4)
k[0].metric("Chosen train Sharpe", f"{f.train_summary['sharpe']:.2f}")
k[1].metric("Neighbours' train Sharpe", f"{near:.2f}",
            help="Average over the grid cells around the chosen settings. Close to the chosen "
                 "Sharpe: a plateau. Far below: a spike.")
k[2].metric("Train / validate rank correlation", "-" if math.isnan(rho) else f"{rho:.2f}",
            help="Do the settings that ranked well in training still rank well in validation? "
                 "Near zero or negative: the training ranking was noise.")
share = float(np.mean(grid["validate_sharpe"].fill_nan(None).drop_nulls().to_numpy() > 0))
k[3].metric("Grid profitable in validation", f"{share:.0%}")

z = np.concatenate([grid["train_sharpe"].to_numpy(), grid["validate_sharpe"].to_numpy()])
z = np.abs(z[np.isfinite(z)])
limit = float(np.percentile(z, 98)) if z.size else 1.0
trials = None if rep.trials is None else rep.trials.filter(pl.col("fold") == f.fold.index)
left, right = st.columns(2)
left.plotly_chart(landscape_heatmap(grid, "train", chosen, limit, trials,
                                    title="Train", log_x=log_x), width="stretch")
right.plotly_chart(landscape_heatmap(grid, "validate", chosen, limit,
                                     title="Validate", log_x=log_x), width="stretch")
