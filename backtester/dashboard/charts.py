"""Plotly figures and tables for the dashboard. No Streamlit here, so it's testable.

Colour by job (validated for light and dark surfaces):

* polarity (up/down candles, long/short, gain/loss): blue <-> red, grey midpoint
* series identity: blue (strategy), orange (buy-and-hold / first indicator),
  violet (second indicator), aqua (third)
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from backtester.engine import BacktestResult
from backtester.metrics.report import METRIC_ROWS, format_metric, max_drawdown
from backtester.strategies.base import IndicatorLine

BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
AQUA = "#00b894"
POS, NEG, MID = "#257de0", "#ec4647", "#efefef"
LINE_COLOURS = (ORANGE, VIOLET, AQUA)  # indicator lines on the price chart, by group
INK2 = "#666666"


def _naive(times) -> np.ndarray:
    """UTC timestamps as tz-naive datetime64 (what the engine uses)."""
    if isinstance(times, pl.Series):
        if times.dtype.time_zone is not None:  # type: ignore[union-attr]
            times = times.dt.replace_time_zone(None)
        return times.to_numpy()
    return np.asarray(times).astype("datetime64[us]")


def _layout(fig: go.Figure, title: str, height: int, ytitle: str | None = None) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title=ytitle, gridwidth=1)
    return fig


def time_gaps(x: np.ndarray) -> list[dict]:
    """Plotly rangebreaks hiding stretches with no bars (weekends, holidays)."""
    if len(x) < 3:
        return []
    d = np.diff(x)
    step = np.median(d)
    return [{"bounds": [str(x[i] + step), str(x[i + 1])]} for i in np.flatnonzero(d > 1.5 * step)]


def _label(name: str) -> str:
    return name.replace("_period", " period").replace("_", " ")


def price_chart(bars: pl.DataFrame, lines: dict[str, IndicatorLine], trades: pl.DataFrame,
                x_range: tuple | None = None, title: str = "",
                levels: list[float] | tuple = ()) -> go.Figure:
    """Candles with indicator lines, entry/exit markers and a shaded band per trade.

    ``bars`` needs timestamp and mid open/high/low/close; each line in ``lines``
    must have one value per bar (lines that don't match are skipped). Lines
    marked ``panel`` go in a panel under the price, with ``levels`` as
    reference lines.
    """
    x = _naive(bars["timestamp"])
    lines = {k: v for k, v in lines.items() if len(v.values) == len(x)}
    has_panel = any(v.panel for v in lines.values())
    fig = (make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                         vertical_spacing=0.03) if has_panel else go.Figure())
    price = dict(row=1, col=1) if has_panel else {}
    fig.add_trace(go.Candlestick(
        x=x, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"],
        name="price", increasing=dict(line=dict(color=POS, width=1), fillcolor=POS),
        decreasing=dict(line=dict(color=NEG, width=1), fillcolor=NEG), showlegend=False),
        **price)
    colours: dict[str, str] = {}
    for name, line in lines.items():
        colour = colours.setdefault(line.group, LINE_COLOURS[len(colours) % len(LINE_COLOURS)])
        fig.add_trace(go.Scatter(
            x=x, y=np.asarray(line.values, dtype=float), name=name, mode="lines",
            line=dict(color=colour, width=1.5 if line.dash else 2,
                      dash="dash" if line.dash else None)),
            **(dict(row=2, col=1) if line.panel else price))
    if has_panel:
        for level in levels:
            fig.add_hline(y=level, line=dict(color=INK2, width=1, dash="dot"), row=2, col=1)
    if trades.height:
        t_in, t_out = _naive(trades["entry_time"]), _naive(trades["exit_time"])
        closed = ~np.isnan(trades["exit_price"].to_numpy())
        if closed.any():
            fig.add_trace(go.Scatter(
                x=t_out[closed], y=trades["exit_price"].to_numpy()[closed], mode="markers",
                name="exit", marker=dict(symbol="x-thin", size=10,
                                         line=dict(width=2, color=INK2))), **price)
        for direction, symbol, color in (("long", "triangle-up", POS),
                                         ("short", "triangle-down", NEG)):
            m = (trades["direction"] == direction).to_numpy()
            if m.any():
                fig.add_trace(go.Scatter(
                    x=t_in[m], y=trades["entry_price"].to_numpy()[m], mode="markers",
                    name=f"{direction} entry",
                    marker=dict(symbol=symbol, size=12, color=color,
                                line=dict(width=2, color="white"))), **price)
        # one shaded band per trade, set in one go (add_vrect is slow per call)
        fig.update_layout(shapes=[
            dict(type="rect", xref="x", yref="paper", x0=t0, x1=t1, y0=0, y1=1,
                 fillcolor=POS if d == "long" else NEG, opacity=0.08, line_width=0,
                 layer="below")
            for t0, t1, d in zip(t_in, t_out, trades["direction"], strict=True)])
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=time_gaps(x))
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
        lo, hi = (np.datetime64(v) for v in x_range)
        m = (x >= lo) & (x <= hi)
        if m.any():
            pad = 0.1 * float(bars["high"].to_numpy()[m].max() - bars["low"].to_numpy()[m].min())
            fig.update_yaxes(range=[float(bars["low"].to_numpy()[m].min()) - pad,
                                    float(bars["high"].to_numpy()[m].max()) + pad], **price)
    fig = _layout(fig, title, 720 if has_panel else 620, None)
    fig.update_yaxes(title="price", **price)
    return fig


def equity_chart(strategy: BacktestResult, baseline: BacktestResult | None,
                 title: str = "Equity, out of sample", name: str = "Walk-forward") -> go.Figure:
    fig = go.Figure()
    for label, r, color in ((name, strategy, BLUE), ("Buy and hold", baseline, ORANGE)):
        if r is None:
            continue
        d = r.detach()
        fig.add_trace(go.Scatter(x=_naive(d.entry_times), y=np.cumprod(1 + d.net.numpy()),
                                 name=label, mode="lines", line=dict(color=color, width=2),
                                 hovertemplate="%{y:.3f}"))
    fig.add_hline(y=1.0, line=dict(color=INK2, width=1, dash="dot"))
    return _layout(fig, title, 420, "growth of 1")


def drawdown_chart(result: BacktestResult, title: str = "Drawdown, out of sample") -> go.Figure:
    d = result.detach()
    equity = np.cumprod(1 + d.net.numpy())
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    dd = equity / peak - 1
    fig = go.Figure(go.Scatter(x=_naive(d.entry_times), y=dd, mode="lines", fill="tozeroy",
                               name="drawdown", line=dict(color=NEG, width=2),
                               hovertemplate="%{y:.1%}"))
    fig.update_yaxes(tickformat=".0%")
    fig.add_annotation(text=f"max {max_drawdown(equity):.1%}", xref="paper", yref="paper",
                       x=1, y=0, showarrow=False, font=dict(color=INK2))
    return _layout(fig, title, 300, None)


def monthly_returns(times, net: np.ndarray) -> pl.DataFrame:
    """Compounded return per calendar month: columns year, month, return."""
    df = pl.DataFrame({"t": _naive(times), "r": np.asarray(net, dtype=float)})
    return (df.group_by(pl.col("t").dt.year().alias("year"), pl.col("t").dt.month().alias("month"))
            .agg(((pl.col("r") + 1).product() - 1).alias("return"))
            .sort("year", "month"))


def monthly_heatmap(monthly: pl.DataFrame, title: str = "Monthly returns") -> go.Figure:
    years = sorted(monthly["year"].unique().to_list())
    z = np.full((len(years), 12), np.nan)
    for y, m, r in monthly.iter_rows():
        z[years.index(y), m - 1] = r
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 0.01
    text = [["" if np.isnan(v) else f"{v:.1%}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                "Dec"], y=[str(y) for y in years], zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, NEG], [0.5, MID], [1, POS]], text=text, texttemplate="%{text}",
        hovertemplate="%{y} %{x}: %{text}<extra></extra>", xgap=2, ygap=2,
        colorbar=dict(tickformat=".0%")))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, 40 + 28 * len(years) + 80, None)


def metrics_table(columns: dict[str, dict[str, float] | None]) -> pl.DataFrame:
    """One row per metric, one formatted column per source (None: not available)."""
    rows = []
    for key, label, kind in METRIC_ROWS:
        row = {"Metric": label}
        for name, values in columns.items():
            row[name] = format_metric(None if values is None else values.get(key), kind)
        rows.append(row)
    return pl.DataFrame(rows, schema={"Metric": pl.String, **{n: pl.String for n in columns}})


def fold_sharpe_chart(folds: list[int], train: list[float], validate: list[float],
                      buy_hold: list[float], title: str = "Sharpe by fold") -> go.Figure:
    """Grouped bars per fold: training, validation and buy-and-hold Sharpe."""
    fig = go.Figure()
    x = [f"Fold {i}" for i in folds]
    for name, y, color in (("Train", train, VIOLET), ("Validate", validate, BLUE),
                           ("Buy and hold (validate)", buy_hold, ORANGE)):
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker=dict(color=color, line_width=0),
                             hovertemplate="%{y:.2f}"))
    fig.add_hline(y=0, line=dict(color=INK2, width=1))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return _layout(fig, title, 380, "Sharpe")


def landscape_heatmap(grid: pl.DataFrame, window: str, chosen: dict[str, float],
                      limit: float, trials: pl.DataFrame | None = None, title: str = "",
                      log_x: bool = True) -> go.Figure:
    """Sharpe over a parameter grid (its first two columns) for one window.

    ``limit`` sets a symmetric colour range, so several heatmaps share a scale.
    The chosen parameters are starred; Optuna's trials, if given, are dots.
    """
    from backtester.optimise.landscape import axis_points, grid_matrix, sharpe_matrix
    xn, yn = grid.columns[0], grid.columns[1]
    xs, ys = axis_points(grid)
    z = sharpe_matrix(grid, f"{window}_sharpe").T                     # rows: y
    trades = grid_matrix(grid, f"{window}_trades").T
    label = grid_matrix(grid, "label").T
    fig = go.Figure(go.Heatmap(
        x=xs, y=ys, z=z, zmid=0, zmin=-limit, zmax=limit,
        colorscale=[[0, NEG], [0.5, MID], [1, POS]], xgap=1, ygap=1,
        customdata=np.dstack([label, trades]),
        hovertemplate=("%{customdata[0]}<br>Sharpe %{z:.2f}, %{customdata[1]} trades"
                       "<extra></extra>"),
        colorbar=dict(title="Sharpe", thickness=12)))
    if trials is not None and trials.height and {xn, yn} <= set(trials.columns):
        t = trials.filter(pl.col("state") == "complete")
        fig.add_trace(go.Scatter(
            x=t[xn], y=t[yn], mode="markers", name="Optuna trials",
            marker=dict(size=5, color="rgba(0,0,0,0)", line=dict(width=1, color=INK2)),
            hovertemplate=f"trial: {_label(xn)} %{{x:.4g}}, {_label(yn)} %{{y:.3g}}"
                          "<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[chosen[xn]], y=[chosen[yn]], mode="markers", name="chosen",
        marker=dict(symbol="star", size=16, color="#111111", line=dict(width=2, color="white")),
        hovertemplate=f"chosen: {_label(xn)} %{{x:.4g}}, {_label(yn)} %{{y:.3g}}"
                      "<extra></extra>"))
    if log_x:
        nice = [v for v in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
                if xs[0] * 0.9 <= v <= xs[-1] * 1.1]
        fig.update_xaxes(type="log", tickvals=nice, ticktext=[str(v) for v in nice])
    step = (ys[-1] - ys[0]) / max(1, len(ys) - 1)
    fig.update_yaxes(range=[ys[0] - step, ys[-1] + step])
    fig.update_layout(hovermode="closest", legend=dict(y=1.02))
    fig = _layout(fig, title, 420, None)
    fig.update_xaxes(title=_label(xn))
    fig.update_yaxes(title=_label(yn))
    return fig
