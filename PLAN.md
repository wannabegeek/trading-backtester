# Trading Backtester: Plan

An application for testing trading algorithms on stock and FX OHLC data at daily, 4-hour and hourly timeframes. Indicator parameters (for example an EMA's smoothing factor) are tuned with machine learning (PyTorch, or Optuna search). A reserve of recent data is locked away and never used for training or tuning.

**First milestone:** EMA crossover on one FX pair, taken through the whole pipeline: data, walk-forward folds, costs, the locked reserve, tracking and the dashboard.

---

## 1. Architecture

```
Data ──▶ Indicators ──▶ Strategy ──▶ Backtest engine ──▶ Optimiser
             ▲                                               │
             └──────────── tuned parameters ◀────────────────┘
                                   │
                                   ▼
                    Experiment tracking (MLflow) ──▶ Dashboard (Streamlit)
```

| Layer | Responsibility |
|---|---|
| Data | Fetch, clean, resample and store OHLC bars |
| Indicators | Pure, vectorised functions on PyTorch tensors |
| Strategy | Turn indicator values into a position from −1 to +1 |
| Backtest engine | Simulate fills and costs, and produce returns and trades |
| Optimiser | Tune parameters on the training folds and score them on validation |
| Tracking | Log every run, its parameters and its metrics |
| Dashboard | Show results and performance |

---

## 2. Data layer

- **Storage:** Parquet files, queried with DuckDB. Key every bar by `instrument`, `timeframe` and `timestamp` (UTC).
- **Timeframes:** ingest hourly bars and build the 4-hour and daily bars from them, so all three timeframes come from one source and line up.
- **FX sources (decided):**
  - **Primary: Dukascopy.** Free, no API key, tick-level data from 2003 for major pairs. Fetch it with a Python client (e.g. `dukascopy-python`), aggregate to hourly bid/ask bars, and store those.
  - **Secondary (later): OANDA v20 demo account.** Free practice-account API token, bid/ask candles from 2005. Used to check spread assumptions and for paper trading.
  - **Fallback: HistData.com.** Free 1-minute CSV files from 2000, for bulk downloads if Dukascopy is unavailable.
  - **Rejected for history:** yfinance (hourly limited to ~730 days, unofficial) and TraderMade free plan (hourly limited to ~2 months).
  - **Rule: one source per instrument.** Prices differ between providers, sometimes by many pips, so sources are never mixed within a backtest. Each bar records its `source`.
- **Stock sources (to decide):** Alpaca or Polygon. Free tiers often keep only a short history of hourly bars.
- **Cleaning:**
  - Adjust stock prices for splits and dividends.
  - Set a clear rule for FX weekend gaps and for the session used for daily bars.
  - Check for missing bars, duplicates and out-of-order timestamps.

---

## 3. Indicator library

- Write each indicator as a pure function on PyTorch tensors, so the same code serves training (with gradients) and evaluation.
- Starting set: SMA, EMA, **bias-corrected EMA**, RSI, MACD, ATR, Bollinger Bands.
- **Bias-corrected EMA:** `EMA_t / (1 − βᵗ)`, where β = 1 − α. This removes the drag towards zero at the start of the series (the same correction Adam uses).
- Tune the **smoothing factor α as a continuous value** rather than an integer period, so it can be optimised by gradient. Convert back to an equivalent period for reporting: `period ≈ 2/α − 1`.
- Unit-test each indicator against a reference implementation (e.g. pandas or TA-Lib) for the non-differentiable case.

---

## 4. Strategy layer

- A strategy maps indicator values to a target position in [−1, +1]. The choice of long-only or long/short is set per strategy.
- **Training mode:** soft positions (e.g. `tanh(k · signal)` or a sigmoid around a threshold), so gradients flow through.
- **Evaluation mode:** hard positions (−1, 0, +1) using the same parameters.
- Strategies plug in through a common interface, so new algorithms can be added without touching the engine.

---

## 5. Backtest engine

- **No look-ahead:** a signal formed at the close of bar *t* is filled at the open of bar *t+1*.
- **Costs:**
  - spread (per instrument, optionally varying by time of day)
  - commission
  - slippage
  - FX overnight financing (swap)
- The engine is vectorised for speed. A differentiable version (soft positions, smooth costs) is used for gradient training.
- **Outputs:** a per-bar return series, the position series and a trade log (entry, exit, size, P&L, costs).

---

## 6. Data splits and the locked reserve

Split strictly by time and never shuffle.

```
time ─────────────────────────────────────────────────────────────▶
Fold 1: [ train ......... ] gap [ validate ]
Fold 2:      [ train ......... ] gap [ validate ]
Fold 3:           [ train ......... ] gap [ validate ]      ║ LOCKED RESERVE ║
                                                            ║ last 12–18 mo. ║
```

- **Walk-forward folds:** train on one window, validate on the next, then roll both forward.
- **Gap (embargo):** at least the longest indicator lookback, so indicator warm-up can't leak information from training into validation.
- **Locked reserve:** the most recent 12–18 months of every instrument. Optionally hold back a few whole instruments too.
- **Enforced in code:**
  - The data loader refuses any bar after the reserve cutoff unless it's called with `holdout=True`.
  - Every `holdout=True` call is written to an append-only log (timestamp, strategy, parameters, git commit).
  - Aim to test each finished strategy on the reserve once.

---

## 7. Optimisation

Two routes, built side by side and compared:

1. **Gradient-based (PyTorch):** loss = −(risk-adjusted return), for example a differentiable Sharpe or Sortino with costs included. Optimise α, thresholds and similar continuous parameters.
2. **Black-box search (Optuna):** often better when there are only a few parameters, and it handles integer periods and hard rules directly.

Every strategy must beat these **baselines**:

- buy-and-hold
- random entries with the same trade frequency and holding period

---

## 8. Overfitting controls

- Log every run to MLflow: parameters, folds, metrics and git commit.
- Count the number of trials, and report a **deflated Sharpe ratio** to correct for how many parameter sets were tried.
- Prefer parameters that sit on a **broad plateau** of good results over a single sharp peak.
- Compare results across instruments and timeframes. A real edge rarely shows up on only one.

---

## 9. Results dashboard (Streamlit + Plotly)

| Page | Content |
|---|---|
| **Trades** | Candlestick chart with indicator overlays and buy/sell markers, shading where a position is open, and a timeframe switcher. A trade log below it jumps the chart to a selected trade. |
| **Performance** | Equity curve vs buy-and-hold, a drawdown chart, and a monthly-returns heatmap. |
| **Metrics** | Train / Validate / Reserve columns side by side: annualised return, Sharpe, Sortino, max drawdown, Calmar, win rate, profit factor, trade count, time in market, total costs. The gap between Train and Validate is the main sign of overfitting. |
| **Robustness** | Out-of-sample results per walk-forward fold, a parameter heatmap (e.g. fast vs slow EMA coloured by Sharpe), trial count and deflated Sharpe. |
| **Compare** | Runs ranked across algorithms and instruments, using validation results only. |
| **Reserve report** | Empty until a strategy is deliberately run on the reserve. Then it shows that single date-stamped result, and it can't be quietly re-run. |

---

## 10. Tech stack

- **Language:** Python 3.12+
- **Data:** Polars, DuckDB, Parquet
- **Modelling:** PyTorch, Optuna
- **Tracking:** MLflow
- **UI:** Streamlit, Plotly
- **Quality:** pytest, ruff, mypy, pre-commit

## 11. Proposed repository layout

```
backtester/
  data/          # fetchers, cleaning, resampling, storage, holdout guard
  indicators/    # EMA, bias-corrected EMA, RSI, MACD, ATR, ...
  strategies/    # strategy interface + implementations
  engine/        # vectorised + differentiable backtest, cost models
  optimise/      # PyTorch training loop, Optuna studies, walk-forward splitter
  metrics/       # Sharpe, Sortino, drawdown, deflated Sharpe, ...
  tracking/      # MLflow helpers, holdout access log
app/             # Streamlit dashboard
tests/
notebooks/
data/            # local Parquet store (git-ignored)
```

---

## 12. Milestones

1. **Foundations** ✅: repository scaffold, Dukascopy fetcher for one FX pair (e.g. EUR/USD), Parquet/DuckDB store, resampling, holdout guard with tests. Reserve cutoff set to 2025-07-01 in `config/settings.toml`.
2. **First strategy** ✅: EMA and bias-corrected EMA (differentiable, checked against pandas), crossover strategy with soft/hard positions, vectorised engine with costs and next-bar-open fills, trade log, buy-and-hold baseline, core metrics, `backtester.run` command.
3. **Validation** ✅: walk-forward splitter with gap (calendar windows, validation windows tiling the out-of-sample period, indicators warmed on earlier bars), Optuna optimisation re-tuned per fold, buy-and-hold and random-entry baselines, MLflow tracking (parent run + nested run per fold), `backtester.validate` command.
4. **Dashboard v1** ✅: Streamlit app (`streamlit run app/main.py`) that replays logged walk-forward runs from MLflow and checks them against the logged metrics; Trades (candles, EMAs, entries/exits, trade log with zoom, timeframe switcher), Performance (OOS equity vs buy-and-hold, drawdown, monthly heatmap) and Metrics (Train / Validate / Reserve, per-fold table) pages.
5. **Gradient route** ✅: `--method gradient` for EMA crossover and MACD: Adam on soft-position Sharpe after costs over the same search space as Optuna (sigmoid-mapped, so it can't leave it), multi-start, each end point scored with hard positions; logged with method, restarts, steps and lr; Method column on Compare; comparison runs on EURUSD.
6. **Robustness** ✅: probabilistic and deflated Sharpe ratios (per fold, over its Optuna trials; across runs on the Compare page), every trial logged to MLflow, parameter landscapes on a regular grid for train and validate with plateau and rank-correlation checks, Robustness and Compare dashboard pages.
7. **Breadth** (in progress): ✅ indicators (SMA, Bollinger, RSI, MACD, ATR, Donchian; checked against pandas); ✅ strategies MACD, RSI reversion, Bollinger reversion, Donchian breakout, with search spaces, `--strategy` / `--space` on `backtester.validate`, and replay, landscapes and indicator panels for any strategy in the dashboard; ⏳ FX majors (GBPUSD, USDJPY, AUDUSD, USDCHF, USDCAD, NZDUSD) downloading, walk-forwards of every strategy and timeframe run as each pair lands; stocks skipped for now (decided 2026-12-21).
8. **Reserve** (in progress): ✅ `backtester.reserve` (plan without touching the reserve; `--confirm` re-tunes on the window before the cutoff and trades the whole reserve; one test per strategy, instrument and timeframe, repeats need `--again` with a reason and are numbered), logged to MLflow with returns and trades; ✅ Reserve report page and Reserve column on Metrics, rebuilt from the log without loading reserve bars; ⏳ first reserve tests: none run yet.
9. **Naked Forex patterns** (built; study pending): ✅ zones from clustered swing points with a time-at-price confidence filter, stop-order entries with stop/target exits (conservative fills), six strategies (Kangaroo Tail, Big Shadow, Wammie/Moolah, Last Kiss, Big Belt, Trendy Kangaroo) with search spaces and `use_zones` / `use_density` controls, per-pair tuning with an equal-weight pooled verdict (`backtester.pooled`, Pooled page, reserve-candidate rule); ⏳ walk-forwards on the seven FX majors, 1d/4h/1h, and the controls. Spec: `docs/superpowers/specs/2026-12-21-naked-forex-patterns-design.md`.

## 13. Open decisions

- Which instruments to start with (FX pairs, stocks, or both)?
- Stocks data provider, and how much hourly history it offers. Skipped for now (2026-12-21); FX only. (FX: Dukascopy; an OANDA account may not be allowed under work trading restrictions.)
- Long-only or long/short?
- Reserve length: 12 or 18 months? Hold back whole instruments as well?
- Cost assumptions per instrument (spread, commission, swap).
