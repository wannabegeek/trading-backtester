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
7. **Breadth** (in progress): ✅ indicators (SMA, Bollinger, RSI, MACD, ATR, Donchian; checked against pandas); ✅ strategies MACD, RSI reversion, Bollinger reversion, Donchian breakout, with search spaces, `--strategy` / `--space` on `backtester.validate`, and replay, landscapes and indicator panels for any strategy in the dashboard; ✅ all seven FX majors downloaded and every strategy walked forward at 1d, 4h and 1h. **Result: no edge.** Pooled out-of-sample Sharpe over the seven pairs: Bollinger reversion 0.02 to 0.12, RSI reversion −0.41 to −0.06, MACD −0.75 to −0.32, Donchian breakout −0.67 to −0.32, EMA crossover −0.56 to −0.38; best deflated score 0.003; stocks skipped for now (decided 2026-12-21).
8. **Reserve** (in progress): ✅ `backtester.reserve` (plan without touching the reserve; `--confirm` re-tunes on the window before the cutoff and trades the whole reserve; one test per strategy, instrument and timeframe, repeats need `--again` with a reason and are numbered), logged to MLflow with returns and trades; ✅ Reserve report page and Reserve column on Metrics, rebuilt from the log without loading reserve bars; ⏳ first reserve tests: none run yet.
9. **Naked Forex patterns** (built and studied; findings below): ✅ zones from clustered swing points with a time-at-price confidence filter, stop-order entries with stop/target exits (conservative fills), six strategies (Kangaroo Tail, Big Shadow, Wammie/Moolah, Last Kiss, Big Belt, Trendy Kangaroo) with search spaces and `use_zones` / `use_density` controls, per-pair tuning with an equal-weight pooled verdict (`backtester.pooled`, Pooled page, reserve-candidate rule); ✅ walk-forwards on the seven FX majors, 1h and 4h (1d dropped: too few patterns per training window), minimum 5 trades per window, and the controls. Spec: `docs/superpowers/specs/2026-12-21-naked-forex-patterns-design.md`.
   - ✅ **Does confidence predict outcome? No** (see findings). For every out-of-sample pattern trade, compare zone confidence, zone touches, pattern size and stop distance (both relative to ATR) with the trade's result in R. Only if one predicts consistently across pairs is confidence-based position sizing worth building. Fixed-fractional risk sizing, as the book does it, is a separate, optional engine change.
   - ✅ **Scaled exits (requested 2026-12-22; steps 1–3 done, see findings).** Trades often turned just short of the target and then hit the stop, or hit the stop just before running through the target. That fits a crowded set-up, with others trading at or against the book's levels.
     1. *Check the effect first.* For each out-of-sample trade: how far toward the target it got before stopping out; whether it reached the target within `max_hold` bars after being stopped; how far past the target it went. Compare with the same stops and targets on random entries, because a random walk also produces near misses. The effect only counts if it beats that baseline.
     2. *Add a searched `exit_scale` dimension.* Log-scaled, 0.5–2.0, applied to every pattern and switched on with a `scale_exits` space flag, off by default so logged runs replay unchanged. Stop distance becomes `exit_scale` × the pattern's risk. Target distance becomes `exit_scale` × the distance to the zone target or the `target_r` fallback, so the reward-to-risk ratio is unchanged. The entry stays put. Below 1, the target sits short of the zone; above 1, it sits past it.
     3. *Walk-forward with and without scaling* on the same pairs and timeframes. `space_scale_exits` keeps them apart in the pooled summary. Report the scale each fold chose: a stable value on one side of 1 across pairs is the signal; a value that wanders is not. Watch the time-stop share, since wider exits push more trades to the 20-bar limit.
     4. Only if 3 shows something: separate stop and target scales, which change the ratio, as a follow-up. That costs one more searched dimension.
   - **Findings (2026-12-26).** Pooled out-of-sample Sharpe over the seven majors (pairs positive); no set-up is a reserve candidate (needs a deflated score of 0.95).

     | Pattern | Plain | Scaled exits | Break-even stop |
     |---|---|---|---|
     | Big Shadow 4h | 0.30 (4/7) | 0.84 (6/7), not repeatable | −0.49 (2/7) |
     | Big Shadow 1h | −0.52 (3/7) | 3 pairs only | 0.06 (3/7) |
     | Kangaroo Tail 1h | −0.54 (2/7) | 3 pairs only | −0.01 (4/7) |
     | Trendy Kangaroo 1h | −0.40 (1/7) | 3 pairs only | −0.28 (2/7) |
     | Last Kiss 4h / 1h | −0.56 (3/7) / −0.67 (1/7) | 3 pairs only | −0.50 (2/7) / −0.68 (1/7) |
     | Wammie/Moolah 4h / 1h | −0.48 (4/7) / −0.88 (1/7) | 3 pairs only | −0.03 (4/7) / −1.16 (1/7) |

     - *Too rare to judge:* Big Belt, and Kangaroo Tail and Trendy Kangaroo on 4h, mostly fail to reach 5 trades in a training window.
     - *Confidence* (first three pairs): rank correlation with the result in R is −0.09 to +0.10 for every pattern, and zone touches do no better. Confidence-based sizing is not worth building. Wider stops looked better only because the spread is a smaller share of the risk; before costs that disappears.
     - *Near misses* (first three pairs) are about as common as for random entries with the same stops and targets, so there is no sign of crowding around the book's levels.
     - *Skipping tight stops* (`skip_tight`, first three pairs): no consistent gain, and the chosen threshold wandered over its whole range.
     - *Break-even stop* (`breakeven`): on the same setups it changes the average trade by under 0.04R before costs, in either direction. It saves some losers and gives up some winners.
     - *Big Shadow 4h with scaled exits* looked like a lead (174 trades, deflated score 0.31; 0.44 against 0.22 plain on the four pairs not used to find it) but **failed the stability check and is dropped**. Re-run on all seven pairs with 20 new search seeds and nothing else changed, the median pooled Sharpe is −0.15 (range −0.81 to 0.47) against −0.18 plain, and scaled beats plain on 10 of 20 seeds. The pass mark, set beforehand, was a median of at least 0.5 and 15 of 20. No new seed reached the original 0.84. No reserve test.
     - *Lesson:* the table above uses one search seed per run. For Big Shadow 4h the seed alone moves the pooled Sharpe by 0.4 or more either way, so differences of that size between columns mean nothing. From now on, repeat any promising result over about 20 widely spaced seeds (folds use seed + fold number) and judge it by the median, before calling it a lead.

10. **Time-of-day effects** ✅ (built and studied 2026-12-26): three fixed rules from two papers, nothing tuned, judged once on the pooled majors, 2010 to Jun 2025, against a pass mark set beforehand (`python -m backtester.sessions_study`). **Result: all three fail after costs; no reserve candidate.** Spec: `docs/superpowers/specs/2026-12-26-time-of-day-design.md`.

    | Rule | Pooled Sharpe before costs | After costs | Pairs profitable after costs |
    |---|---|---|---|
    | Home hours | 0.22 | −1.08 | 2/6 |
    | Tokyo fix | 1.32 | −1.98 | 0/7 |
    | European fixes | 0.73 | −0.79 | 2/7 |

    - Both fix effects show up before costs, but costs of 4% to 15% a year per pair are larger. The fixes paper's data overlaps ours to 2019, so this is weak confirmation of the effect.
    - EURUSD, the cheapest pair, is the one that stands out after costs: Sharpe 0.71 on the European fixes and 0.59 on home hours, which are largely the same trade. It is the best of 20 pair and rule results, and scores about 0.81 against a needed 0.95 once that is allowed for. An observation, not a lead: it was picked after seeing the results.
    - The comparison with shifted hours and the relative-volume check were not run, because no rule passed the other lines.

11. **Currency ranking** ✅ (built and studied 2026-12-27): each month, buy the top three and sell the bottom three of eight currencies, ranked by interest rate (carry), by 12-month return (momentum), or half of each. Nothing tuned; judged once on Feb 2000 to Jun 2025 against a pass mark set beforehand (`python -m backtester.data.macro`, then `python -m backtester.ranking_study`). **Result: all three fail; no reserve candidate.** Spec: `docs/superpowers/specs/2026-12-27-currency-ranking-design.md`.

    | Rule | Sharpe before costs | After costs | Net % a year | Largest fall | First / second half, net % a year |
    |---|---|---|---|---|---|
    | Carry | 0.29 | 0.18 | 1.49 | 35% | 3.12 / −0.12 |
    | Momentum | 0.04 | −0.09 | −0.68 | 44% | 0.94 / −2.30 |
    | Both | 0.24 | 0.12 | 0.66 | 26% | 2.27 / −0.93 |

    - Costs don't decide this one: even before any costs, no rule reaches the Sharpe of 0.5 it needs. Spreads and slippage took under 0.1% a year; the assumed 0.5% broker's cut took 0.6% to 0.9%.
    - Carry earned 2.8% a year in interest and lost 0.5% on exchange rates. It lost 29% from August 2008 to January 2009, when momentum gained 13%. Combining them reduced the largest fall but not enough to pass.
    - All three did worse in the second half, from October 2012. Carry has been about flat since 2011 (0.09% a year).
    - A separate script reproduced carry's total net return to eight decimal places.

12. **Volume at support and resistance zones** ✅ (built and studied 2026-12-27; Tom's idea): when price enters a zone, does heavy volume tell real support from people getting out? Hourly bars, seven majors, 2010 to Jun 2025, fixed definitions, judged once against a pass mark set beforehand (`python -m backtester.zone_volume_study`). **Result: all three questions fail.** Spec: `docs/superpowers/specs/2026-12-27-zone-volume-design.md`.

    Average result per trade in ATRs, after costs. "Normal" is adjusted to the same mix of bar sizes. Confidence needed: 98.3%.

    | Question | Heavy entries | Heavy volume | Normal volume | Confidence heavy is better | Pairs better |
    |---|---|---|---|---|---|
    | Reversal over 24 bars after a rejection | 1,168 | −0.229 | −0.091 | 15% | 3/7 |
    | Return to the 50-hour EMA after a rejection | 334 | −0.003 | −0.038 | 61% | 3/7 |
    | Continuation over 24 bars after a breakdown | 866 | −0.031 | −0.160 | 77% | 4/7 |

    - The EMA trades reached the target about as often on heavy volume (40%) as on normal (39%). They made a little before costs (0.10 and 0.07 ATR), which costs of about 0.1 ATR used up.
    - Differences change sign from pair to pair and year to year, as noise would. Picking out the good pairs afterwards would be search luck.
    - *What this can't rule out:* judging by the spread of results, only a difference of about 0.4 to 0.5 ATR would have been found reliably. The spec's guess of a third was slightly optimistic. The volume is also one provider's.
    - The 2003 to 2009 check was not run, because nothing passed. Those years are still unused.
    - A separate script gave the same entry counts and the same EMA averages.
    - *Follow-up (exploration only, a throwaway script on the same 2010 to Jun 2025 data):* could stop and target sizes profit from a bigger move after a zone entry? No.
        - The average move over the next 24 bars was 2.89 ATR, against 2.83 after ordinary bars of the same pair, hour, size and volume type (+2%). For heavy volume alone it was 2.80 against 2.79. Costs are about 0.1 ATR.
        - Stops of 1, 1.5, 2 and 3 ATR with targets of 0.5, 1, 2 and 3 times the stop, trading the way the entry bar closed: all 32 combinations lost 0.10 to 0.18 ATR per trade. On heavy volume alone 31 of 32 lost, and the other made 0.006 with a margin of error of about 0.16.
        - Not covered: trailing stops, and bars that closed inside the zone.

13. **Bitcoin trend rule** ✅ (built and studied 2026-12-28): hold bitcoin when it is above its 200-day average, otherwise cash. Is that better than simply holding it? Bitstamp hourly prices, Jan 2013 to Jun 2025, 0.30% cost per side (assumed), judged once against a pass mark set beforehand (`python -m backtester.bitcoin_trend_study`). **Result: fails, meeting two of five lines.** Spec: `docs/superpowers/specs/2026-12-28-bitcoin-trend-design.md`.

    | Line | Rule | Holding | Needed | Met |
    |---|---|---|---|---|
    | Sharpe | 1.36 | 1.31 | 95% confidence it is higher (got 60%) | No |
    | Worst fall | 71% | 85% | at most two thirds of holding's (57%) | No |
    | Sharpe, first half / second half | 1.67 / 0.96 | 1.48 / 1.13 | higher in both | No |
    | Sharpe at double costs | 1.33 | 1.31 | higher | Yes |
    | Sharpe on ether (from Mar 2018) | 0.73 | 0.60 | higher | Yes |

    - The rule turned 1 into 4,736 and holding turned 1 into 8,071. Most of both came from 2013 and 2017, so neither says much about the future.
    - It helped in the falling years (2014: −47% against −56%; 2018: −55% against −73%; 2022: 0% against −64%) and lost ground in the recoveries and in 2021 (−26% against +59%). It made 85 trades and held bitcoin 63% of the time.
    - Averages of 100, 150, 250 and 300 days gave Sharpes of 1.49, 1.46, 1.33 and 1.36. For information only: picking the best afterwards would be search luck.
    - *What this can't rule out:* a modest improvement. Only a Sharpe about 0.5 better than holding would have been found reliably.
    - Data checks: no hours missing from the source; daily closes differ from Coinbase's by a median of 0.03% since 2016, up to 6% on single days in 2017. Bitstamp's outage in January 2015 (4.5 days) is handled as no trading.
    - A separate script reproduced the Sharpes, falls, totals and trade counts for bitcoin at both cost levels and for ether.

14. **Indicator strategies on bitcoin** ✅ (built and studied 2026-12-28): do the five strategies already tested on forex beat simply holding bitcoin? Long or cash, re-tuned each year on the four years before, 20 searches per try, 0.30% cost per side (assumed), July 2017 to June 2025, judged once against a pass mark set beforehand (`python -m backtester.bitcoin_indicators_study`). **Result: none of the ten tries passes.** Spec: `docs/superpowers/specs/2026-12-28-bitcoin-indicators-design.md`.

    Holding: Sharpe 1.02 (1.21 then 0.78 by half), worst fall 83%. Confidence needed: 99.5%. Worst fall allowed: 56%.

    | Strategy | Bars | Sharpe | Confidence | Halves | Double costs (holding 1.02) | Worst fall | Ether, rule / holding | Lines met |
    |---|---|---|---|---|---|---|---|---|
    | EMA crossover | 1d | 1.09 | 60% | 1.50 / 0.54 | 0.92 | 73% | 0.88 / 1.00 | 0 |
    | MACD | 1d | 1.15 | 74% | 1.46 / 0.75 | 1.03 | 70% | 1.04 / 1.00 | 2 |
    | Donchian breakout | 1d | 1.10 | 59% | 1.45 / 0.64 | 1.02 (just below) | 55% | 1.16 / 1.00 | 2 |
    | RSI reversion | 1d | 0.35 | 4% | 0.32 / 0.40 | 0.21 | 37% | 0.20 / 1.00 | 1 |
    | Bollinger reversion | 1d | 0.26 | 1% | 0.14 / 0.45 | 0.17 | 57% | 0.05 / 1.00 | 0 |
    | EMA crossover | 4h | 1.15 | 70% | 1.38 / 0.86 | 0.97 | 60% | 0.87 / 0.72 | 2 |
    | MACD | 4h | 0.96 | 38% | 1.33 / 0.44 | 0.74 | 69% | 0.67 / 0.72 | 0 |
    | Donchian breakout | 4h | 0.96 | 38% | 1.28 / 0.52 | 0.77 | 46% | 1.07 / 0.72 | 2 |
    | RSI reversion | 4h | −0.01 | 1% | −0.18 / 0.23 | −0.12 | 63% | −0.10 / 0.72 | 0 |
    | Bollinger reversion | 4h | 0.12 | 0% | −0.01 / 0.34 | 0.03 | 67% | −0.33 / 0.72 | 0 |

    - The trend strategies (EMA, MACD, Donchian) came out close to holding, as the 200-day rule did. They lost much less in 2018, somewhat less in 2022, and lagged in nearly every rising year. Five of the six were behind holding in the second half.
    - Buying dips (RSI, Bollinger) did far worse than holding on both timeframes, before costs as well as after.
    - Nothing made more money: holding turned 1 into 43, the best try (EMA crossover, 4h) into 36.
    - Donchian breakout had the smaller falls and beat holding on ether on both timeframes. An observation, not a lead: it was picked after seeing the results, and it was no better than holding for risk on bitcoin.
    - *What this can't rule out:* a modest improvement. Only a Sharpe about 0.8 better than holding would have been found reliably.
    - *Volume at support on bitcoin: not built.* A 0.60% round trip is 0.74 of a typical hourly ATR on bitcoin and 0.58 on ether, against about 0.1 on forex, where heavy volume changed results by at most about 0.14 ATR.
    - *1h bars: left out.* The median hourly move is 0.27% and 23% of hours move more than the 0.60% round trip, against 46% of 4-hour bars and 76% of days.
    - Checks: on made-up random prices none of 1,500 tries passed. A separate script reproduced the EMA, Donchian and Bollinger results on both timeframes, for bitcoin at both cost levels and for ether. MACD and RSI were checked separately only on made-up prices, by the reviewer. The reserve is untouched.

15. **Following trends across many coins** ✅ (built and studied 2026-12-29): a published rule (Zarattini, Pagani and Barbon, 2025) that follows price breakouts over nine lengths, on the 20 most traded coins each month. Is that better than holding the same coins at the same sizes? Binance's free archive, including collapsed coins, Jan 2020 to Jun 2025, 0.30% cost per side (assumed), nothing tuned, judged once against a pass mark set beforehand (`python -m backtester.data.coins`, then `python -m backtester.crypto_trends_study`). **Result: fails, meeting three of six lines.** Spec: `docs/superpowers/specs/2026-12-29-crypto-trends-design.md`.

    | Line | Rule | Compared with | Needed | Met |
    |---|---|---|---|---|
    | Sharpe, against holding the same coins | 1.00 | 0.78 | 95% confidence it is higher (got 80%) | No |
    | Sharpe, against holding bitcoin alone | 1.00 | 1.17 | higher | No |
    | Worst fall, volatility matched | 14.2% | 14.4% | at most two thirds (9.6%) | No |
    | Sharpe, first half / second half | 1.17 / 0.81 | 0.75 / 0.81 | higher in both (second only just: 0.810 against 0.807) | Yes |
    | Sharpe at double costs | 0.84 | 0.75 | higher | Yes |
    | Sharpe without the best coin (TRX) | 0.91 | 0.73 | higher | Yes |

    - The rule turned 1 into 1.53, holding the coins 2.07, and bitcoin alone 4.60 (all sized to volatility, so mostly in cash: 9%, 25% and 44% invested on average).
    - It lost less in 2022 (−7% against −27% for holding and −32% for bitcoin) and gained less than holding in every rising year. Its smaller falls come from holding less: once volatility is matched they are the same.
    - The paper reports a Sharpe of 1.57 from 2015 at 0.10% costs. At that cost we get 1.10 from 2020. The periods, prices and coins differ, so this doesn't show the paper is wrong.
    - For information only: 10 and 30 coins gave 1.25 and 1.03, against 0.98 and 0.74 for holding. Single lengths ran from 0.60 (250 days) to 1.30 (20 days). Picking the best afterwards would be search luck.
    - *What this can't rule out:* a modest improvement. Only a Sharpe about 0.9 to 1.0 better than holding would have been found reliably, and the gap here was 0.22.
    - Changed during the build, before any results: a coin over its whole share is always cut back (no borrowing), and bitcoin alone is never dropped for being quiet.
    - Checks: 0 of 400 made-up markets without trends passed. A separate script reproduced the Sharpes, falls and totals for the rule and holding at both cost levels, and for bitcoin. The reserve is untouched.

## 13. Open decisions

- Which instruments to start with (FX pairs, stocks, or both)?
- Stocks data provider, and how much hourly history it offers. Skipped for now (2026-12-21); FX only. (FX: Dukascopy; an OANDA account may not be allowed under work trading restrictions.)
- Long-only or long/short?
- Reserve length: 12 or 18 months? Hold back whole instruments as well?
- Cost assumptions per instrument (spread, commission, swap).
