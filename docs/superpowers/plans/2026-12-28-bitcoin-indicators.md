# Bitcoin Indicators Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pass or fail for each of five indicator strategies, on daily and 4-hour bitcoin, against simply holding it.

**Architecture:** `crypto.py` gains midnight-UTC bars. `bitcoin_indicators.py` tunes each year, joins the yearly positions and returns daily results as the existing `TrendRun`. `bitcoin_indicators_study.py` applies the pass mark with the existing `judge`, prints and logs. The search and engine are unchanged.

**Tech Stack:** Python, NumPy, Polars, PyTorch, Optuna, MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-28-bitcoin-indicators-design.md`

## Global Constraints

- `.venv/bin/pytest -q` and `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- **Do not commit or push**; Tom asks for that explicitly. Tasks end with a checkpoint.
- Never use `holdout=True`. Never load or print a bar on or after 2025-07-01.
- **No strategy runs on real data before Task 4.** Tests use made-up data. Once Task 4's run starts, the definitions and pass mark are frozen.
- Constants: 5 strategies, `1d` and `4h`; long or cash; default search ranges; 100 trials; 20 seeds; at least 10 trades; training 4 years; gap 250 bars; judged 2017-07-01 to 2025-06-30, ether from 2018-07-01 on `4h` and 2020-07-01 on `1d` (see spec); cost 0.0030 per side, double 0.0060; confidence 0.995; worst fall ratio 2/3; 10,000 resamples of 90-day blocks.

## Decisions the spec leaves open

- **Bars:** built only from hours with trades, so a bar opens at its first real trade. A bar with no trades is left out, so an order waits for the next one.
- **Years:** July to June. A year's settings decide every position filled in that year, including the one decided at the last close of June.
- **Training window:** ends 250 bars before the year's first decision, and starts four calendar years before that.
- **Joining years:** each seed's yearly positions are joined and run through the engine once, so a position that changes at a year end pays its cost.
- **Indicators** see all earlier history of their own market.
- **Last day:** valued at the final close.
- **Daily returns:** 4-hour returns compounded by UTC day. A day with no bar returns zero.
- **Twenty seeds:** equal money in each at the start, then left alone, so there are no hidden rebalancing costs. Seeds are `1000 * k + year index`.
- **Holding** goes through the same engine and pays the cost once.

## Review Focus

1. **Later prices leaking in**, especially at year ends and in 4-hour and daily bars (Tasks 1 and 2).
2. **Costs lost where years join** (Task 2).
3. **Ether influencing tuning** (Task 2).
4. **Different periods compared:** every try and holding must cover the same days (Task 2).
5. **A rising market alone** must not produce a pass (Task 3).

---

### Task 1: Midnight-UTC bars

**Files:** Modify `backtester/data/crypto.py`; test `tests/test_crypto.py`

**Produces:** `def crypto_market(bars: pl.DataFrame, instrument: str, timeframe: str) -> Market`, for `"4h"` and `"1d"`. The spread is zero. One extra closing bar sits at the end, with every price equal to the final close, so the last real bar can be valued.

- [ ] **Step 1: Write failing tests:** `test_bars_add_up` (open, high, low and close by hand, both timeframes), `test_bars_start_at_midnight_utc` (including a US clock change), `test_empty_first_hour` (opens at the first real trade), `test_empty_bar_left_out`, `test_closing_bar`, `test_other_timeframes_refused`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_crypto.py -q`. Expected: the new tests fail, name not found.
- [ ] **Step 3: Implement** `crypto_market`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 2: Yearly tuning and daily returns

**Files:** Create `backtester/bitcoin_indicators.py`; test `tests/test_bitcoin_indicators.py`

**Interfaces:** consumes `crypto_market`, `optimise`, `make_space`, `run_backtest`, `TrendRun`. Produces:

```python
STRATEGIES = ("ema_crossover", "macd", "rsi_reversion", "bollinger_reversion", "donchian_breakout")
TIMEFRAMES = ("1d", "4h")
YEARS = tuple(range(2017, 2025))    # each starts 1 July

Settings = dict[tuple[int, int], dict | None]     # (seed number, year) -> parameters, None = cash

def tune(market: Market, strategy: str, years=YEARS, seeds: int = 20,
         trials: int = 100, workers: int = 8) -> Settings
def replay(market: Market, strategy: str, settings: Settings, years=YEARS,
           cost: float = COST) -> tuple[TrendRun, list[TrendRun]]   # combined, each seed
```

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_training_ends_before_gap` | changing prices from 250 bars before a year onwards leaves its settings unchanged |
| `test_positions_ignore_later_prices` | changing prices after a close leaves positions up to that close unchanged |
| `test_year_boundary` | the 30 June decision uses the new year's settings |
| `test_cost_where_years_join` | in at one year's end and out in the next pays one selling cost |
| `test_matches_engine` | one seed with the same settings every year equals a single engine run, to 1e-12 |
| `test_seeds_split_money` | the combined run equals the average of the seeds' account values |
| `test_same_days` | daily and 4-hour runs, and holding, all cover 2017-07-01 to 2025-06-30, 2,922 days |
| `test_hold_pays_once` | holding equals the price change, less one cost |
| `test_failed_search_is_cash` | a search with too few trades gives `None` and a year of zero returns |
| `test_never_short` | no position is below 0 or above 1 |
| `test_repeatable` | 1 worker and 4 workers give identical settings |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_bitcoin_indicators.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `bitcoin_indicators.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 3: Pass mark and logging

**Files:** Modify `backtester/bitcoin_trend_study.py` (`judge` gains `min_confidence: float = MIN_CONFIDENCE`); create `backtester/bitcoin_indicators_study.py`; tests `tests/test_bitcoin_trend_study.py`, `tests/test_bitcoin_indicators_study.py`

**Interfaces:** consumes `tune`, `replay`, `judge`. Produces `EXPERIMENT = "bitcoin_indicators_study"`, `MIN_CONFIDENCE = 0.995`, and `main(argv=None) -> int` with `--no-track` as its only option.

- For each try: tune on bitcoin, then replay the same settings at normal cost, double cost and zero cost, and on ether.
- Prints the pass mark for all ten, then the information the spec lists. Logs one MLflow run per try, with daily returns and chosen settings as CSV files. The settings are also saved with `--no-track`, so the cross-check can use them.

- [ ] **Step 1: Write failing tests:** `test_confidence_threshold` (0.995 passes, 0.9949 fails; the old study still uses 0.95), `test_main_judges_right_runs` (each line gets its own run; ether gets bitcoin's settings), `test_ether_never_tuned`, `test_rising_market_alone_fails`, `test_planted_trend_passes`, `test_logged_apart`, `test_main_options`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_bitcoin_indicators_study.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** the study.
- [ ] **Step 4: Run** both study test files and ruff. Expected: all pass.
- [ ] **Step 5: Random prices:** in a scratch script, run the whole process with fewer seeds and trials on many made-up histories. Expected: `beats_holding` passes for about 0.5% of tries or fewer, allowing for the number of histories.
- [ ] **Step 6: Break on purpose**, one at a time, from a passing start: the gap, the year boundary, the joining cost, the empty-bar rule, the confidence threshold, ether's settings, the double cost. Expected: at least one test fails for each. Restore after each.

### Task 4: Review, single real run, record

- [ ] **Step 1:** Full test suite and ruff. Expected: all pass.
- [ ] **Step 2:** One fresh reviewer checks the changes against the spec, this plan and the Review Focus list, on made-up data only. Fix Critical and Important findings test-first, then rerun the full suite.
- [ ] **Step 3:** Run `python -m backtester.bitcoin_indicators_study` once. No new download is needed.
- [ ] **Step 4:** A separate short script that shares only the hourly loader recalculates Sharpes and totals from the saved settings, for at least one trend and one reversion strategy. If a bug turns up after the run, report both results.
- [ ] **Step 5:** Confirm `data/holdout_access.jsonl` still doesn't exist. Add the results and the volume cost check to `PLAN.md` as milestone 14, update the spec's status, report to Tom and ask about committing.
