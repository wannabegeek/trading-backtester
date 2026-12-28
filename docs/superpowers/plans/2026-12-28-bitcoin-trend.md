# Bitcoin Trend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A yes or no to whether holding bitcoin only above its 200-day average beats buying and holding, after costs and for the risk taken.

**Architecture:** `data/crypto.py` downloads and loads hourly bars behind the reserve guard. `bitcoin_trend.py` turns them into daily returns for the rule and for holding. `bitcoin_trend_study.py` applies the pass mark, prints and logs. The hourly engine is unchanged.

**Tech Stack:** Python, NumPy, Polars, urllib, MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-28-bitcoin-trend-design.md`

## Global Constraints

- `.venv/bin/pytest -q` and `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- **Do not commit or push**; Tom asks for that explicitly. Tasks end with a checkpoint.
- Never use `holdout=True`. Never request, save or print a bar on or after 2025-07-01.
- **No return is calculated on real data before Task 4.** Tests use made-up data. Once Task 4's run starts, the rule and pass mark are frozen.
- Constants: average 200 days; decide 00:00 UTC, trade from 01:00; cost 0.0030 per side; judged 2013-01-01 to 2025-06-30; 10,000 resamples of 90-day blocks; confidence 0.95; worst fall ratio 2/3; double cost 0.0060. Information only: 100, 150, 250, 300 days.

## Decisions the spec leaves open

- **Daily close:** the last real trade before 00:00 UTC. A day with no trades repeats the previous close.
- **Trade price:** the open of the first hour with volume from 01:00 to 23:00 that day. If there is none, nothing trades and the next day decides afresh.
- **Exactly on the average** counts as not above: cash.
- **Daily return:** midnight to midnight, so a day with a trade is part old position, part new.
- **Costs:** buying turns cash `C` into `C * (1 - cost) / price` coins; selling `U` coins gives `U * price * (1 - cost)`.
- **Holding** buys at the first possible trade time on day one, pays once, and is never sold.
- **Sharpe:** mean over standard deviation of daily returns, times the square root of 365, with no interest rate taken off.
- **Resampling:** circular 90-day blocks, the same days for both. Confidence is the share of resamples where the rule's Sharpe is higher.
- **Halves:** the first and second half of the days judged. Positions carry across.
- **Ether:** starts on the first midnight with 200 daily closes, at the normal cost.

## Review Focus

1. **Later prices leaking in.** The midnight decision must not use the hour starting at midnight (Task 2).
2. **Outages and empty hours.** Bitstamp fills empty hours with a flat price and zero volume; these must never be traded (Tasks 1 and 2).
3. **Incomplete downloads.** A failed or short page must not leave a silent hole (Task 1).
4. **Holding treated unfairly.** Same start, same price source, same cost as the rule (Task 2).
5. **A rising market alone** must not produce a pass (Task 3).

---

### Task 1: Download and load hourly bars

**Files:** Create `backtester/data/crypto.py`; test `tests/test_crypto.py`

**Interfaces (produces):**

```python
MARKETS = {"BTCUSD": datetime(2012, 1, 1, tzinfo=UTC), "ETHUSD": datetime(2017, 8, 17, tzinfo=UTC)}

def download(market: str, settings: Settings, get: Callable[[str], bytes] = _get) -> None
def load_crypto(market: str, settings: Settings | None = None) -> pl.DataFrame
    # timestamp (UTC, hour start), open, high, low, close, volume; one row per hour
def compare_closes(ours: pl.DataFrame, other: pl.DataFrame) -> pl.DataFrame
    # date, ours, other, diff_pct
```

- Source: `https://www.bitstamp.net/api/v2/ohlc/{pair}/?step=3600&limit=1000&start=...&end=...`, one page at a time, with a short pause and up to three retries. Generic client name; no personal details.
- Files: `data/crypto/{market}.parquet` (git-ignored), written only when complete.
- Hours missing from the source are added as empty: previous close, zero volume.
- `python -m backtester.data.crypto` downloads both markets, then prints coverage, empty hours by year and the longest gap. It also fetches Coinbase daily BTC closes from 2016 and prints the largest differences. It prints no returns.

- [ ] **Step 1: Write failing tests:** `test_pages_joined` (page edges neither repeated nor lost), `test_never_asks_past_cutoff` (every URL's `end` is before 2025-07-01), `test_reserved_rows_dropped` (on saving and on loading), `test_missing_hours_filled`, `test_short_download_raises_and_keeps_old_file`, `test_retry_then_fail`, `test_reserved_market_refused`, `test_bad_prices_rejected` (zero, negative, or high below low), `test_compare_closes`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_crypto.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `crypto.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 2: The rule and its returns

**Files:** Create `backtester/bitcoin_trend.py`; test `tests/test_bitcoin_trend.py`

**Interfaces:** consumes the `load_crypto` frame. Produces:

```python
DAYS, COST = 200, 0.0030

@dataclass
class TrendRun:
    dates: list[date]
    rule: np.ndarray      # daily returns after costs
    hold: np.ndarray
    held: np.ndarray      # share of each day in the coin
    trades: int

def run_trend(bars: pl.DataFrame, start: date | None = None,
              days: int = DAYS, cost: float = COST) -> TrendRun
    # start=None: the first midnight with `days` closes
```

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_by_hand` | a small case with a 3-day average, a buy and a sell matches hand-worked returns to 1e-12 |
| `test_ignores_later_prices` | changing every bar from midnight on leaves that day's decision unchanged |
| `test_trades_at_one` | the fill is the 01:00 open, not the midnight price |
| `test_empty_hours` | an empty 01:00 fills at the next hour with volume; a whole empty day doesn't trade |
| `test_equal_is_cash` | a price exactly on the average holds cash |
| `test_costs_only_on_change` | no cost on days without a trade; doubling the cost changes only trade days |
| `test_hold_pays_once` | holding equals the price change from its fill, less one cost |
| `test_always_above_equals_hold` | in a steadily rising market the two are identical |
| `test_too_little_history` | a start without enough earlier closes raises an error |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_bitcoin_trend.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `bitcoin_trend.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 3: Pass mark and logging

**Files:** Create `backtester/bitcoin_trend_study.py`; test `tests/test_bitcoin_trend_study.py`

**Interfaces:** consumes `run_trend`, `load_crypto`. Produces:

```python
EXPERIMENT = "bitcoin_trend_study"
LINES = ("beats_holding", "smaller_fall", "halves", "double_costs", "ether")

def sharpe(returns: np.ndarray) -> float
def worst_fall(returns: np.ndarray) -> float       # positive fraction, daily values
def confidence(rule: np.ndarray, hold: np.ndarray, seed: int = 0) -> float
def judge(btc: TrendRun, btc_double: TrendRun, eth: TrendRun) -> Verdict
    # figures, lines: dict[str, bool], passed: every line true
def main(argv=None) -> int                         # only option: --no-track
```

- A figure that isn't a number fails its line. A rule that never trades has no Sharpe, so it fails.
- Printed as information: both by year, trades, share of time held, total returns, other averages.
- Logging follows `ranking_study.log_study`, with daily returns as a CSV.

- [ ] **Step 1: Write failing tests:** `test_each_line_alone` (five cases, each failing exactly one line), `test_thresholds` (confidence 0.95 passes, 0.9499 fails; fall ratio exactly 2/3 passes), `test_worst_fall_by_hand` (including a fall on day one), `test_confidence_repeatable`, `test_same_days_resampled` (identical series never beat each other), `test_rising_market_alone_fails`, `test_planted_trend_passes` (long made-up booms and crashes), `test_random_prices_rarely_pass` (`beats_holding` passes at most 8% of 300 made-up random histories, and the full mark less often), `test_not_a_number_fails`, `test_logged_apart`, `test_main_options` (only `--no-track`).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_bitcoin_trend_study.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `bitcoin_trend_study.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.
- [ ] **Step 5: Break on purpose**, one at a time, from a passing start: each pass line, the midnight cut-off, the 01:00 delay, the empty-hour check, the paired resampling, the cost on selling. Expected: at least one test fails for each. Restore after each.

### Task 4: Review, single real run, record

- [ ] **Step 1:** Full test suite and ruff. Expected: all pass.
- [ ] **Step 2:** One fresh reviewer checks the changes against the spec, this plan and the Review Focus list, on made-up data only. Fix Critical and Important findings test-first, then rerun the full suite.
- [ ] **Step 3:** Download the real data and check coverage, gaps and the Coinbase comparison. If the data looks wrong, stop and tell Tom before any return is calculated.
- [ ] **Step 4:** Run `python -m backtester.bitcoin_trend_study` once.
- [ ] **Step 5:** A separate short script that shares only the loader recalculates the rule's total return and Sharpe. If a bug turns up after the run, report both results.
- [ ] **Step 6:** Confirm `data/holdout_access.jsonl` still doesn't exist. Add the results to `PLAN.md` as milestone 13, update the spec's status, report to Tom and ask about committing.
