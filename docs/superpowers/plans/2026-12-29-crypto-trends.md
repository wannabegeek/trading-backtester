# Crypto Trends Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pass or fail for a published trend rule across about 20 coins, against holding the same coins.

**Architecture:** `data/coins.py` downloads and cleans Binance's daily archive. `crypto_trends.py` picks coins, computes signals and runs one portfolio simulator, used for the rule, for holding and for bitcoin alone. `crypto_trends_study.py` applies the pass mark, prints and logs.

**Tech Stack:** Python, NumPy, Polars, MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-29-crypto-trends-design.md`

## Global Constraints

- `.venv/bin/pytest -q` and `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- Work on a new local branch, `crypto-trends`. **Do not commit or push**; Tom asks for that explicitly. Tasks end with a checkpoint.
- Never use `holdout=True`. Never request, load or print a price on or after 2025-07-01.
- **No signal or portfolio runs on real data before Task 5.** Tests use made-up data. Once Task 5's run starts, the definitions, the excluded list and the pass mark are frozen.
- Constants: lengths 5, 10, 20, 30, 60, 90, 150, 250, 360; volatility 90 days, target 25%, most 100%; 20 coins; 365 days of history; median volume $2 million to enter and $1 million to stay; median daily move 0.5%; resize threshold 20%; cost 0.0030 per side, double 0.0060; judged 2020-01-01 to 2025-06-30; confidence 0.95; worst fall ratio 2/3; 10,000 resamples of 90-day blocks.

## Decisions the spec leaves open

- **Timing:** signals, sizes, drops and month-end choices use closes up to day *t*. Trades fill at the open of day *t+1*. Accounts are valued at each close.
- **Volume** is the archive's dollar (USDT) volume. Yearly volatility uses 365 days.
- **Signals** use a coin's whole history, chosen or not, so a coin picked mid-trend is bought at once, as in the paper.
- **Money:** each chosen coin's twentieth grows or shrinks on its own during the month. At month end all of it is pooled and split again. A coin that stays trades only the difference.
- **Resizing:** if any of the nine signals changed, trade to target. Otherwise trade only when the holding is more than 20% away from target, measured against the target. This also applies at month end.
- **Never borrows:** a purchase is cut back so its cost fits in the coin's share. A holding worth more than its whole share is always cut back, whatever the 20% rule says (added during the build: at month end, one coin could otherwise be overfull while others were topped up).
- **Dropped coins** can return only at a later month end.
- **No trades that day:** the order waits. If the coin never trades again, it is sold at its last close, at cost, on that day.
- **Holding** is the same simulator with every signal set to 1. **Bitcoin alone** is that with one coin and one share, and without the drop rules, because the spec says simply "holding bitcoin" (settled after review, before the run).
- **Removing the best coin:** the coin with the largest total profit in the rule's run is made ineligible, so the next most traded takes its place, for both sides.
- **Matched worst fall:** holding's daily returns are multiplied by the ratio of the two volatilities.

## Review Focus

1. **Later prices or volumes leaking in**, especially through the monthly choice of coins (Task 2).
2. **Fake jumps** from reused names, renamed coins or a changed date format (Task 1).
3. **Losses that vanish** when a coin stops trading or is dropped (Task 3).
4. **The two sides differing by more than the signal** (Task 3).
5. **Costs missed or counted twice** at month end (Task 3).

---

### Task 1: Coin data

**Files:** Create `backtester/data/coins.py`; test `tests/test_coins.py`

**Produces:**

```python
EXCLUDED: frozenset[str]   # stablecoins, currencies, gold, wrapped or staked, leveraged

def download(settings: Settings, get=_get, workers: int = 8) -> list[str]  # symbols saved
def load_coins(settings: Settings | None = None) -> pl.DataFrame
    # coin, date, open, high, low, close, volume (dollars); coin is e.g. "LUNA", "LUNA#2"
def jumps(coins: pl.DataFrame, factor: float = 3.0) -> pl.DataFrame
```

- The archive's dates are in milliseconds in older files and may be in microseconds in newer ones. Accept both and refuse anything outside the file's own month.
- Days with no volume are dropped. A gap of three or more days without trades starts a new coin.
- `python -m backtester.data.coins` downloads, then prints coverage and `jumps`. It prints no strategy results.

- [ ] **Step 1: Write failing tests:** `test_both_date_formats`, `test_wrong_month_refused`, `test_never_asks_past_cutoff`, `test_reserved_rows_dropped`, `test_reused_name_splits` (the Luna case), `test_two_day_gap_does_not_split`, `test_excluded_never_loaded`, `test_jup_and_syrup_kept`, `test_bad_prices_refused`, `test_missing_month_reported`, `test_failed_download_keeps_old_file`, `test_jumps_found`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_coins.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `coins.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.
- [ ] **Step 5: Download** the real data, about 20,500 small files. Check every jump over threefold against outside sources, and record each correction in the spec. Fix the excluded list now.

### Task 2: Signals and monthly choice

**Files:** Create `backtester/crypto_trends.py`; test `tests/test_crypto_trends.py`

**Produces:**

```python
LENGTHS = (5, 10, 20, 30, 60, 90, 150, 250, 360)

@dataclass
class Panel:            # days x coins, NaN where a coin has no bar
    dates: list[date]; coins: list[str]
    open: np.ndarray; close: np.ndarray; volume: np.ndarray

def make_panel(coins: pl.DataFrame) -> Panel
def signals(close: np.ndarray, lengths=LENGTHS) -> np.ndarray   # days x lengths, 0 or 1
def sizes(close: np.ndarray) -> np.ndarray                      # 25% / volatility, at most 1
def choose(panel: Panel, count: int = 20, without=()) -> dict[int, list[int]]
    # month-end row -> chosen columns
```

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_breakout_by_hand` | entry, rising stop and exit match a worked example |
| `test_stop_never_falls` | a lower midpoint leaves the stop alone |
| `test_size_by_hand` | 50% volatility gives 0.5; 10% gives 1 |
| `test_ignore_later_prices` | changing anything after day *t* leaves signals, sizes and choices up to *t* unchanged |
| `test_needs_a_year` | 364 days is not enough, 365 is |
| `test_most_traded_chosen` | ranked by median, so one huge day does not win a place |
| `test_new_coin_after_split` | the second Luna waits its own 365 days |
| `test_no_signal_without_history` | a length needs that many closes |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_crypto_trends.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** these functions.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 3: Portfolio simulator

**Files:** Modify `backtester/crypto_trends.py`; test `tests/test_crypto_trends.py`

**Produces:**

```python
@dataclass
class Run:
    dates: list[date]
    returns: np.ndarray     # daily, after costs
    invested: np.ndarray    # share of money in coins at each close
    profit: dict[str, float]  # by coin, share of starting money
    traded: float           # total amount traded, relative to account value
    trades: int

def simulate(panel: Panel, follow: bool, cost: float = COST, count: int = 20,
             lengths=LENGTHS, without=(), start=START) -> Run
def bitcoin_alone(panel: Panel, cost: float = COST) -> Run
```

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_two_coins_by_hand` | returns over a month end match a worked example, to 1e-12 |
| `test_fills_at_next_open` | a jump between the close and the next open is not earned |
| `test_threshold` | 19% away does nothing, 21% trades; a signal change always trades |
| `test_month_end_trades_difference` | a coin that stays pays cost only on the change |
| `test_never_borrows` | cash never goes below zero, invested never above 1 |
| `test_vanishing_coin` | a coin that falls 99% then stops loses its full share, and pays to sell |
| `test_dropped_mid_month` | sold at the next open, and not bought back that month |
| `test_same_when_always_up` | with every signal at 1, the rule equals holding exactly |
| `test_spare_shares_are_cash` | 5 eligible coins use at most 5/20 |
| `test_profits_add_up` | profits by coin equal the account's total gain |
| `test_later_prices_ignored` | changing prices after day *t* leaves returns up to *t* unchanged |

- [ ] **Step 2: Run** the test file. Expected: the new tests fail, name not found.
- [ ] **Step 3: Implement** `simulate` and `bitcoin_alone`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 4: Pass mark and logging

**Files:** Create `backtester/crypto_trends_study.py`; test `tests/test_crypto_trends_study.py`

**Interfaces:** consumes `simulate`, `bitcoin_alone`, and `sharpe`, `worst_fall`, `confidence`, `Verdict` from `bitcoin_trend_study`. Produces `EXPERIMENT = "crypto_trends_study"`, `LINES = ("beats_holding", "beats_bitcoin", "smaller_fall", "halves", "double_costs", "not_one_coin")`, and `main(argv=None) -> int` with `--no-track` as its only option.

- Prints the six lines and the verdict first, then the information the spec lists. Logs one MLflow run, with daily returns and the monthly choices as CSV files.

- [ ] **Step 1: Write failing tests:** `test_each_line_fails_alone` (one case per line), `test_confidence_threshold`, `test_fall_is_matched_for_volatility` (holding half as much does not pass), `test_best_coin_removed_from_both`, `test_planted_trend_passes`, `test_rising_market_alone_fails`, `test_logged`, `test_main_options`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_crypto_trends_study.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** the study.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.
- [ ] **Step 5: Random prices:** in a scratch script, run the whole process on many made-up markets with no trends, with coins that move together and some that vanish. Expected: `beats_holding` is met about 5% of the time or less, allowing for the number of markets.
- [ ] **Step 6: Break on purpose**, one at a time, from a passing start: next-open fills, the name split, the year of history, the median ranking, the vanishing coin, the month-end cost, the threshold, the volatility match, the double cost, the removed coin. Expected: at least one test fails for each. Restore after each.

### Task 5: Review, single real run, record

- [ ] **Step 1:** Full test suite and ruff. Expected: all pass.
- [ ] **Step 2:** One fresh reviewer checks the changes against the spec, this plan and the Review Focus list. No strategy on real data. Fix Critical and Important findings test-first, then rerun the full suite.
- [ ] **Step 3:** Run `python -m backtester.crypto_trends_study` once.
- [ ] **Step 4:** A separate short script that shares only `load_coins` recalculates the Sharpes, worst falls and totals for the rule, holding and bitcoin alone. If a bug turns up after the run, report both results.
- [ ] **Step 5:** Confirm `data/holdout_access.jsonl` still doesn't exist. Add the results to `PLAN.md` as milestone 15, update the spec's status, report to Tom and ask about committing.
