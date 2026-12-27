# Currency Ranking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pass or fail for carry, momentum and both combined on eight currencies, after costs, against a mark set beforehand.

**Architecture:** `backtester/data/macro.py` downloads and clips daily exchange rates and policy rates. `backtester/ranking.py` turns them into monthly positions and returns with plain NumPy. `backtester/ranking_study.py` applies the pass mark, prints and logs. The hourly engine is not touched.

**Tech Stack:** Python, NumPy, Polars, urllib, MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-27-currency-ranking-design.md`

## Global Constraints

- Tests `.venv/bin/pytest -q` (about 2.5 minutes, run in the background) and `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- **Do not commit or push**; the user asks for that explicitly. Tasks end with a checkpoint.
- Never use `holdout=True`. Nothing dated on or after the cutoff (2025-07-01) is written to disk or returned.
- **No rule runs on real data before Task 4.** Tests use made-up data only. Once Task 4 starts, rules, dates, costs and pass mark are frozen.
- Currency order everywhere: `CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD")`.
- Constants: top/bottom 3; 12-month lookback; slippage 0.2 bps per side; broker's cut 0.5% a year; first ranking January 2000; minimum Sharpe 0.5; minimum deflated score 0.95; three rules counted.

## Review Focus

1. **A download that is a web page, or stops early.** FRED returns HTML with status 200 for an unknown series. Refuse it with a clear message and keep existing files (Task 1).
2. **A rate missing at the start.** Many rates are blank on 1 January 1999, so rates are kept from 1 December 1998. A currency with no earlier rate is an error, not zero (Task 1).
3. **A holiday at month end or on the trade day.** Both use the calendar of days when all seven rates have a price (Task 2).
4. **USD in the top or bottom three.** It takes a slot but has no spread, interest or broker's cut (Task 2).
5. **The last month.** June 2025 ends on the last price available, and closing the positions is charged (Task 2).

---

### Task 1: Exchange rates and policy rates

**Files:** Create `backtester/data/macro.py`; test `tests/test_macro.py`

**Interfaces (produces):**

```python
CURRENCIES: tuple[str, ...]
FRED: dict[str, tuple[str, bool]]  # currency -> (series, True if quoted as USD per unit)
# EUR DEXUSEU True, GBP DEXUSUK True, AUD DEXUSAL True, NZD DEXUSNZ True,
# JPY DEXJPUS False, CHF DEXSZUS False, CAD DEXCAUS False
BIS_AREAS: dict[str, str]  # USD US, EUR XM, GBP GB, JPY JP, CHF CH, AUD AU, NZD NZ, CAD CA
START = date(1998, 12, 1)

def parse_fred(text: str, currency: str) -> pl.DataFrame      # date, currency, usd_value; blanks dropped
def parse_bis(zipped: bytes) -> pl.DataFrame                  # date, currency, rate (percent); blanks dropped
def download(settings: Settings, get: Callable[[str], bytes] = _get) -> None
def load_macro(settings: Settings | None = None) -> tuple[pl.DataFrame, pl.DataFrame]
```

`load_macro` returns two wide frames, each with `date` plus one column per currency in order:
- **values:** USD per unit, only days when all seven have a price; the USD column is 1.
- **rates:** percent, every calendar day from the first price date to the last, blanks filled forward.

Details:
- URLs: `https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=1998-12-01&coed={day before cutoff}` and `https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip`.
- `_get` uses urllib's default headers. FRED never answers our usual `backtester/0.1` name.
- The BIS file has one row per series. Use rows with `FREQ == "D"` and columns whose names are full dates. Read it in memory; never save it raw.
- Save `data_root/macro/fx.parquet` and `rates.parquet`, writing both only after everything has parsed and passed its checks.
- Take the cutoff from `HoldoutGuard.check(f"{currency}USD", None, None, False, None)`, both before saving and again on loading.

- [ ] **Step 1: Write failing tests**, using small made-up CSV and zip content and the settings fixture:

| Test | Asserts |
|---|---|
| `test_quote_direction` | EUR 1.25 stays 1.25; JPY 125 becomes 0.008 |
| `test_blank_prices_dropped` | both `""` and `"."` give no row |
| `test_web_page_refused` | HTML raises `ValueError` naming the series |
| `test_bis_reads_daily_rows_only` | the monthly row and month columns are ignored; `""` and `"NaN"` dropped; `XM` maps to EUR |
| `test_nothing_from_reserve_saved` | sources that run to 2026: both saved files end by 2025-06-30, and the FRED URL has `coed=2025-06-30` |
| `test_reserve_rows_in_files_not_returned` | rows from July 2025 written straight into the files are not returned |
| `test_short_download_keeps_old_files` | a FRED series ending more than 10 days before the cutoff, or a missing BIS currency, raises `ValueError`; existing files are byte-for-byte unchanged |
| `test_values_need_all_seven` | a day missing one currency is absent from values |
| `test_rates_fill_forward` | a three-year blank takes the last rate; a rate dated before the first price fills it |
| `test_rate_missing_at_start_is_error` | `ValueError` names the currency |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_macro.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `macro.py`, with a `python -m backtester.data.macro` entry point that calls `download` and prints each currency's first date, last date and row count, not prices.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 2: Rankings, positions and monthly returns

**Files:** Create `backtester/ranking.py`; test `tests/test_ranking.py`

**Interfaces:** consumes the two wide frames from Task 1. Produces:

```python
RULES = ("carry", "momentum", "both")
SLOTS, LOOKBACK, SLIPPAGE_BPS, BROKER_CUT, FIRST_RANKING = 3, 12, 0.2, 0.005, date(2000, 1, 31)

def slot_weights(scores: np.ndarray) -> np.ndarray      # higher score = bought; sums to 0
def spreads_by_year(bars: dict[str, pl.DataFrame]) -> dict[str, dict[int, float]]  # currency -> year -> bps

@dataclass
class MonthlyRun:
    rule: str
    months: np.ndarray       # datetime64[M], the month each return belongs to
    weights: np.ndarray      # months x 8, share of capital
    spot: np.ndarray         # all of these are monthly fractions of capital
    interest: np.ndarray     # before the broker's cut
    cut: np.ndarray          # cost, positive
    trading: np.ndarray      # cost, positive
    net: np.ndarray          # spot + interest - cut - trading

def run_rule(rule, values, rates, spreads, exclude: str | None = None) -> MonthlyRun
```

The calculation, exactly:
- **Dates:** ranking day R = last date in `values` in each month. Trade day T = the next date in `values`. The period runs from T to the next T; the last one runs to the final date in `values`. A final month-end ranking with no later trade day is ignored.
- **Carry score:** the policy rate on R.
- **Momentum score:** `value(R) / value(R 12 months earlier) - 1`, plus the sum over calendar days from the earlier R up to but not including R of `(rate - USD rate) / 100 / 365`.
- **Slots:** sort high to low; the top 3 places are worth +1/3 each, the bottom 3 are worth -1/3, the rest 0. Equal scores each get the average of the places they cover.
- **Both:** `0.5 * carry + 0.5 * momentum` weights.
- **Spot:** `sum(w * (value(end) / value(T) - 1))`.
- **Interest:** `sum(w * (rate - USD rate)) / 100 / 365`, added over calendar days from T up to but not including the end.
- **Cut:** `0.005 * days / 365 * sum(|w|)`, leaving out USD.
- **Trading:** for each non-USD currency, `|new w - old w * value(T) / value(previous T)| * (spread / 2 + 0.2) / 10000`. The first month opens from zero. The last month also pays to close `w * value(end) / value(T)`.
- **`exclude`:** the currency is left out of the ranking and has zero weight. USD can be excluded; it remains the currency everything is traded against.
- **Spreads:** median of `spread / mid close * 10000` for bars starting 11:00 New York, by year. Years before 2010 get twice the 2010 figure.

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_slots` | scores 8 to 1 give +1/3 ×3, 0 ×2, -1/3 ×3 |
| `test_ties_share` | scores `[5,4,3,3,2,1,0,-1]` give the two 3s +1/6 each; all equal gives all zeros |
| `test_seven_currencies` | with one excluded: three bought, three sold, one flat |
| `test_hand_worked_month` | one month of round-number prices and rates: spot, interest, cut, trading and net match figures worked by hand in the test's comments, to 1e-12 |
| `test_interest_sign` | buying the high-rate currency earns, selling it pays; the cut is a cost on both |
| `test_usd_slot_is_free` | USD in the top three: no cut, trading cost or interest from it |
| `test_no_later_data_used` | changing every price and rate after a ranking day leaves that ranking's weights unchanged; changing the price on the trade day changes returns but not weights |
| `test_holiday_month_end` | with the last weekday of a month missing, R is the day before and T is the first day present after it |
| `test_only_changes_cost` | unchanged ranking and prices: no trading cost after the first month until the close |
| `test_both_nets_before_costs` | opposite carry and momentum positions give zero weight and cost |
| `test_period` | data from Jan 1999 to 30 Jun 2025 gives 305 months, Feb 2000 to Jun 2025, for every rule |
| `test_spreads` | median uses only the 11:00 New York hour in summer and winter; 1999 equals twice 2010 |
| `test_unknown_rule_or_currency` | `ValueError` |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_ranking.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `ranking.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 3: Pass mark, report and logging

**Files:** Create `backtester/ranking_study.py`; test `tests/test_ranking_study.py`

**Interfaces:** consumes `load_macro`, `run_rule`, `spreads_by_year`, `MonthlyRun`. Produces:

```python
EXPERIMENT = "ranking_study"
LINES = ("sharpe", "deflated", "halves", "since_2011", "drop_one")

@dataclass
class Verdict:
    rule: str
    sharpe: float
    gross_sharpe: float           # spot + interest, before all costs
    deflated: float
    lines: dict[str, bool]
    without: dict[str, float]     # currency removed -> net % a year
    passed: bool  (property: every line true)

def judge(rule, values, rates, spreads) -> Verdict
def details(run: MonthlyRun) -> dict[str, float]
def log_study(verdict: Verdict, run: MonthlyRun, settings: Settings) -> str
def main(argv=None) -> int       # only option: --no-track
```

- Sharpe uses `sharpe_ratio(net, 12)`. Years = months / 12. Luck = `expected_max_sharpe(3, 1 / years) / sqrt(12)`, then `probabilistic_sharpe`, as in `sessions_study.judge`.
- Halves split the months at the midpoint. "Profit" means the sum of `net` is above zero. `since_2011` uses months from 2011-01.
- `details`: net, spot, interest, cut and trading as % a year; largest fall using compounded month-end values; compounded return for August 2008 to January 2009; and the broker's cut (% a year) at which total net is zero.
- `main` loads the seven majors' hourly bars with `load_bars` for the spreads, and prints one verdict table and one details table.
- Logging follows `sessions_study.log_study`, with the monthly returns and weights as a CSV artifact.

- [ ] **Step 1: Write failing tests**, with a stubbed `run_rule` where a line is being isolated:

| Test | Asserts |
|---|---|
| `test_line_sharpe_and_deflated` | over 305 months, exact Sharpe 0.40 fails both lines; 0.70 passes both; a stubbed deflated score of 0.94 fails only `deflated`; Sharpe 0.49 with a stubbed score of 0.96 fails only `sharpe` |
| `test_counts_three_rules` | the luck benchmark equals `expected_max_sharpe(3, 12 / 305)` |
| `test_line_halves` | a losing first half, otherwise strong, fails only `halves`; same for a losing second half with a profit since 2011 |
| `test_line_since_2011` | a loss from 2011 with both halves profitable fails only `since_2011`; December 2010 isn't counted |
| `test_line_drop_one` | one currency's removal turning a profit into a loss fails only `drop_one`; all eight, USD included, are tried |
| `test_planted_carry_passes` | made-up prices with small noise and no drift against rate gaps: carry passes every line |
| `test_no_effect_fails` | made-up noise and equal rates: every rule fails |
| `test_details` | hand-worked largest fall and crisis return; setting the cut to the reported break-even gives zero net to 1e-12 |
| `test_logged_apart` | logs to `ranking_study` only; `list_runs` is unaffected |
| `test_main_has_no_tuning_options` | `--help` lists only `--no-track` |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_ranking_study.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `ranking_study.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.
- [ ] **Step 5: Break each pass-mark line on purpose**, one at a time (comparison flipped or line forced true). Expected: at least one test fails for each. Restore the code after each.

### Task 4: Review, single real run, record

- [ ] **Step 1:** Full test suite and ruff. Expected: all pass.
- [ ] **Step 2:** One fresh reviewer checks the uncommitted changes against the spec, this plan and the Review Focus list, on made-up data only. Fix Critical and Important findings test-first, then rerun the full suite.
- [ ] **Step 3:** `python -m backtester.data.macro`. Expected: eight currencies, prices from January 1999, everything ending by 30 June 2025, and `data/holdout_access.jsonl` still absent. Check coverage only.
- [ ] **Step 4:** Run `python -m backtester.ranking_study` once, saving the output to the scratchpad. A crash may be fixed and rerun. A result may not lead to any change in rules, costs or dates; if a genuine bug is found afterwards, report both results.
- [ ] **Step 5:** A separate script, sharing no code with `ranking.py`, recalculates carry's total net return from the saved files. Expected: within 0.1% of the study's figure.
- [ ] **Step 6:** Add the results to `PLAN.md` as milestone 11, update the spec's status line, report to the user and ask about committing. A pass still needs the user's go-ahead for the reserve test.
