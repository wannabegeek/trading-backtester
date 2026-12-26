# Time-of-Day Effects Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pass or fail for three fixed time-of-day rules on the FX majors, after costs, against a mark set beforehand.

**Architecture:** `backtester/strategies/sessions.py` turns a fixed schedule into positions through the existing `Strategy` interface. `backtester/sessions_study.py` runs the rules through the unchanged engine, pools the pairs, applies the pass mark, prints and logs. Nothing is tuned.

**Tech Stack:** Python, NumPy, Polars, PyTorch tensors, MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-26-time-of-day-design.md`

## Global Constraints

- Tests `.venv/bin/pytest -q` and lint `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- **Do not commit or push**; the user asks for that explicitly. Tasks end with a checkpoint.
- Never call `load_bars` with `holdout=True`.
- **Do not run any rule on real prices before Task 4.** After Task 4 starts, hours, pairs and pass mark are frozen.
- No changes to the engine, dashboard, `SPACES` or existing strategies.
- Costs: `CostModel()` defaults (data spread, 0.2 bps slippage per side).

## Review Focus

1. **Missing 02:00 on the spring clock change.** New York skips 02:00 that Sunday, so a window ending at 02:00 must not stay open into Sunday evening (Task 1).
2. **London and New York 4 hours apart** for a few weeks a year: each edge follows its own city's clock (Task 1).
3. **Weekend.** Nothing is held from Friday 17:00 to Sunday 17:00 New York, for shifted versions too (Task 1).
4. **Holiday gaps.** Each pair has about 16 non-weekend gaps; a position carried through one is counted and reported, not hidden (Task 2).
5. **Pairs with different missing bars.** Pooling treats a missing bar as a zero return and keeps the pair in the divisor (Task 2).

---

### Task 1: Session schedule strategy

**Files:** Create `backtester/strategies/sessions.py`; test `tests/test_sessions.py`

**Interfaces (produces):**

```python
@dataclass(frozen=True)
class Edge:
    hour: int
    tz: str

@dataclass(frozen=True)
class Window:
    start: Edge
    end: Edge
    usd: int          # +1 long USD, -1 short USD

RULES: dict[str, dict[str, tuple[Window, ...]]]   # rule -> instrument -> windows

def usd_exposure(times: np.ndarray, windows: tuple[Window, ...], shift: int = 0) -> np.ndarray
    # USD position wanted during the hour starting at each UTC time: -1, 0 or +1

class Sessions(Strategy):
    def __init__(self, rule: str, instrument: str, shift: int = 0)
```

`RULES` values, verbatim from the spec (NY = America/New_York, LON = Europe/London, TOK = Asia/Tokyo, SYD = Australia/Sydney):

| Rule | Instruments | Windows |
|---|---|---|
| `home_hours` | EURUSD GBPUSD USDCHF | +1 from 07 LON to 08 NY; −1 from 08 NY to 16 NY |
| | USDJPY | +1 from 08 TOK to 15 TOK; −1 from 08 NY to 16 NY |
| | AUDUSD NZDUSD | +1 from 10 SYD to 16 SYD; −1 from 08 NY to 16 NY |
| `tokyo_fix` | all seven | +1 from 18 NY to 10 TOK; −1 from 10 TOK to 02 NY |
| `europe_fix` | all seven | +1 from 02 NY to 08 NY; −1 from 16 LON to 16 NY |

- [ ] **Step 1: Write failing tests.** Helper `wanted(rule, pair, "2024-01-10T07:00")` returns `usd_exposure` for that UTC hour.
  - `test_home_hours_europe`: Wed 2024-01-10 (winter) 06:00 UTC → 0, 07:00 → +1, 12:00 → +1, 13:00 → −1, 20:00 → −1, 21:00 → 0. Wed 2024-07-10: 05:00 → 0, 06:00 → +1, 12:00 → −1, 20:00 → 0.
  - `test_clocks_four_hours_apart`: Wed 2024-03-20: 06:00 → 0, 07:00 → +1, 11:00 → +1, 12:00 → −1; `europe_fix`: 06:00 → +1, 12:00 → 0, 15:00 → 0, 16:00 → −1, 20:00 → 0.
  - `test_tokyo_and_sydney`: `home_hours` USDJPY Tue 2024-01-09 22:00 → 0, 23:00 → +1, next day 05:00 → +1, 06:00 → 0. AUDUSD Tue 2024-01-09 22:00 → 0, 23:00 → +1, next day 04:00 → +1, 05:00 → 0; Wed 2024-07-10 00:00 → +1, 06:00 → 0.
  - `test_tokyo_fix`: Tue 2024-01-09 22:00 → 0, 23:00 → +1; Wed 00:00 → +1, 01:00 → −1, 06:00 → −1, 07:00 → 0. Tue 2024-07-09 22:00 → +1; Wed 01:00 → −1, 06:00 → 0.
  - `test_spring_clock_change`: Sun 2024-03-10 21:00 → 0 for `tokyo_fix`, 22:00 → +1.
  - `test_weekend_flat`: for every rule, pair and shift 0–23, all hours from Fri 2024-01-12 22:00 to Sun 2024-01-14 21:00 UTC → 0.
  - `test_shift`: away from the weekend, `usd_exposure(t, w, 3) == usd_exposure(t - 3h, w)`.
  - `test_direction`: long USD gives −1 on EURUSD and +1 on USDJPY from `Sessions.positions`.
  - `test_fills_at_the_window_open`: hourly synthetic market; `run_backtest(...).entry_times` where position first becomes non-zero equals the window's start hour, and the exit is at its end hour.
  - `test_uses_no_prices`: changing every price leaves positions unchanged.
  - `test_unknown_pair`: `Sessions("home_hours", "USDCAD")` raises `ValueError` naming the rule and pair.
- [ ] **Step 2:** `.venv/bin/pytest tests/test_sessions.py -q` → fails on import.
- [ ] **Step 3: Implement.** `usd_exposure` works on a continuous hourly UTC grid from 3 days before the first time to the last, so gaps in the bars don't matter:

```python
# for each window, on the grid:
# local(tz) = New York / London / ... wall-clock hour of (grid - shift hours)
on  = (local(w.start.tz) == w.start.hour) & ~closed
off = (local(w.end.tz) == w.end.hour) | closed      # closed: real Fri 17:00-Sun 17:00 NY
exposure += w.usd * latch(on, off)                  # latch from strategies/base.py
```

  Including `closed` in `off` is what handles the skipped 02:00. `Sessions.positions(market, soft=False)` returns, for bar t, the pair direction wanted at `timestamps[t] + 1h` (the engine fills it at the next open): exposure × −1 when the instrument ends in USD, × +1 when it starts with USD. `soft` is ignored. `describe()` returns `{"rule": rule, "shift": shift}`.
- [ ] **Step 4:** the tests pass.
- [ ] **Step 5: Checkpoint:** full tests and ruff clean.

### Task 2: Pooling and verdict

**Files:** Create `backtester/sessions_study.py`; test `tests/test_sessions_study.py`

**Interfaces:**
- Consumes: `RULES`, `Sessions`, `run_backtest`, `CostModel`, `trade_log`, `sharpe_ratio`, `return_moments`, `probabilistic_sharpe`, `expected_max_sharpe`.
- Produces:

```python
@dataclass
class PairRun:
    instrument: str
    result: BacktestResult
    carried_gap: int          # held bars whose fill interval is longer than 1 hour
    carried_rollover: int     # held bars whose fill interval contains 17:00 New York

@dataclass
class Verdict:
    rule: str
    sharpe: float             # pooled, after costs
    gross_sharpe: float       # pooled, before costs
    deflated: float
    lines: dict[str, bool | None]   # None = not applicable or not run
    shifts_beaten: int | None

    @property
    def passed(self) -> bool  # no line False, and line "shifts" is True

def run_rule(rule: str, markets: dict[str, Market], shift: int = 0) -> list[PairRun]
def pool(runs: list[PairRun]) -> pl.DataFrame     # entry_time, gross, net: equal weight
def judge(rule: str, markets: dict[str, Market]) -> Verdict
```

`run_rule` uses only pairs in `RULES[rule]`, and raises `ValueError` if one is missing from `markets`.

Lines, in this order and with these keys:

| Key | Test |
|---|---|
| `sharpe` | pooled net Sharpe ≥ 0.5 |
| `deflated` | `probabilistic_sharpe` of pooled net against `expected_max_sharpe(3, 1 / years)` ≥ 0.95, benchmark converted to per-bar |
| `pairs` | total net return > 0 on ≥ 4 pairs |
| `halves` | total net > 0 in both halves, split at the midpoint in time |
| `since_2020` | total net > 0 from 2020-01-01; `None` for `home_hours` |
| `shifts` | gross Sharpe beats ≥ 18 of the shifts 1–23; `None` unless every line above passes |

"Total net" is the sum of per-bar returns. Years and bars per year come from the pooled time axis.

- [ ] **Step 1: Write failing tests.** Helper `fake_markets(edge_bps, seed)`: all seven pairs, hourly 2016-01-01 to 2023-12-31 without closed weekend hours, 5 bps hourly noise, spread 0.5 bps, plus `edge_bps` per hour in the direction of `europe_fix` exposure.
  - `test_planted_effect_passes`: `edge_bps=2` → `europe_fix` passes, every line True, `shifts_beaten >= 18`.
  - `test_no_effect_fails`: `edge_bps=0` → not passed, `lines["shifts"] is None`, `shifts_beaten is None`.
  - `test_failed_rule_never_runs_shifts`: patch `run_rule` to record shifts; with `edge_bps=0` only shift 0 is requested.
  - `test_luck_threshold`: `expected_max_sharpe(3, 1 / 15.5)` ≈ 0.217 (abs 0.002).
  - `test_pool_missing_bars`: two pairs, one lacking a bar; pooled return there is half the other pair's.
  - `test_carried_counts`: a market missing three hours inside a held window gives `carried_gap == 1`; a gap across 17:00 New York also gives `carried_rollover == 1`; a normal week gives 0 for all rules.
  - `test_missing_pair`: raises `ValueError` naming the pair.
- [ ] **Step 2:** run them; they fail.
- [ ] **Step 3:** implement as specified.
- [ ] **Step 4:** they pass.
- [ ] **Step 5: Checkpoint.**

### Task 3: Command, logging and relative volume

**Files:** Modify `backtester/sessions_study.py`; test `tests/test_sessions_study.py`

**Interfaces (produces):**

```python
def relative_volume(bars: pl.DataFrame) -> pl.DataFrame
    # timestamp, rel: volume / mean volume of the previous 20 bars at the same New York hour
def volume_split(runs: list[PairRun], bars: dict[str, pl.DataFrame]) -> dict[str, float]
    # mean trade net return in bps, and trade count, for rel >= 1 and rel < 1,
    # using the bar one hour before each entry_time
def log_study(verdict: Verdict, runs: list[PairRun], settings: Settings) -> str
def main(argv: list[str] | None = None) -> int
```

- Command: `python -m backtester.sessions_study [--no-track]`. No options for hours, pairs, dates or costs, on purpose.
- Prints a verdict table (one row per rule: net and gross Sharpe, deflated, each line as pass / fail / not run, verdict) and a per-pair table (gross and net Sharpe, annual return before and after costs, annual cost, trades, carried counts). The relative-volume split is printed only for a rule that passes, labelled "information only".
- `log_study`: one run per rule in the experiment `sessions_study`, using the tracking helpers in `mlflow_log.py`; params are the rule and costs, metrics are the verdict numbers and per-pair Sharpes, artifact `pooled_returns.csv`, plus the git tags.

- [ ] **Step 1: Write failing tests.**
  - `test_relative_volume`: constant volume → 1.0 after 20 days, null before; doubling one bar → 2.0 there; that bar doesn't enter its own average.
  - `test_volume_split_uses_bar_before_entry`: with only the pre-entry bars busy, every trade falls in `rel >= 1`.
  - `test_log_study`: logs to `sessions_study`; `list_runs(settings)` (default experiment) stays empty.
  - `test_main_respects_reserve`: patch `load_bars`; `main(["--no-track"])` returns 0 and never passes `holdout=True`.
- [ ] **Step 2:** run them; they fail.
- [ ] **Step 3:** implement as specified.
- [ ] **Step 4:** they pass.
- [ ] **Step 5: Checkpoint.**

### Task 4: Run the study and record it

**Files:** Modify `PLAN.md`

- [ ] **Step 1:** full tests and ruff clean; record the output.
- [ ] **Step 2:** `.venv/bin/python -m backtester.sessions_study`, once. Expected: three verdicts, exit code 0, no new line in the holdout access log.
- [ ] **Step 3:** cross-check EURUSD `europe_fix` with a short independent Polars script in the scratchpad (local-hour filters on open prices, no project strategy code). Gross total return must agree to within 0.1% once holiday gaps are allowed for. If not, find the cause; a code bug may be fixed and the study re-run, but nothing frozen may change.
- [ ] **Step 4:** add milestone 10 to `PLAN.md` with the verdict table, costs and the overlap caveat, whatever the result.
- [ ] **Step 5:** report to the user and ask about committing. A pass does not start a reserve test.
