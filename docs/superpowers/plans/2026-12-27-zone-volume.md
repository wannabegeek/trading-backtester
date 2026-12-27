# Zone Volume Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A yes or no to whether heavy volume at a support or resistance zone predicts a reversal, a return to the EMA, or a continued breakdown.

**Architecture:** `backtester/zone_volume.py` finds zone entries, labels them and measures what follows, one table row per entry. `backtester/zone_volume_study.py` compares heavy with normal volume, applies the pass mark, prints and logs. Existing zone, ATR, EMA and relative-volume code is reused unchanged.

**Tech Stack:** Python, NumPy, Polars, PyTorch tensors (indicators only), MLflow, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-27-zone-volume-design.md`

## Global Constraints

- Tests `.venv/bin/pytest -q` (about 3 minutes, run in the background) and `.venv/bin/ruff check .` clean at every checkpoint. Line length 100.
- **Do not commit or push**; the user asks for that explicitly. Tasks end with a checkpoint.
- Never use `holdout=True`. Don't download 2003 to 2009.
- **No outcome is measured on real data before Task 3.** Tests use made-up data only. Once Task 3 starts, definitions and pass mark are frozen.
- Constants: `ZoneParams(use_density=False)`; ATR 14; EMA 50; heavy 1.5; volume history 20; horizon and cooldown 24 bars; stop buffer 0.5 ATR; minimum EMA distance 1 ATR; size bands at 1, 2 and 3 ATR; slippage 0.2 bps per side; 10,000 resamples; confidence `1 - 0.05 / 3`; 5 of 7 pairs.

## Decisions the spec leaves open

- **Results are after costs everywhere**, including the comparison with normal volume. Averages before costs are printed as information.
- **Costs in ATRs:** `(half the opening spread at entry + half at exit + 0.2 bps of each price) / ATR`.
- **Stops and targets trigger on mid prices.** A bar that opens beyond the stop exits at that open. One that opens beyond the target exits at the target. If the entry open is already beyond either, the trade exits there at once: zero, less costs.
- **A 24-bar exit** is at the open 24 bars after the entry open.
- **Size bands with no normal events** in a comparison: heavy events in that band are left out of it, and the number is printed.

## Review Focus

1. **Later data in a label.** Zones and ATR come from the bar before entry; volume, EMA and close from the entry bar; nothing later (Task 1).
2. **Resistance handled as an exact mirror**, including which zone is reached first and which side the stop is on (Task 1).
3. **Weekend and holiday gaps.** 24 bars means 24 trading bars. A Sunday open beyond the stop fills at that open, not at the stop (Task 1).
4. **Pairs moving together.** Resampling keeps all pairs' events from one calendar week together (Task 2).
5. **An effect that is only candle size** must not pass as a volume effect (Task 2).

---

### Task 1: Find, label and measure zone entries

**Files:** Create `backtester/zone_volume.py`; test `tests/test_zone_volume.py`

**Interfaces (produces):**

```python
HEAVY, HORIZON, STOP_BUFFER, MIN_EMA_GAP, EMA_PERIOD, WARMUP = 1.5, 24, 0.5, 1.0, 50, 200

def find_entries(bars: pl.DataFrame, offset: float = 0.0) -> pl.DataFrame
```

One row per entry:

| Column | Meaning |
|---|---|
| `pair`, `bar`, `time` | entry bar's index and open time (UTC) |
| `side` | +1 support, -1 resistance |
| `close_at` | `"reject"`, `"break"` or `"inside"` |
| `heavy` | relative volume at least 1.5 |
| `size` | entry bar's high minus low, over ATR |
| `reversal`, `reversal_gross` | 24-bar move away from the zone, after and before costs |
| `ema_trade`, `ema_gross`, `ema_exit` | return-to-EMA trade; null unless `reject` with the EMA at least 1 ATR beyond the close. Exit is `"target"`, `"stop"` or `"time"` |
| `breakdown`, `breakdown_gross` | 24-bar move in the breakdown direction |

All results are in ATRs, with ATR taken from the bar before entry.

- Relative volume: `sessions_study.relative_volume`. Bars without a value are skipped.
- Entries start at bar 200 and need 25 later bars. After an entry at bar t, the next can be at t + 24.
- `offset`: for the no-zone comparison, every zone is moved by this many ATRs, and moved zones that overlap a real one are dropped. 0 means real zones.

- [ ] **Step 1: Write failing tests**, with a stubbed zone finder where exact zones are needed:

| Test | Asserts |
|---|---|
| `test_labels` | closes above, inside and below a support zone give `reject`, `inside`, `break`; closes exactly on an edge are `inside` |
| `test_needs_close_outside_first` | no entry if the previous close was already inside or below the zone |
| `test_first_zone_reached` | of two supports crossed in one bar, the higher is used |
| `test_both_sides_skipped` | a bar reaching support and resistance gives no entry |
| `test_mirror` | flipping prices around a level swaps `side` and leaves every other column equal, before costs |
| `test_cooldown` | touches at t + 23 are ignored and at t + 24 counted |
| `test_heavy_same_hour` | 1.5 times the same New York hour's average is heavy, 1.49 isn't, in the weeks either side of a clock change |
| `test_labels_ignore_later_bars` | changing every bar after t leaves labels, size and heavy unchanged |
| `test_ema_trade_exits` | hand-worked target, stop and time exits; stop and target in one bar counts as a stop |
| `test_stop_placement` | the zone's far edge or the bar's low, whichever is further, plus 0.5 ATR |
| `test_gaps` | an open beyond the stop exits at the open; beyond the target, at the target; at entry, zero less costs |
| `test_ema_too_close` | EMA 0.99 ATR away gives null; 1.0 gives a trade |
| `test_costs_by_hand` | after minus before costs matches a hand-worked figure, to 1e-12 |
| `test_24_bars_over_weekend` | the exit is the 24th later bar, not 24 clock hours |
| `test_offset` | moved zones overlapping a real one are dropped |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_zone_volume.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `zone_volume.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.

### Task 2: Comparison, pass mark and logging

**Files:** Create `backtester/zone_volume_study.py`; test `tests/test_zone_volume_study.py`

**Interfaces:** consumes `find_entries`. Produces:

```python
EXPERIMENT = "zone_volume_study"
LINES = ("beats_normal", "profitable", "pairs", "halves")
QUESTIONS = {"reversal": ("reject", "reversal"), "ema": ("reject", "ema_trade"),
             "breakdown": ("break", "breakdown")}

def excess(events: pl.DataFrame, column: str) -> float     # heavy mean - reweighted normal mean
def confidence(events: pl.DataFrame, column: str, seed: int = 0) -> float

@dataclass
class Verdict:
    question: str; n_heavy: int; n_normal: int
    heavy_mean: float; normal_mean: float; confidence: float
    pairs_better: int; lines: dict[str, bool]
    passed: bool  (property: every line true)

def judge(question: str, events: pl.DataFrame) -> Verdict
def log_study(verdict, events, settings) -> str
def main(argv=None) -> int      # only option: --no-track
```

- **Reweighting:** the normal mean is the average of its band means, weighted by the heavy group's share of each band. It is recomputed for each pair, half and resample.
- **Confidence:** the share of 10,000 resamples of whole weeks (Monday to Sunday, UTC) in which `excess` is above zero. Weeks with no events count too.
- **Halves:** split at the midpoint between the first and last bar loaded.
- **Printed as information:** averages before costs; closes inside the zone; EMA exit shares; results by pair and by year; and the same questions with zones moved 1 ATR up and 1 ATR down.
- Logging follows `sessions_study.log_study`, with the events as a CSV artifact.

- [ ] **Step 1: Write failing tests:**

| Test | Asserts |
|---|---|
| `test_reweighting_by_hand` | a small table worked by hand; a band without normal events is left out |
| `test_size_only_effect_fails` | results depend on bar size alone, and heavy bars are bigger: a plain comparison looks positive, but `judge` fails `beats_normal` |
| `test_weeks_kept_together` | seven copies of one pair's events give the same confidence as one copy, to within 0.01 |
| `test_confidence_repeatable` | the same seed gives the same figure; planted and no-effect tables give above 0.99 and near 0.5 |
| `test_each_line_alone` | four tables, each failing exactly one line |
| `test_threshold` | stubbed confidence 0.983 fails; 0.984 passes |
| `test_planted_effect_found` | made-up bars where heavy rejections rise afterwards: `reversal` passes from start to finish |
| `test_no_effect_fails` | random bars and volume: every question fails |
| `test_logged_apart` | logs to `zone_volume_study` only; `list_runs` unaffected |
| `test_main_respects_reserve` | loads the seven majors at 1h, passing only `settings`; `--help` lists only `--no-track` |

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_zone_volume_study.py -q`. Expected: fails, module not found.
- [ ] **Step 3: Implement** `zone_volume_study.py`.
- [ ] **Step 4: Run** the same tests and ruff. Expected: all pass.
- [ ] **Step 5: Break on purpose**, one at a time: each pass line, the reweighting, the weekly resampling, the stop side, the entry bar and the cooldown. Expected: at least one test fails for each. Restore after each.

### Task 3: Review, single real run, record

- [ ] **Step 1:** Full test suite and ruff. Expected: all pass.
- [ ] **Step 2:** One fresh reviewer checks the changes against the spec, this plan and the Review Focus list, on made-up data only. Fix Critical and Important findings test-first, then rerun the full suite.
- [ ] **Step 3:** Count real entries by group, without outcomes. Expected: within about 5% of the spec's table; explain any larger difference before going on.
- [ ] **Step 4:** Run `python -m backtester.zone_volume_study` once, saving the output to the scratchpad. A crash may be fixed and rerun. A result may not change any definition; if a genuine bug is found afterwards, report both results.
- [ ] **Step 5:** A separate script, sharing no code with `zone_volume.py` except the zone finder, recounts entries and recalculates the EMA question's heavy and normal averages. Expected: same counts, averages within 0.001 ATR.
- [ ] **Step 6:** Add the results to `PLAN.md` as milestone 12, update the spec's status line, report to the user and ask about committing. If a question passes, ask before downloading 2003 to 2009.
