# Naked Forex Patterns Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Six Naked Forex price-action strategies (zones from clustered swing points weighted by time at price, book-style stop/target exits), runnable through the existing walk-forward, dashboard and reserve tooling, plus a pooled cross-pair verdict.

**Architecture:** A new `backtester/patterns/` package holds the zone finder, candle-pattern detectors, trend filters and an order simulator that turns setups (entry/stop/target) into per-bar positions plus intrabar fill prices. The engine gains optional fill prices so these strategies still produce an ordinary `BacktestResult`; everything downstream (metrics, trade log, baselines, MLflow, replay, dashboard, reserve) keeps working unchanged. A pooled summary combines each pattern's out-of-sample returns across pairs.

**Tech Stack:** Python 3.14, NumPy, PyTorch (tensors only, no gradients here), Polars, Optuna, MLflow, Streamlit/Plotly, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-21-naked-forex-patterns-design.md`

## Global Constraints

- Run tests with `.venv/bin/pytest -q`, lint with `.venv/bin/ruff check .`; both must be clean at every checkpoint. Line length 100.
- **Do not commit or push.** The user asks for commits explicitly; each task ends with a checkpoint (tests + ruff), not a commit.
- No look-ahead: a swing point at bar i is usable only from bar i + k; a setup at bar t uses bars ≤ t; an entry order placed at t's close can only fill in bars t+1 … t+`entry_bars`.
- Existing strategies must give **bit-identical** results (all existing tests and logged-run replays unchanged).
- All distances in ATR multiples (Wilder ATR, period 14, `backtester.indicators.atr`), never pips.
- Same-bar ambiguity: if a bar's range contains both stop and target, the **stop** is hit. Gaps through a stop fill at the open; targets fill at the target price (never better).
- Fixed defaults (fields overridable with `--space`): `entry_bars=1`, `target_r=2.0`, `min_rr=1.0`, `max_hold=20`, `buffer=0.1` (ATR beyond the pattern extreme for stops), `room=7`, Trendy Kangaroo `size_mult=1.5`.
- Tuned ranges: `swing` 2–10 int; `zone_days` 20–250 log (bars = round(days × bars_per_day), bars_per_day 1 / 6 / 24 for 1d / 4h / 1h); `tol` 0.1–1.5; `touches` 2–5 int; `bandwidth` 0.1–1.0; `confidence` 0.0–0.8; `size_mult` 1–3; Big Shadow `room` 5–30 int; `gap_min` 3–30 int; `kiss_bars` 2–20 int; `trend_period` 20–200 log.
- Pattern strategies: `min_trades` default 5; daily runs default `--validate-years 2`; other strategies keep 10 and 1.
- Performance target: one hourly training-window backtest (≈25k bars) of any pattern strategy in under 1 s.

## Review Focus

1. **Rare patterns abort a run.** A fold where no trial reaches `min_trades` must fail with the existing clear error naming `--min-trades`, not a traceback from inside the pattern code (Task 8 test).
2. **Weekend gap through a stop.** Sunday open beyond the stop exits at the open, losing more than 1R (Task 2 test).
3. **Price scale.** USDJPY (~150) vs EURUSD (~1.1): multiplying all prices by 100 must give identical positions for every pattern (Task 7 test).
4. **Trade open at the window end.** A setup near the last bars, or a trade still open when the window ends, must not crash and shows as an open trade in the trade log (Task 2 and Task 1 tests).
5. **Entry and stop in the same bar.** A bar that triggers the entry and also reaches the stop is an entered-and-stopped trade at the stop price (Task 2 test).

## File map

| File | Responsibility |
|---|---|
| `backtester/engine/backtest.py` (modify) | `Fills`, `run_backtest(..., fills=)`, `BacktestResult.exit_prices` |
| `backtester/engine/trades.py` (modify) | trade log uses `exit_prices` |
| `backtester/strategies/base.py` (modify) | `Strategy.execution()` default |
| `backtester/optimise/evaluate.py` (modify) | `backtest_window` uses `execution()` |
| `backtester/patterns/orders.py` (new) | `Setup`, `TradeInfo`, `SimResult`, `simulate()` |
| `backtester/patterns/zones.py` (new) | `ZoneParams`, `Zone`, `swing_points()`, `ZoneFinder` |
| `backtester/patterns/candles.py` (new) | `Candidate`, Kangaroo Tail, Big Shadow, Big Belt, Wammie/Moolah, Last Kiss detectors |
| `backtester/patterns/trend.py` (new) | trend filters: EMA, ZLEMA, higher-timeframe EMA |
| `backtester/indicators/ema.py` (modify) | `zlema()` |
| `backtester/strategies/patterns.py` (new) | `PatternStrategy` + six strategies |
| `backtester/optimise/search.py` (modify) | `PatternSpace` + six spaces, `SPACES`, ClassVars for defaults |
| `backtester/validate.py` (modify) | auto `bars_per_day`, default `min_trades` / `validate_years` |
| `backtester/dashboard/pooled.py` (new), `backtester/pooled.py` (new), `app/views/pooled.py` (new), `app/main.py` | pooled summary: library, CLI, page |
| `README.md`, `PLAN.md` | docs |
| tests: `test_fills.py`, `test_orders.py`, `test_zones.py`, `test_candles.py`, `test_pattern_strategies.py`, `test_pooled.py`, additions to `test_dashboard.py` | |

---

### Task 1: Engine fill prices

**Files:**
- Modify: `backtester/engine/backtest.py`, `backtester/engine/trades.py`, `backtester/strategies/base.py`, `backtester/optimise/evaluate.py`, `backtester/reserve.py` (`frame_results`/`result_frame` carry `exit_price`)
- Test: `tests/test_fills.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Fills: entry: torch.Tensor; exit: torch.Tensor` — both length T, **bar-aligned** (index b = market bar b). `entry[b]`: price at which the position held during bar b starts (NaN = bar b's open). `exit[b]`: price at which it ends (NaN = bar b+1's open). Method `window(start, stop) -> Fills`.
  - `run_backtest(market, positions, costs=None, fills: Fills | None = None) -> BacktestResult`. Position p_t is held during bar t+1, so start_t = entry[t+1] or open[t+1], end_t = exit[t+1] or open[t+2]; `gross_t = p_t * (end_t / start_t - 1)`; `entry_prices = start`. Costs, turnover and financing unchanged. With `fills=None` the code path is exactly today's.
  - `BacktestResult.exit_prices: torch.Tensor | None = None` (new last field; set to `end` by `run_backtest`; carried by `detach`, `concat_results` (None if any part is None)).
  - `trade_log`: `exit_price` = `exit_prices[j]` when `exit_prices` is not None, else today's `entry_prices[j+1]`.
  - `Strategy.execution(self, market) -> tuple[torch.Tensor, Fills | None]`, default `(self.positions(market, soft=False), None)`.
  - `backtest_window` hard path calls `strategy.execution(market.window(lo, hi))` under `no_grad`, slices positions and fills by `start - lo`, passes `fills` to `run_backtest`.

- [ ] **Step 1: Write failing tests** in `tests/test_fills.py`:
  - `test_no_fills_is_bit_identical`: for `EMACrossover(8, 30)` on `random_walk()` (from `tests/test_rules.py`), `run_backtest(m, pos, fills=None).net` equals today's result via `torch.equal` (compare against a `Fills` of all-NaN too: same `net` exactly).
  - `test_entry_fill_inside_bar`: 6 bars, opens `[1.00, 1.00, 1.02, 1.03, 1.04, 1.05]`, positions `[0, 1, 1, 0, 0, 0]`, `fills.entry[2] = 1.015`: `gross[1] == 1*(1.03/1.015 - 1)`, `entry_prices[1] == 1.015`.
  - `test_exit_fill_inside_bar`: positions `[0, 1, 1, 0, 0, 0]`, `fills.exit[3] = 1.035`: `gross[2] == 1.035/1.03 - 1`, trade log `exit_price == 1.035`.
  - `test_entry_and_exit_in_one_bar`: positions `[0, -1, 0, 0, 0, 0]`, entry[2]=1.021, exit[2]=1.025 → `gross[1] == -(1.025/1.021 - 1)`.
  - `test_trade_open_at_window_end`: a position held to the last decision → trade log row with NaN `exit_price` (as today).
  - `test_backtest_window_passes_fills`: a tiny `Strategy` subclass whose `execution` returns fixed positions and fills; `backtest_window(s, m, 10, 40)` equals `run_backtest(m.window(10, 42), pos[10:42], fills=fills.window(10, 42))`.
- [ ] **Step 2: Run** `.venv/bin/pytest -q tests/test_fills.py` — expect failures (`Fills` undefined).
- [ ] **Step 3: Implement** the interfaces above. `reserve.result_frame` adds `exit_price`/`bh_exit_price` columns and `frame_results` reads them when present (old artifacts without them still load).
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass (existing tests prove bit-identity), `ruff` clean.

---

### Task 2: Order simulator

**Files:**
- Create: `backtester/patterns/__init__.py`, `backtester/patterns/orders.py`
- Test: `tests/test_orders.py`

**Interfaces:**
- Consumes: `Fills` (Task 1).
- Produces:
  - `@dataclass(frozen=True) class Setup: bar: int; direction: int; entry: float; stop: float; target: float` (direction +1 long / −1 short; valid only if stop < entry < target for longs, mirrored for shorts; invalid setups are skipped).
  - `@dataclass(frozen=True) class TradeInfo: setup_bar: int; entry_bar: int; exit_bar: int; direction: int; entry: float; exit: float; stop: float; target: float; reason: str` (`reason` in `"stop" | "target" | "time" | "open"`; `exit_bar = -1`, `exit = nan` while open at the end).
  - `@dataclass class SimResult: positions: np.ndarray; fills: Fills; trades: list[TradeInfo]` (`positions` float, length T, engine convention: `positions[b-1]` = position held during bar b).
  - `simulate(open, high, low: np.ndarray, setups: list[Setup], *, max_hold: int = 20, entry_bars: int = 1, long_only: bool = False) -> SimResult`.
- Rules (long; short mirrored): an order from setup at bar s is live in bars s+1 … s+`entry_bars`; it fills in bar b if `high[b] >= entry`, at `max(open[b], entry)`. In the entry bar, if `low[b] <= stop` the trade exits at `stop` in that same bar (stop first). From the next bar: if `open[b] <= stop` exit at `open[b]`; elif `open[b] >= target` exit at `target`; elif `low[b] <= stop` exit at `stop`; elif `high[b] >= target` exit at `target`. After `max_hold` bars held, exit at the next bar's open (no intrabar fill). One trade at a time: setups arriving while an order is pending or a trade is open are ignored. Setups with `bar >= T-1` are ignored.

- [ ] **Step 1: Write failing tests** in `tests/test_orders.py` using hand-built arrays (8–15 bars each):
  - `test_stop_entry_fills_at_entry_price` and `test_gap_above_entry_fills_at_open`.
  - `test_order_expires_after_entry_bars` (never reached in bar s+1 → no trade).
  - `test_target_hit_exits_at_target`, `test_stop_hit_exits_at_stop`.
  - `test_stop_wins_when_both_in_one_bar` (bar range covers stop and target → `reason == "stop"`).
  - `test_entered_and_stopped_in_the_same_bar` (Review Focus 5): entry bar also reaches the stop → entry and exit in one bar, exit price = stop, `positions[b-1] == 1`, `positions[b] == 0`, `fills.entry[b]` and `fills.exit[b]` set.
  - `test_weekend_gap_through_stop_exits_at_open` (Review Focus 2): open of bar b below the stop → exit at `open[b]`, loss > 1R.
  - `test_gap_through_target_fills_at_target_not_open`.
  - `test_time_stop_after_max_hold`: `max_hold=3`, neither hit → held exactly 3 bars, `reason == "time"`, no intrabar exit fill.
  - `test_trade_open_at_end` (Review Focus 4): trade still open at the last bar → `reason == "open"`, no crash.
  - `test_overlapping_setups_ignored`, `test_invalid_setup_skipped`, `test_long_only_skips_shorts`.
  - `test_sim_result_through_engine`: feeding `SimResult` into `run_backtest` gives per-trade compounded gross equal to `direction * (exit/entry - 1)` for each closed trade (within 1e-12).
- [ ] **Step 2: Run** `.venv/bin/pytest -q tests/test_orders.py` — fails.
- [ ] **Step 3: Implement** `simulate` as a single forward loop over bars (only bars with a pending order or open trade do work; jump between setups otherwise).
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 3: Zones (A) with confidence (B)

**Files:**
- Create: `backtester/patterns/zones.py`
- Test: `tests/test_zones.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ZoneParams: swing: int = 3; lookback: int = 100; tol: float = 0.5; touches: int = 2; bandwidth: float = 0.3; confidence: float = 0.0; use_density: bool = True` (`lookback` in bars).
  - `@dataclass(frozen=True) class Zone: level: float; low: float; high: float; touches: int; confidence: float`.
  - `swing_points(high, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]`: bool arrays; bar i is a swing high if `high[i] > max(high[i-k:i])` and `high[i] >= max(high[i+1:i+k+1])` (swing low mirrored); bars without k bars on both sides are False.
  - `class ZoneFinder(high, low, close, atr: np.ndarray, params: ZoneParams)` with:
    - `at(t: int) -> list[Zone]`: zones known at bar t's close, sorted by level. Uses swing points with `i + k <= t` and `i > t - lookback`; sorts their prices (highs and lows together) and merges neighbours closer than `tol * atr[t]`; clusters with ≥ `touches` points become zones: level = mean, band = level ± `tol * atr[t] / 2`. Confidence = density(level) / max density over 200 evenly spaced prices spanning the window's close range, where density(x) = mean over bars j in (t − lookback, t] of `exp(-0.5 * ((close[j] - x) / (bandwidth * atr[t]))**2)`. If `use_density`, zones with confidence < `params.confidence` are dropped. Results cached per t.
    - `containing(t, price) -> Zone | None`: a zone at t whose band contains `price`.
    - `next_beyond(t, price, direction, min_distance) -> Zone | None`: nearest zone with `level - price >= min_distance` (direction +1) or `price - level >= min_distance` (−1).

- [ ] **Step 1: Write failing tests** in `tests/test_zones.py`:
  - `test_swing_points_need_k_bars_each_side` (hand-built highs; exact indices).
  - `test_zone_uses_swing_only_k_bars_later`: a swing low at bar 50 with k=3 is absent from `at(52)` and present in `at(53)`.
  - `test_no_look_ahead_in_zones`: for `random_walk(1500)`, zones at t=900 are identical when bars after 900 are replaced (same splice as `tests/test_rules.py::test_no_look_ahead`).
  - `test_clusters_merge_within_tolerance_and_count_touches`: three swing lows within 0.2 ATR and one 3 ATR away, `touches=2` → one zone with `touches == 3`.
  - `test_confidence_in_unit_interval_and_higher_where_price_lingers`: two levels each touched twice, price spent many bars near one → its confidence higher; all confidences in [0, 1].
  - `test_use_density_false_keeps_low_confidence_zones` and `test_confidence_threshold_drops_zones`.
  - `test_next_beyond_respects_min_distance`.
  - `test_zone_finder_is_fast`: 25 000 bars, `at()` on 500 random bars in < 0.5 s.
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.** Precompute swing arrays once; in `at(t)` select confirmed swing indices with `np.searchsorted` on sorted index arrays.
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 4: Candle and zone patterns

**Files:**
- Create: `backtester/patterns/candles.py`
- Test: `tests/test_candles.py`

**Interfaces:**
- Consumes: `ZoneFinder`, `Zone` (Task 3).
- Produces: `@dataclass(frozen=True) class Candidate: bar: int; direction: int; entry: float; stop: float; extreme: float` (`extreme`: the price that must sit in a zone, e.g. the tail's tip). All detectors take NumPy arrays `o, h, l, c, atr` and return `list[Candidate]`, scanning bars from `start` (default `room` or what the pattern needs) to the end. Bullish versions below; bearish mirrored. `rng = h - l`.
  - `kangaroo_tail(o, h, l, c, atr, *, size_mult, room=7, buffer=0.1)`: `rng[t] >= size_mult*atr[t]`; `min(o[t], c[t]) >= l[t] + rng[t]*2/3`; `l[t] < min(l[t-room:t])`. entry `h[t]`, stop `l[t] - buffer*atr[t]`, extreme `l[t]`.
  - `big_shadow(o, h, l, c, atr, *, room, buffer=0.1)`: `h[t] > h[t-1]`, `l[t] < l[t-1]`, `rng[t] > max(rng[t-room:t])`, `c[t] >= l[t] + 0.75*rng[t]`. entry `h[t]`, stop `l[t] - buffer*atr[t]`, extreme `l[t]`.
  - `big_belt(o, h, l, c, atr, *, size_mult, gap=0.05, buffer=0.1)`: `o[t] <= c[t-1] - gap*atr[t]` (gap down), `o[t] - l[t] <= 0.1*rng[t]`, `rng[t] >= size_mult*atr[t]`, `c[t] > o[t]`. entry `h[t]`, stop `l[t] - buffer*atr[t]`, extreme `l[t]`.
  - `wammie_moolah(o, h, l, c, atr, finder, *, gap_min, bounce=1.0, buffer=0.1)`: at t, a zone Z = `finder.containing(t, l[t])`, `c[t] > max(o[t], Z.high)`; an earlier bar u with `gap_min <= t-u <= finder.params.lookback`, `Z.low <= l[u] <= Z.high` (zone as known at t), `l[t] >= l[u]`, and `max(h[u+1:t]) >= Z.high + bounce*atr[t]`. entry `h[t]`, stop `l[t] - buffer*atr[t]`, extreme `l[t]`. Use the most recent qualifying u.
  - `last_kiss(o, h, l, c, atr, finder, *, kiss_bars, buffer=0.1)`: at t, a zone Z in `finder.at(t)` and a breakout bar u in `[t-kiss_bars, t-1]` with `c[u-1] <= Z.high < c[u]`, `min(c[u:t]) >= Z.low`, and at t `l[t] <= Z.high`, `c[t] > Z.high`, `c[t] > o[t]`. entry `h[t]`, stop `Z.low - buffer*atr[t]`, extreme `l[t]`.
  - `at_zone(finder, cand) -> bool`: `finder.containing(cand.bar, cand.extreme)` exists with level below the entry for longs (above for shorts).

- [ ] **Step 1: Write failing tests** in `tests/test_candles.py`, each with a hand-built candle sequence (ATR passed as a constant array so thresholds are exact) that the detector finds, plus a near-miss it must not find:
  - Kangaroo Tail: found; not found when the close is in the middle third; not found without room to the left; bearish mirror found.
  - Big Shadow: found; not found when not larger than the previous `room` ranges.
  - Big Belt: found after a gap down; not found without the gap.
  - Wammie: two touches 10 bars apart with a 1.5-ATR bounce → found with `gap_min=5`; not found with `gap_min=12`; Moolah mirror.
  - Last Kiss: breakout then return within 4 bars → found with `kiss_bars=5`; not found with `kiss_bars=3`.
  - `test_detectors_only_use_bars_up_to_t`: for every detector, candidates with `bar <= 900` unchanged when bars after 900 are replaced (on `random_walk(1500)` with real ATR and a `ZoneFinder`).
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.** Vectorise the single-bar conditions with NumPy; loop only over bars that pass them for the zone-based checks.
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 5: Trend filters and ZLEMA

**Files:**
- Modify: `backtester/indicators/ema.py`, `backtester/indicators/__init__.py`
- Create: `backtester/patterns/trend.py`
- Test: add to `tests/test_indicators.py`; create `tests/test_trend.py`

**Interfaces:**
- Produces:
  - `zlema(x: torch.Tensor, period: float) -> torch.Tensor`: `ema(2*x - x_lagged, period_to_alpha(period))` with lag `L = round((period - 1) / 2)`, `x_lagged[t] = x[max(t - L, 0)]`.
  - `trend_direction(timestamps, close: np.ndarray, timeframe: str, *, kind: str, period: float) -> np.ndarray` (int8, +1 / −1 / 0 when equal): `kind="ema"`: sign(close − EMA); `"zlema"`: sign(close − ZLEMA); `"htf_ema"`: the next timeframe up (`1h→4h`, `4h→1d`, `1d→1w`), buckets aligned exactly as `backtester.data.resample` aligns them (FX day ends 22:00 UTC; weekly buckets end Friday 22:00 UTC), EMA over **completed** bucket closes, compared with the last completed bucket's close; bars before the first completed bucket get 0.
- [ ] **Step 1: Write failing tests:** `test_zlema_matches_pandas` (pandas `ewm(span=period, adjust=False)` of `2x - x.shift(L)` with the first values back-filled as above, `period` 9 and 20); `tests/test_trend.py`: `test_trend_signs` on a rising then falling series; `test_htf_uses_only_completed_buckets` (changing the bars of the current, unfinished 4h bucket never changes `htf_ema` trend for 1h bars in it); `test_htf_buckets_match_resample` (bucket closes equal `resample(hourly, Timeframe.H4)` closes on `synthetic_hourly()` from `tests/test_dashboard.py`).
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 6: Pattern strategies

**Files:**
- Create: `backtester/strategies/patterns.py`
- Modify: `backtester/strategies/__init__.py`
- Test: `tests/test_pattern_strategies.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `class PatternStrategy(Strategy)`: `__init__(self, zone: ZoneParams, *, use_zones=True, long_only=False, buffer=0.1, min_rr=1.0, target_r=2.0, max_hold=20, entry_bars=1)`. Subclasses implement `candidates(self, o, h, l, c, atr, finder, market) -> list[Candidate]` and `pattern_params() -> dict`.
  - `setups(market) -> tuple[list[Setup], ZoneFinder]`: drop candidates with `bar < warmup()`; if `use_zones` (and the subclass `needs_zone_check` ClassVar is True) keep only `at_zone`; target = `finder.next_beyond(bar, entry, direction, min_rr * |entry - stop|)` level, else `entry + direction * target_r * |entry - stop|`.
  - `simulation(market) -> SimResult` (cached on the market object id for the indicators call), `execution(market) -> (tensor positions, Fills)`, `positions(market, soft=False)` (soft raises `NotImplementedError`), `warmup() = zone.lookback + zone.swing + extra_warmup()`.
  - `indicators(market)`: `"support"` and `"resistance"` (nearest zone level below / above the close at each bar, NaN if none; group `"zone"`), `"stop"` and `"target"` (step lines while a trade is open, NaN otherwise; dashed; groups `"stop"`/`"target"`).
  - `describe()`: flat dict of zone params, pattern params and exit settings, all rounded to 3 dp for floats.
  - Subclasses and `name`s: `KangarooTail(zone, size_mult, room=7)` `kangaroo_tail`; `BigShadow(zone, room)` `big_shadow`; `WammieMoolah(zone, gap_min)` `wammie_moolah` (`needs_zone_check=False`: zones intrinsic; raises `ValueError` if `use_zones=False`); `LastKiss(zone, kiss_bars)` `last_kiss` (same); `BigBelt(zone, size_mult)` `big_belt`; `TrendyKangaroo(zone, trend_period, trend="ema", size_mult=1.5)` `trendy_kangaroo` (`needs_zone_check=False`; keeps tails whose direction equals `trend_direction` at the bar; `extra_warmup` = `trend_period × 3`, or × bars per higher bar for `htf_ema`).
- [ ] **Step 1: Write failing tests** in `tests/test_pattern_strategies.py`, parametrised over all six with small zone params (`swing=3, lookback=60`) on a 3000-bar random walk with occasional injected tails (helper `pattern_walk()`):
  - `test_no_look_ahead` — **adjusted for stop entries**: positions up to k−1 and `simulation(...).trades` with `setup_bar <= k` unchanged when bars after k are replaced (a position at index k is the holding during bar k+1 and may depend on bar k+1's fill).
  - `test_positions_hard_flat_through_warmup` and `test_soft_raises`.
  - `test_trades_respect_stop_and_target`: every closed trade's exit equals its stop, its target, or an open price (time stop / gap).
  - `test_targets_at_least_min_rr`: every trade's `|target - entry| >= min_rr * |entry - stop| - 1e-12`.
  - `test_use_zones_false_trades_at_least_as_often` (Kangaroo Tail, Big Shadow, Big Belt) and `test_zone_defined_patterns_refuse_use_zones_false`.
  - `test_long_only` (no negative positions).
  - `test_price_scale_invariance` (Review Focus 3): all prices × 100 → identical positions.
  - `test_execution_matches_trade_list`: `backtest_window` trade log entries/exits equal `simulation().trades` inside the window.
  - `test_indicator_lines_present` and `test_speed`: 25 000-bar window under 1 s (Global Constraints).
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 7: Search spaces

**Files:**
- Modify: `backtester/optimise/search.py`
- Test: add to `tests/test_pattern_strategies.py` and extend `tests/test_rules.py` parametrisations over `SPACES` (they already iterate `sorted(SPACES)`; make them pass for the new spaces)

**Interfaces:**
- Produces:
  - `_Space` ClassVars: `default_min_trades: int = 10`, `daily_validate_years: float = 1.0`.
  - `@dataclass(frozen=True) class PatternSpace(_Space)` with range fields named `<dim>_min`/`<dim>_max` for `tol, zone_days, swing, touches, bandwidth, confidence` (values from Global Constraints), flags `use_zones=True, use_density=True, long_only=False`, `bars_per_day: float = 1.0`, exit fields `buffer, min_rr, target_r, max_hold, entry_bars`, `default_min_trades = 5`, `daily_validate_years = 2.0`. `dimensions()` order: `tol, zone_days, swing, touches, bandwidth, confidence`, then the pattern's dims; `bandwidth` and `confidence` omitted when `use_density=False`. `from_params` converts `zone_days` → `lookback = round(zone_days * bars_per_day)`. `max_lookback() = ceil(zone_days_max * bars_per_day) + swing_max + extra` (`extra`: Trendy `trend_period_max × 3`, or × bars per higher bar for `htf_ema`).
  - Spaces (registered in `SPACES`): `KangarooTailSpace` (`size_mult`), `BigShadowSpace` (`room` int), `WammieMoolahSpace` (`gap_min` int), `LastKissSpace` (`kiss_bars` int), `BigBeltSpace` (`size_mult`), `TrendyKangarooSpace` (`trend_period` log; field `trend: str = "ema"` choice of `ema | zlema | htf_ema`; `size_mult = 1.5` fixed). `make_space` must parse string fields (`trend`) — extend its type dispatch.
- [ ] **Step 1: Write failing tests:** every new space builds valid strategies for 40 random trials and round-trips through logged params (existing parametrised tests over `SPACES`); `test_zone_days_scale_with_timeframe` (`bars_per_day=24` → lookback 24× the daily one, and `max_lookback` likewise); `test_density_off_drops_two_dimensions`; `test_trend_choice_parsed` (`make_space("trendy_kangaroo", {"trend": "zlema"})`; unknown value → `ValueError`).
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 8: Command line and walk-forward

**Files:**
- Modify: `backtester/validate.py`
- Test: `tests/test_pattern_strategies.py` (walk-forward), `tests/test_validate_cli.py` (new)

**Interfaces:**
- `--min-trades` default `None` → `space.default_min_trades`; `--validate-years` default `None` → `space.daily_validate_years` on `1d`, else `1.0`. If the space has a `bars_per_day` field and the user didn't set it with `--space`, set it from the timeframe (`1d` 1, `4h` 6, `1h` 24). All are logged as before (`space_bars_per_day`, `min_trades`, `validate_years`), so replay and reserve rebuild them.
- [ ] **Step 1: Write failing tests:** `test_walk_forward_runs_with_every_pattern` (as `tests/test_rules.py::test_walk_forward_runs_with_every_strategy`, `n_trials=4`, `min_trades=1`, on `market_4h(3)`); in `tests/test_validate_cli.py`, using a temp settings file and synthetic store (pattern from `tests/test_reserve.py::make_env`): `test_cli_sets_bars_per_day_and_defaults` (run `main([... "4h", "--strategy", "kangaroo_tail", "--trials", "3", "--random-runs", "2", "--no-track"])` with `walk_forward` monkeypatched to capture its arguments: space `bars_per_day == 6`, `min_trades == 5`, `validate_years == 1.0`; on `1d`, `validate_years == 2.0`); `test_rare_patterns_fail_with_a_clear_message` (Review Focus 1): `--min-trades 100000` → exit code 1 and stderr mentions `min_trades`.
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** tests and ruff — pass.

---

### Task 9: Dashboard support

**Files:**
- Modify: `tests/test_dashboard.py` (new fixture `pattern_env` logging one `kangaroo_tail` and one `trendy_kangaroo` run on the synthetic 4h data with small zone params), and only if needed `backtester/dashboard/charts.py`, `backtester/dashboard/replay.py`
- Test: `tests/test_dashboard.py`

**Interfaces:** none new; the Trades page draws `indicators()` lines and the trade markers it already draws.
- [ ] **Step 1: Write failing tests:** `test_replay_reproduces_pattern_runs` (no warnings; replayed validation Sharpe equals logged); `test_pattern_pages_render` (Trades, Performance, Metrics, Robustness, Compare, Reserve report: no exception); `test_trades_chart_has_zone_and_stop_lines` (`price_chart` traces include `support`, `resistance`, `stop`, `target`).
- [ ] **Step 2: Run** — expect failures only where the dashboard assumes something the new strategies break (fix those); if all pass immediately, note it and move on.
- [ ] **Step 3: Fix** whatever fails; restart nothing (the user's running dashboard is restarted after the whole plan).
- [ ] **Step 4: Run** full suite and ruff — pass.

---

### Task 10: Pooled summary

**Files:**
- Create: `backtester/dashboard/pooled.py`, `backtester/pooled.py` (CLI), `app/views/pooled.py`
- Modify: `app/main.py` (page "Pooled", icon `:material/merge:` after Compare)
- Test: `tests/test_pooled.py`

**Interfaces:**
- Consumes: `RunInfo`, `list_runs`, `load_artifact_csv` (`backtester/tracking/runs.py`); `oos_stats`, `luck_threshold`, `_setup` (`backtester/dashboard/compare.py`); `probabilistic_sharpe`, `return_moments` (`backtester/metrics/deflated.py`).
- Produces:
  - `pool_key(run) -> tuple[str, str, str, str]`: `(strategy, method, timeframe, setup)` where `setup = _setup(run.params)` (so controls like `use_density=false` pool separately).
  - `latest_per_pair(runs) -> dict[key, list[RunInfo]]`: for each key, the newest run per instrument.
  - `pooled_returns(runs: list[RunInfo]) -> pl.DataFrame`: columns `entry_time`, one `net_<INSTRUMENT>` per run, `net` = sum of the pair columns / number of runs (missing bars count as 0), sorted by time.
  - `pooled_summary(runs, all_runs) -> dict`: `pairs`, `sharpe` (annualised, `periods_per_year` from the pooled times), `psr`, `deflated` (benchmark `luck_threshold(all_runs) / sqrt(ppy)`), `trades` (sum of `oos_trades`), `beats_random` (mean of each run's fold `strategy_percentile`, read from its `folds.csv`), `positive_pairs` (count with `oos_sharpe > 0`), and `candidate: bool` = `deflated >= 0.95 and positive_pairs > pairs / 2`.
  - `pooled_table(all_runs) -> pl.DataFrame`: one row per key, best `deflated` first; plus `pair_table(runs) -> pl.DataFrame` (per-pair OOS Sharpe, trades, beats random).
  - CLI `python -m backtester.pooled [--strategy S] [--timeframe TF]` prints `pooled_table` and, with both filters, the per-pair table.
  - Page: the table with Strategy / Timeframe filters, a "Reserve candidate" column (✓ when `candidate`), selecting a row shows the per-pair table and the pooled equity curve (make `equity_chart`'s `baseline` optional, `BacktestResult | None`, and pass None; build the pooled `BacktestResult` from the `net` column with zero costs).
- [ ] **Step 1: Write failing tests** in `tests/test_pooled.py` with three synthetic logged runs (two instruments EURUSD/GBPUSD for `kangaroo_tail` 4h, plus an older duplicate EURUSD run): `test_latest_run_per_pair_is_used`; `test_pooled_net_is_equal_weight_with_missing_as_zero` (hand-checked rows); `test_summary_counts_and_candidate_rule`; `test_controls_pool_separately` (`use_density=false` run gets its own key); `test_pooled_page_renders` (AppTest); `test_cli_prints_table`.
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** full suite and ruff — pass.

---

### Task 11: Docs and the study

**Files:**
- Modify: `README.md` (strategy table rows for the six patterns; a "Naked Forex patterns" section: zones, confidence, exits, controls, pooled verdict and `python -m backtester.pooled`; dashboard list gains Pooled), `PLAN.md` (new milestone 9 "Naked Forex patterns" with status).

- [ ] **Step 1: Update docs** as above.
- [ ] **Step 2: Restart the dashboard** (stop the running Streamlit task, start it again on `0.0.0.0:8599`) and check the Trades page for one pattern run and the Pooled page visually (Playwright screenshot script in the scratchpad).
- [ ] **Step 3: Run the study** in the background, one script: for each of the six patterns, for each pair present in the store (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCHF, USDCAD, NZDUSD), for `1d 4h 1h`: `python -m backtester.validate PAIR TF --strategy P`; then on EURUSD only, controls `--space use_density=false` (all six) and `--space use_zones=false` (Kangaroo Tail, Big Shadow, Big Belt), and Trendy Kangaroo with `--space trend=htf_ema` and `--space trend=zlema`. Log every run.
- [ ] **Step 4: Report** `python -m backtester.pooled` output: per pattern and timeframe the pooled Sharpe, deflated, beats random, positive pairs, whether zones and density helped (controls vs defaults), and any reserve candidates. Do not run reserve tests; ask the user.
- [ ] **Step 5: Final check** — full suite and ruff pass; ask the user whether to commit and push.
