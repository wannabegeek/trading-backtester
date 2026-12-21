# Naked Forex price-action patterns: design

Date: 2026-12-21. Status: reviewed; awaiting approval.

## Intent

Find out whether the price-action patterns in *Naked Forex* (Nekritin & Peters) have
a real, tradeable edge on FX, judged the same way as every other strategy in this
backtester: walk-forward out-of-sample results, buy-and-hold and random-entry
baselines, deflated Sharpe across trials and runs, and finally a one-off reserve
test. The aim is a verdict, not a trading tool: "these patterns beat luck on these
pairs and timeframes" or "they don't".

The book's patterns only count at support/resistance **zones**, which its authors
draw by eye. Here zones must come from a parameterised rule that is tuned on each
training window, so they are never fitted with hindsight.

## Goals

- Six pattern strategies: Kangaroo Tail, Big Shadow, Wammie/Moolah, Last Kiss,
  Big Belt, Trendy Kangaroo. Each a strategy in `backtester/strategies/` with an
  Optuna search space, runnable with `python -m backtester.validate ... --strategy <name>`.
- One shared zone detector (approach A, below) with a time-at-price confidence
  weighting (approach B), used by every pattern.
- Book-style exits: a stop just beyond the pattern and a target at the next zone,
  simulated bar by bar against high and low.
- Dashboard support: patterns and zones visible on the Trades chart, landscapes
  and Compare working as for other strategies.
- Results on EURUSD and the six other FX majors (GBPUSD, USDJPY, AUDUSD, USDCHF,
  USDCAD, NZDUSD), daily, 4-hour and hourly.

## Non-goals

- Fundamentals, news, or anything beyond OHLC bid/ask bars.
- Live trading or alerting.
- Position sizing by confidence (confidence filters trades; every trade is size 1).
- Gradient tuning of these strategies (their rules are discrete; Optuna only).
- Changing the exits of the existing strategies (EMA, MACD, RSI, Bollinger,
  Donchian). The stop/target machinery is built so they *could* use it later.

## Anti-goals (would make this a failure even if it runs)

- **Look-ahead.** A swing point is only known k bars after it happens; a zone or
  pattern that uses it earlier invalidates every result. Must be tested like the
  existing `test_no_look_ahead`.
- Zones or confidence fitted on validation or reserve data.
- So many tuned parameters that the deflated Sharpe can never pass; keep each
  strategy to about 7 tuned parameters, with the rest fixed and overridable via
  `--space`.
- Over-optimistic fills: assuming the target is hit before the stop inside one bar,
  or filling a stop at its price when the market gapped through it.

## Constraints from the existing code

- Strategies are `torch.nn.Module`s returning one position per bar from
  information up to that bar's close; the engine (`backtester/engine/backtest.py`)
  fills at the next bar's open and scores open-to-open returns, with costs on
  turnover (half spread + slippage + commission) and swap. Price-level fills
  (stops, targets, stop-entry orders) are not supported today.
- Rule strategies build positions from entry/exit booleans via `hold_positions`
  (`backtester/strategies/base.py`), with entries suppressed in the warm-up.
- Search spaces are frozen dataclasses with `dimensions()`, `from_params()`,
  `max_lookback()` (sets the walk-forward gap), registered in `SPACES`
  (`backtester/optimise/search.py`); `--space key=value` overrides any field.
- Trades must stay reproducible from logged parameters: the dashboard replays
  each fold and checks the validation Sharpe matches the log.
- Market data: `Market` has mid open/high/low/close and spread per bar; prices
  differ in scale by pair (USDJPY ~150 vs EURUSD ~1.1), so all distances are in
  ATR multiples, not pips.

## Approaches considered (zones)

- **A. Clusters of swing points (chosen).** Swing highs/lows, grouped when within a
  tolerance; a level touched at least m times is a zone. Closest to how the book
  draws zones (where price turned).
- **B. Time at price.** A smoothed histogram of closes; its peaks are zones. Finds
  congestion rather than turning points, so not used to *find* zones, but
  **chosen as A's confidence weighting** (below).
- **C. Fixed levels** (round numbers, prior day/week highs and lows). Not learned,
  further from the book. Rejected.

Patterns are discrete, so gradient tuning brings little; Optuna tunes everything.

## Design

### Zones (A) with confidence (B)

At each bar t, using only bars up to t:

1. **Swing points.** Bar i is a swing high if its high is above the highs of the k
   bars before it and at least the highs of the k bars after it (swing low
   mirrored). It becomes known at bar i + k, and is used only from then on.
2. **Clusters.** Take the swing points known at t whose bar i lies within the last
   N bars. Sort by price and merge neighbours closer than `tol × ATR(t)` (ATR
   Wilder, period 14, fixed). Each cluster with at least m points is a zone:
   level = mean of its prices, band = level ± tol × ATR(t) / 2, touches = count.
3. **Confidence (B).** Time-at-price density at the zone level over the same N bars:
   mean over bars j of a Gaussian kernel on (close_j − level) / (bw × ATR(t)),
   divided by the maximum of that density over the N bars' price range, giving a
   score in [0, 1]. A zone is used only if confidence ≥ `density_min`.
   `use_density=false` switches this off (all zones pass), so runs with and
   without B can be compared on the Compare page.
4. `use_zones=false` drops the zone requirement *for entries only* (patterns trade
   anywhere), as a control: does the zone filter add anything? Zones are still
   computed for targets, so exits are unchanged and the control isolates the filter.
   It applies to Kangaroo Tail, Big Shadow and Big Belt; Wammie/Moolah and Last Kiss
   are defined by zones and have no such control. *(My call.)*

Tuned zone parameters: k (2–10, integer), N, tol (0.1–1.5 ATR), m (2–5, integer),
bw (0.1–1.0 ATR), density_min (0–0.8).

N is searched in **calendar time**, `zone_days` 20–250 trading days (log scale),
converted to bars per timeframe (×1 daily, ×6 4-hour, ×24 hourly), so a zone means
the same span on every timeframe and the daily walk-forward gap stays about a year
rather than four. *(My call, from the builder check.)*

Zones are only needed where a pattern candidate occurs, so they should be computed
lazily at candidate bars rather than at every bar (patterns are rare; a full
per-bar computation over 100k hourly bars × 100 Optuna trials × 11 folds is too
slow). The builder chooses the data structure; a target is a single training-window
backtest in well under a second on hourly data.

"At a zone" means the pattern's extreme (e.g. a kangaroo tail's tip) is inside a
zone's band: a support zone (below the close) for a long, resistance for a short.

### Patterns

Definitions below are my reading of the book. **The user decided to build them as
written** (2026-12-21) rather than check them against the book first. The thresholds
marked *tuned* are search dimensions; others are fixed defaults overridable with
`--space`.

- **Kangaroo Tail** (`kangaroo_tail`). One candle whose range is at least
  `size_mult` (*tuned*, 1–3) × ATR; open and close both in the top third of the
  range (bullish; bottom third for bearish), so a long tail points away; the tail's
  tip pokes beyond the previous `room` bars (fixed 7), i.e. "room to the left";
  the tip is at a zone. Entry: long above the candle's high (stop order). Stop: just
  beyond the tip.
- **Big Shadow** (`big_shadow`). Two candles; the second has a higher high and lower
  low than the first, is the largest range of the previous `room` bars, and closes
  in its top quarter (bullish) or bottom quarter (bearish), with its extreme at a
  zone. Entry beyond the second candle's close-side extreme; stop beyond its other
  extreme. *Tuned:* `room` (5–30, integer).
- **Wammie / Moolah** (`wammie_moolah`). Double bottom (Wammie, long) or double top
  (Moolah, short) at a zone: two touches of the same zone at least `gap_min` bars
  apart (*tuned*, 3–30, integer) with a bounce between them, the second touch
  holding above (below) the first's low (high). Entry above the high of the second
  touch's candle; stop beyond the second touch.
- **Last Kiss** (`last_kiss`). A close beyond a zone (breakout), followed within
  `kiss_bars` (*tuned*, 2–20, integer) by a return to the zone that closes back in
  the breakout direction. Entry beyond that candle; stop on the far side of the zone.
- **Big Belt** (`big_belt`). A candle that opens beyond the previous close (a gap;
  in FX usually the Sunday/Monday open), opens at or near its own low (bullish) or
  high (bearish), and has a range ≥ `size_mult` (*tuned*) × ATR, at a zone. Entry
  beyond its close-side extreme; stop beyond its open.
- **Trendy Kangaroo** (`trendy_kangaroo`). A Kangaroo Tail in the direction of the
  trend: bullish tails only while in an uptrend, bearish only in a downtrend. The
  zone requirement is relaxed: the pullback is the setup, so a tail counts anywhere;
  zones are still used for targets (so the zone dimensions stay in its space).
  Trend measure, chosen by the `trend` setting (fixed per run, not tuned, so each
  choice is a separate logged run compared on the Compare page):
  - `ema` (default): close above / below an EMA of `trend_period` (*tuned*,
    20–200, log).
  - `htf_ema`: the same test on the next timeframe up (1h → 4h, 4h → 1d, 1d →
    weekly), using only completed higher-timeframe bars.
  - `zlema`: zero-lag EMA, EMA of 2·close_t − close_{t−(period−1)/2}; turns sooner
    but flips more in sideways markets.
  *(Alternatives are my call after the user asked about ZLEMA; EMA slope, two-EMA
  and ADX were discussed but not included.)*

Each strategy is long/short by default; `--long-only` works as for the others.

### Orders and exits (engine)

Patterns enter on a **stop order** beyond the pattern candle, then exit at a
**stop** or a **target**, so the engine needs price-level fills:

- An entry order placed at the pattern bar's close lives for `entry_bars` bars
  (fixed 1: the next bar only); it fills if the bar trades through the price,
  at that price, or at the open if the bar opened beyond it (gap).
- Stop: fills at the stop price, or the open if gapped through. Target: the next
  zone in the trade's direction at entry time (the nearest zone beyond entry); if
  there is none, `target_r` × the stop distance (fixed 2). Fills at the target
  price (no improvement on gaps through a target, to stay conservative: fill at the
  target price, not the better open, is the builder's call either way as long as
  it is not optimistic).
- **If stop and target are both inside one bar's range, the stop is assumed hit
  first.**
- Minimum reward:risk: if the next zone is closer than `min_rr` (fixed 1) × the stop
  distance, the next zone beyond that is used; if there is none, the 2R fallback.
  Trades are not skipped for this. *(My call.)*
- Time stop: exit at the open after `max_hold` bars (fixed 20) if neither is hit.
- One position at a time; a new pattern while in a trade is ignored.
- Costs as today: half spread + slippage + commission on each fill, swap while held.

The result must still be a `BacktestResult` (per-bar positions, gross, costs,
financing, net, entry times) so metrics, the trade log, baselines, MLflow logging,
replay and the dashboard keep working. The builder decides how: e.g. per-bar
returns that use the fill price instead of the open on bars where a fill happens.
Existing strategies must produce bit-identical results to today.

The random-entry baseline should be checked for compatibility: it matches trade
count and holding periods, which still makes sense for these strategies.

### Search spaces

Each pattern space = the six zone dimensions + its one or two pattern dimensions
(about 7–8). `max_lookback()` = N_max (in bars for the run's timeframe) + k_max (plus `trend_period` for Trendy
Kangaroo), which sets the walk-forward gap. Flags: `use_zones`, `use_density`,
`long_only`. Every fixed value above is a field overridable with `--space`.

If 7–8 dimensions prove too many for 100 trials, the builder may fix m = 2 and
k = 3 by default (both overridable) and note it.

### Dashboard

- Trades page: a marker on each pattern bar (as for entries now), the active
  support/resistance zones drawn as bands over the price (e.g. the nearest zone
  above and below at each bar as step lines via `IndicatorLine`), and the
  stop/target of each trade.
- Robustness landscapes grid the first two dimensions, so order dimensions so the
  first two are the most informative (suggest tol and N).
- Compare: nothing new beyond the strategy names; the `use_zones` / `use_density`
  flags show in the Setup column.

### Judging rare patterns: per pair, pooled summaries (user decision)

Patterns at zones are rare, especially on daily bars, so:

- Tuning stays **per pair**, as for every other strategy.
- `min_trades` defaults to **5** for these strategies (instead of 10), and daily runs
  use **2-year validation windows** (`--validate-years 2`); 4-hour and hourly keep 1
  year. Both remain overridable.
- A new **pooled summary** per pattern and timeframe: the out-of-sample (validation)
  returns of the latest run for each pair, combined into one record (an equal-weight
  portfolio across pairs, bar times aligned; pairs not trading contribute zero),
  with its Sharpe, P(Sharpe > 0), deflated Sharpe (N = all logged runs, as on
  Compare), trade count, and beats-random (pooled from each pair's baseline). Also
  the per-pair breakdown beside it. Shown on a new dashboard section (on Compare or
  its own page: builder's call) and printable from the command line.
- The verdict for a pattern is its pooled summary. A pattern is a reserve-test
  candidate if its pooled deflated Sharpe clears 95% on at least one timeframe and it
  is positive on most pairs; the reserve test itself needs the user's go-ahead.
- Tuning one parameter set across all pairs together was considered and rejected
  for now: the search, logging, replay and dashboard all assume one pair at a time.

### Running the study

For each pattern: walk-forward with defaults on all seven pairs × 1d/4h/1h, plus
`use_density=false` and `use_zones=false` controls on EURUSD (and any pair where a
pattern looks promising). Every run is logged, so all count towards the Compare
page's luck threshold. Report per pattern: out-of-sample Sharpe per pair and
timeframe, deflated, beats-random, and whether zones / density added anything.
Judge each pattern on its pooled summary (above). Reserve tests only after the user
agrees.

## Testing

- No look-ahead for every pattern and for zones (changing bars after t never
  changes positions or zones at or before t), as in `tests/test_rules.py`.
- Swing points appear exactly k bars late; clusters merge within tolerance; touches
  counted correctly; confidence in [0, 1] and higher for a level price lingered at.
- Each pattern detected on a hand-built candle sequence and not on near-misses.
- Fills: stop-entry, stop, target, gap-through at the open, stop-first when both in
  one bar, time stop; costs charged per fill.
- Existing strategies unchanged (current tests, plus replay of logged runs).
- Walk-forward runs end to end with each new strategy; dashboard pages render.

## Left to the builder

Data structures and vectorisation for zones and fills; how price-level fills are
expressed inside `BacktestResult`; module layout (suggest `backtester/patterns/`
for zones and pattern detectors, strategies in `backtester/strategies/patterns.py`);
exact chart styling; performance tuning.

## Decisions by the user

- Zones by clustering swing points (A), with time-at-price (B) as a confidence filter.
- Book-style stop and target exits.
- Build the pattern definitions as written.
- Judge per pair, with pooled out-of-sample summaries across pairs.

## Calls made without the user (check these)

- Confidence filters trades rather than sizing them.
- Book-style exits with fixed defaults (entry order valid 1 bar, 2R fallback
  target, 20-bar time stop, stop-first rule).
- ATR period 14 fixed; distances in ATR multiples.
- Existing strategies keep their exits; price exits available to them later.
- Trendy Kangaroo's trend measure (EMA) and relaxed zone rule.
- `min_trades` 5 and 2-year daily validation windows; the pooled-summary weighting
  (equal weight per pair) and the reserve-candidate rule.
- Zone lookback in calendar days, not bars; `use_zones` control is entry-only and only
  for the three patterns that make sense without zones; targets moved out to at
  least 1R rather than skipping the trade.
