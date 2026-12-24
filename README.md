# trading-backtester

Backtesting environment for stock and FX trading algorithms on daily, 4-hour and hourly OHLC data, with indicator parameters tuned by machine learning (PyTorch / Optuna) and a locked reserve of recent data for final out-of-sample testing.

See [PLAN.md](PLAN.md) for the full plan.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Tests that assert wall-clock time carry a `timing` marker and are skipped by default; run them with `pytest -m timing`.

## Download data

Fetch FX data from Dukascopy (free, no API key). This downloads 1-minute bid/ask candles, builds hourly bars, then 4-hour and daily bars, and prints a quality report:

```bash
python -m backtester.data.fetch EURUSD --start 2010-01-01
```

- Raw files are cached under `data/raw/`, so a re-run skips days already downloaded.
- Bars are stored as Parquet under `data/bars/` (git-ignored).
- Each day is two small downloads, so 15 years of one pair is about 11,000 requests. Expect it to take a while the first time.

## Load bars

```python
from backtester.data import load_bars

df = load_bars("EURUSD", "4h", start="2015-01-01T00:00:00Z")
```

- Timestamps are each bar's **open time in UTC**.
- Each bar has bid and ask OHLC, plus mid `open/high/low/close` and the closing `spread`.
- Daily bars run 17:00 to 17:00 New York time (the FX convention), and 4-hour bars are anchored to the same close, so they nest exactly inside daily bars.

## The locked reserve

`config/settings.toml` sets a fixed cutoff (currently **1 July 2025**). `load_bars` will not return any bar at or after it:

- an open-ended request is clipped to the cutoff;
- a request that explicitly reaches past the cutoff raises `HoldoutAccessError`;
- instruments listed in `reserved_instruments` are refused entirely.

To use the reserve, pass `holdout=True` with a `reason`. Every such load is appended to `data/holdout_access.jsonl` with the time, user, reason and git commit:

```python
df = load_bars("EURUSD", "1h", start="2025-07-01T00:00:00Z",
               holdout=True, reason="final test of ema-crossover v1")
```

Research code must always go through `load_bars`. `BarStore.read_unguarded` exists only for the data pipeline itself.

### Testing a strategy on the reserve

When a strategy is finished, test it on the reserve once, from a logged walk-forward run:

```bash
python -m backtester.reserve <run id>              # shows the plan; touches nothing
python -m backtester.reserve <run id> --confirm    # runs the test
python -m backtester.reserve --list                # every reserve test so far
```

The test repeats the run's procedure one last time: Optuna re-tunes on the training window just before the cutoff (same length, gap, trials and costs as the folds), and the winner trades every reserve bar, untouched, against buy-and-hold and random entries. It's logged to MLflow (experiment `reserve`) with its returns and trades, so the dashboard shows it without loading the reserve again.

Each strategy gets one test per instrument and timeframe. A second test of the same combination is refused unless `--again "reason"` says why; it is numbered, and the dashboard flags that only the first was a clean result.

## Run a backtest

Backtest an EMA crossover against buy-and-hold on stored data (up to the reserve cutoff):

```bash
python -m backtester.run EURUSD 4h --fast 12 --slow 26
python -m backtester.run EURUSD 1d --fast 20 --slow 50 --bias-corrected --long-only --trades 10
```

Costs: the spread comes from the data (half the bid/ask spread at each fill). Slippage defaults to 0.2 bp per unit traded; commission and overnight financing default to zero and are set with `--commission-bps`, `--swap-long` and `--swap-short` (annual rates).

Timing: a position decided at a bar's close is filled at the next bar's open, so a strategy never trades on a price it couldn't have seen.

In code:

```python
from backtester.data import load_bars
from backtester.engine import Market, run_backtest, trade_log
from backtester.metrics import summary
from backtester.strategies import EMACrossover

market = Market.from_bars(load_bars("EURUSD", "4h"))
strategy = EMACrossover(12, 26, bias_corrected=True)
result = run_backtest(market, strategy.positions(market))
print(summary(result))
print(trade_log(result))
```

Strategies are PyTorch modules. `strategy.positions(market, soft=True)` gives smooth positions, so a loss such as `-backtester.metrics.differentiable.sharpe(result.net, result.periods_per_year)` can be back-propagated to the EMA parameters. That's the basis for the gradient optimiser in milestone 5.

## Walk-forward validation

Tune a strategy with Optuna and judge it out of sample:

```bash
python -m backtester.validate EURUSD 4h
python -m backtester.validate EURUSD 1h --train-years 3 --validate-years 0.5 --trials 200 --long-only
python -m backtester.validate EURUSD 1d --strategy donchian_breakout
python -m backtester.validate EURUSD 4h --space slow_max=400 --space bias_corrected=true
```

| `--strategy` | Rule | Searched |
|---|---|---|
| `ema_crossover` (default) | long when the fast EMA is above the slow one, short when below | slow period, fast/slow ratio |
| `macd` | long when the MACD line is above its signal line, short when below | slow period, fast/slow ratio, signal period |
| `rsi_reversion` | long when RSI < 50 − band, short when RSI > 50 + band, out when RSI is back at 50 | RSI period, band |
| `bollinger_reversion` | long below the lower Bollinger band, short above the upper, out at the middle | window, width (standard deviations) |
| `donchian_breakout` | long on a close above the previous N-bar high, short below the N-bar low; out on the opposite M-bar channel (M ≤ N) | entry channel N, exit ratio M/N |
| `kangaroo_tail` | Naked Forex: one long-tailed candle at a zone; entry through its high (low), stop beyond the tail's tip | zone settings, `size_mult` |
| `big_shadow` | Naked Forex: a candle that engulfs the previous one, the largest of the last `room` bars, closing near its extreme, at a zone | zone settings, `room` |
| `wammie_moolah` | Naked Forex: double bottom (top) at a zone, the second touch holding above (below) the first | zone settings, `gap_min` |
| `last_kiss` | Naked Forex: a close beyond a zone, then a return to it that closes back in the breakout direction | zone settings, `kiss_bars` |
| `big_belt` | Naked Forex: a gap candle that opens at its extreme and runs at least `size_mult` ATR, at a zone | zone settings, `size_mult` |
| `trendy_kangaroo` | Naked Forex: a kangaroo tail in the direction of the trend, anywhere (zones only set the target) | zone settings, `trend_period` |

`--space key=value` changes a search setting, such as a range (`slow_max=400`, `window_min=5`) or a flag (`bias_corrected=true`); an unknown key lists the valid ones. `--long-only` works for every strategy.

For each fold, Optuna tunes the strategy's parameters on the training window (maximising Sharpe after costs; trials with fewer than `--min-trades` trades are discarded). The winning parameters are then run, untouched, on the next window and compared with:

- **buy-and-hold** over the same window
- **random entries** with the same number of trades and the same holding periods (`--random-runs`, default 100). "Beats random" is the share of those runs the strategy out-performed.

Defaults: 4 years of training, 1 year of validation, rolling forward a year at a time (`--anchored` grows the training window instead), and a gap between them of the longest lookback searched (e.g. `slow_max` bars). Indicators warm up on the bars before each window, so every window is traded from its first bar. The validation windows tile the out-of-sample period, so the final table stitches them into one out-of-sample record of the whole tune-then-trade process.

### Gradient search

`--method gradient` tunes `ema_crossover` and `macd` with PyTorch instead of Optuna, over the same search space:

```bash
python -m backtester.validate EURUSD 4h --strategy macd --method gradient
python -m backtester.validate EURUSD 1h --method gradient --restarts 20 --steps 100 --lr 0.05
```

Every backtest step is differentiable: the indicators in their smoothing factors, the engine in the positions, and costs through turnover |pₜ − pₜ₋₁|. From `--restarts` random starting points (default 10), Adam takes `--steps` steps (default 60) maximising the Sharpe ratio of soft positions, tanh of the signal, after costs. Each parameter is mapped into its search range by a sigmoid, so the search never leaves the space Optuna searches. Soft positions only approximate the hard ones that are traded, so each restart's end point is scored with hard positions, as an Optuna trial is, and the best wins. Each restart counts as one trial for the deflated Sharpe.

The rule strategies (RSI, Bollinger, Donchian) have no useful gradient, since their positions are latched states and whole-bar windows, so they're Optuna only. The Compare page has a Method column and filter.

### Naked Forex patterns

Six price-action patterns from *Naked Forex* (Nekritin and Peters), judged like every other strategy: out of sample, against buy-and-hold and random entries, deflated for the trials run. The aim is a verdict ("these patterns beat luck on these pairs" or "they don't"), not a trading tool. The book's patterns only count at support/resistance zones, which its authors draw by eye; here a rule finds them, and it is tuned on each training window like any other parameter.

```bash
python -m backtester.validate EURUSD 4h --strategy kangaroo_tail
python -m backtester.validate EURUSD 1h --strategy trendy_kangaroo --space trend=htf_ema
python -m backtester.validate EURUSD 4h --strategy big_shadow --space use_density=false
```

**Zones.** A swing high (low) is a bar whose high (low) beats the `swing` bars either side; it is known only `swing` bars later, so nothing looks ahead. Swing points within the last `zone_days` days (converted to bars: 1 for 1d, 6 for 4h, 24 for 1h) are merged when closer than `tol` ATR; a cluster of at least `touches` points is a zone, its band `tol` ATR wide around the mean price. A pattern is "at a zone" when its extreme is inside a band (support below the pattern candle's close for a long, resistance above it for a short). All distances are in ATR multiples (Wilder, period 14), never pips, so USDJPY and EURUSD behave alike.

**Confidence.** A zone must also have been lingered at: a Gaussian density of closes (width `bandwidth` ATR) at the zone's level, scaled to 0-1 against the busiest price in the window, must reach `confidence`. It filters trades; it doesn't size them (every trade is size 1). `--space use_density=false` switches it off.

**Orders and exits.** A setup places a stop order at the pattern candle's high (low for a short), live for the next bar only (`entry_bars=1`). The stop sits `buffer` (0.1) ATR beyond the candle's low (high), or beyond the zone's far edge for Last Kiss. The target is the nearest zone at least `min_rr` (1) times the stop distance away, or `target_r` (2) times the stop distance if there is none. A trade that has neither exited after `max_hold` (20) bars exits at the next open, unless that open gaps through the stop or target. One position at a time. Entry, stop and target are execution prices, while bars are mid prices, so each level triggers on the side that trades it: a long's entry when the ask (mid plus half the spread at the bar's open) reaches it, its stop and target when the bid does (mirrored for shorts), and gaps are judged on the bid/ask open. Fills are conservative: a gap through the stop fills at the open (a loss over 1R), a target fills at its price and never better, and a bar containing both stop and target is a stop. Costs are charged on every fill as for the other strategies; the half spread is charged once, so a trade nets the level-to-level return less slippage and commission. Each of these is a field of the search space, so `--space target_r=3` changes it.

| Pattern | Pattern settings |
|---|---|
| Kangaroo Tail | range at least `size_mult` (1-3) ATR, body in the top (bottom) third, tip beyond the last `room` (default 7) bars |
| Big Shadow | engulfs the previous candle, largest of the last `room` (5-30) bars, closes in the top (bottom) quarter |
| Wammie / Moolah | two touches of one zone at least `gap_min` (3-30) bars apart |
| Last Kiss | return to the zone within `kiss_bars` (2-20) bars of the breakout |
| Big Belt | opens at least 0.05 ATR beyond the previous close and within a tenth of its range of its extreme, range at least `size_mult` (1-3) ATR |
| Trendy Kangaroo | `size_mult` fixed at 1.5, `trend_period` tuned, in bars of the trend's own timeframe (20-200 for `ema` and `zlema`, 10-50 higher-timeframe bars for `htf_ema`; the gap between training and validation adds one `trend_period`); `--space trend=` chooses the trend measure, one logged run each: `ema` (default), `zlema` (zero-lag EMA, turns sooner) or `htf_ema` (the next timeframe up, completed bars only, buckets on the 17:00 New York session as for resampling) |

Each pattern's tuned dimensions are the zone settings (`tol`, `zone_days`, `swing`, `touches`, `bandwidth`, `confidence`) and its own. Patterns are rare, so these strategies default to `--min-trades 5`, and daily runs to `--validate-years 2` (4h and 1h keep 1). Both can be overridden. They are Optuna only; there is no gradient version.

**Controls.** `--space use_density=false` drops the confidence filter. `--space use_zones=false` drops the zone requirement for entries only (zones still set targets), for Kangaroo Tail, Big Shadow and Big Belt; Wammie/Moolah and Last Kiss are made of zones, so it is an error there. Trendy Kangaroo already trades anywhere. Run a control next to the default and compare them on the Compare page.

**Pooled verdict.** One pair's record says little about a rare pattern, so tuning stays per pair and the verdict pools them: the latest run for each pair of a strategy, timeframe and set-up (the same searched ranges and the same value of every fixed setting; the Setup column names the ones changed from their defaults), out of sample only, combined into an equal-weight portfolio (bar times aligned; a pair that didn't trade, or has no returns, contributes zero). Its Sharpe, P(Sharpe > 0), deflated Sharpe (counting every logged run), trades, mean beats-random and number of positive pairs are shown on the Pooled page and printed with:

```bash
python -m backtester.pooled                                           # every strategy and timeframe
python -m backtester.pooled --strategy kangaroo_tail --timeframe 4h   # plus each pair
```

A pattern is a **reserve candidate** if its pooled deflated Sharpe is at least 95% and it is positive on more than half the pairs run and on at least 4 of the 7 FX majors studied (pairs are shown as "x of 7"). Reserve tests still need an explicit go-ahead.

Every run is logged to MLflow under `data/mlflow/`: one run per walk-forward (set-up, out-of-sample metrics, total trial count, git commit) with a nested run per fold. Browse them with:

```bash
mlflow ui --backend-store-uri sqlite:///$PWD/data/mlflow/mlflow.db
```

### Is it luck?

Try enough parameter sets and one will look good by chance. Two numbers guard against that (Bailey & López de Prado):

- **P(Sharpe > 0)**, the probabilistic Sharpe ratio: the chance the true Sharpe is above zero, allowing for the length of the record and the skew and fat tails of its returns. Reported for every backtest.
- **Deflated Sharpe**: the chance the chosen parameters' true Sharpe beats the best the search would have found by luck alone, given how many trials it ran and how much their Sharpes varied. Reported per fold (`deflated` in the fold table), and across runs on the Compare page, because each new configuration you try is another draw at the same out-of-sample years.

Above 95% is the usual bar. Every trial is logged to MLflow as `trials.csv`.

## Dashboard

```bash
streamlit run app/main.py
```

Pick a logged walk-forward run in the sidebar. The dashboard re-runs the run's folds from their logged parameters (backtests take milliseconds), checks the result against the logged metrics, and warns if the bars or the code have changed since the run.

- **Trades:** candles with the strategy's indicators (the fast and slow EMAs; for the patterns, the nearest zone above and below and each trade's stop and target), entry/exit markers and shading while a position is open, for any fold's validation or training window. Switch the chart timeframe, or select a trade in the log to zoom to it.
- **Performance:** the out-of-sample equity curve against buy-and-hold, drawdown, and a monthly-returns heatmap.
- **Metrics:** Train, Validate and Reserve side by side (Reserve is filled once the run has been tested on it), for all folds or one, plus a per-fold table with the random-entry comparison.
- **Robustness:** train, validate and buy-and-hold Sharpe per fold; each fold's deflated Sharpe; and a parameter landscape, Sharpe over a regular grid of EMA settings on the fold's training and validation windows, with the chosen settings and Optuna's trials marked.
- **Compare:** every logged run ranked by out-of-sample Sharpe, deflated for the number of runs tried. Select a row to open that run on the other pages.
- **Pooled:** each strategy's latest run per pair combined into one equal-weight out-of-sample record: pooled Sharpe, P(Sharpe > 0), deflated Sharpe, trades, beats random, positive pairs and whether it is a reserve candidate. Select a row for the per-pair breakdown and pooled equity curve. Meant for the Naked Forex patterns.
- **Reserve report:** the run's reserve test, if it has had one: equity and drawdown on the reserve, Train / Validate / Reserve metrics, the trades, every reserve test so far and the reserve access log. It can't run a test.

Bars are loaded through `load_bars`, and reserve results are rebuilt from what the test logged, so the dashboard never loads reserve bars.
