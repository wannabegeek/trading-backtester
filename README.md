# trading-backtester

Backtesting environment for stock and FX trading algorithms on daily, 4-hour and hourly OHLC data, with indicator parameters tuned by machine learning (PyTorch / Optuna) and a locked reserve of recent data for final out-of-sample testing.

See [PLAN.md](PLAN.md) for the full plan.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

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

- **Trades:** candles with the fast and slow EMAs, entry/exit markers and shading while a position is open, for any fold's validation or training window. Switch the chart timeframe, or select a trade in the log to zoom to it.
- **Performance:** the out-of-sample equity curve against buy-and-hold, drawdown, and a monthly-returns heatmap.
- **Metrics:** Train, Validate and Reserve side by side (Reserve is filled once the run has been tested on it), for all folds or one, plus a per-fold table with the random-entry comparison.
- **Robustness:** train, validate and buy-and-hold Sharpe per fold; each fold's deflated Sharpe; and a parameter landscape, Sharpe over a regular grid of EMA settings on the fold's training and validation windows, with the chosen settings and Optuna's trials marked.
- **Compare:** every logged run ranked by out-of-sample Sharpe, deflated for the number of runs tried. Select a row to open that run on the other pages.
- **Reserve report:** the run's reserve test, if it has had one: equity and drawdown on the reserve, Train / Validate / Reserve metrics, the trades, every reserve test so far and the reserve access log. It can't run a test.

Bars are loaded through `load_bars`, and reserve results are rebuilt from what the test logged, so the dashboard never loads reserve bars.
