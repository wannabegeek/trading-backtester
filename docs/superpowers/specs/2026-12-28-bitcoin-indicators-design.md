# Indicator strategies on bitcoin: design

Status: approved, built and run once (2026-12-28). None of the ten tries passed; results are in PLAN.md, milestone 14. The pass mark was fixed before any strategy was run.

## Intent

Find out whether any of the five indicator strategies already tested on forex does better on bitcoin than simply holding it, after costs.

**Goals:** a clear pass or fail for each, against a mark set before any result is seen.
**Non-goals:** new indicators, combinations of indicators, short selling, borrowing, hourly trading, Naked Forex patterns, live trading.
**Would make this a failure:** picking the best of ten afterwards and calling it a find, or passing something only because bitcoin went up.

## Volume at support: checked, not going ahead

Compared a 0.60% round trip with the size of ordinary hourly moves. This used no strategy and no direction.

| | Typical hourly range (ATR, 14 hours) | Round-trip cost, in ATRs |
|---|---|---|
| Bitcoin | 0.81% | 0.74 |
| Ether | 1.03% | 0.58 |
| Forex, for comparison | | about 0.1 |

On forex, the zone trades made at most about 0.10 ATR before costs, and heavy volume changed the result by at most about 0.14. Bitcoin's costs are several times larger than either. The effect would have to be far stronger than anything seen on forex, so this isn't worth building at these costs.

## Approaches

- **A. Re-tune each year on bitcoin, then check the same settings on ether (recommended).** The method used on forex, with ether as a check the tuning never saw.
- **B. Tune bitcoin and ether separately.** Ether's history leaves only three years to judge.
- **C. Fixed textbook settings, no tuning.** Fewest ways to be fooled, but a different test from the forex one.

## The test

- **Strategies:** moving average crossover, MACD, RSI reversion, Bollinger reversion, Donchian breakout. Same code and search ranges as on forex.
- **Bars:** daily and 4-hour, starting at midnight UTC. That makes ten tries.
- **Positions:** all in the coin, or cash. No shorts. Cash earns nothing.
- **Tuning:** 100 trials on four years of bitcoin, a gap of 250 bars, then one untouched year. Repeat each year.
- **Period judged:** July 2017 to June 2025, eight years, the same for all ten. Training starts in 2012.
- **Search luck:** on forex, the search's random seed alone moved results a lot. So each try runs 20 seeds, and its result is the money split evenly across all 20.
- **Trading:** decide at a bar's close, trade at the next bar's open, as on forex. If that bar had no trades, wait for one that does.
- **Too few trades:** if a search finds nothing with at least 10 trades in its four years, that seed holds cash for the year.
- **Ether:** each year's bitcoin settings, unchanged, on ether to June 2025: from July 2018 on 4-hour bars and July 2020 on daily bars. (Changed from July 2018 for both during the build, before any results: the slowest daily settings need 750 days of history, and would otherwise have sat out the 2018 to 2019 crash only because they weren't ready.)
- **Costs:** 0.30% of the amount traded, per side (assumed, as last time).

## Pass mark

Judged on daily returns after costs. A try must meet every line:

1. **Better than holding, and unlikely to be luck.** Higher Sharpe than buy and hold, with at least 99.5% confidence, from 10,000 resamples of 90-day blocks, both resampled together. That is 5% shared between eleven tries: these ten and the 200-day rule.
2. **Smaller worst fall:** no more than two thirds of holding's.
3. **Both halves:** higher Sharpe than holding in each four-year half.
4. **Costs:** still higher than holding at double costs, with the same settings.
5. **Ether:** higher Sharpe than holding ether.

A pass makes that try a reserve candidate. The reserve test still needs Tom's go-ahead. A fail ends it: no new ranges, timeframes or combinations on this data.

**Reported, but can't change a verdict:** results before costs, returns by year, trades, share of time held, the spread across the 20 seeds, and the settings chosen each year.

## What this can and can't show

- **The bar is high.** Rough estimate: line 1 needs a Sharpe about 0.6 above holding's, and only a true improvement of about 0.8 would be found reliably. The 200-day rule managed 0.05 over its period. A fail would mean "nothing big", not "nothing".
- **It stretches the last test's stopping rule.** That design said no other averages would be tried after a fail, and the crossover strategies are close relatives. Counting the 200-day rule as one of the eleven tries allows for that.
- **Not blind.** Bitcoin's booms and crashes are well known, and we have already seen the 200-day rule's yearly results.
- **Ether isn't independent.** It tends to rise and fall with bitcoin.
- **The first year's tuning is slightly uneven.** Bitcoin's data starts in 2012, so on daily bars the slowest crossover and MACD settings sit in cash for up to about a third of the first tuning window while they build up history. This affects one year of eight, for two of the ten tries. Noted by the reviewer before the run.
- **The confidence figure is slightly generous.** On made-up data with no real difference, the reviewer saw 99.5% reached 0.8% of the time instead of 0.5%. Treat a narrow pass with care.
- **Exchange risk isn't included,** such as an exchange failing or being hacked.

## Build

- Midnight-UTC daily and 4-hour bars from the existing hourly data. The forex bars end their day at 17:00 New York, so they can't be reused.
- A study that reuses the existing search, engine and Sharpe comparison, with its own tables and MLflow experiment.
- The reserve guard is unchanged: nothing on or after 1 July 2025 is loaded.

**Tests:** bars add up and never see later prices; nothing trades in an empty bar; validation years line up across all ten; ether never affects tuning; cash when a search finds nothing; each pass line shown to fail on its own; a planted effect found; random prices pass no more often than they should.

**Check on the real run:** one run only, then a separate short script recalculates the results from the chosen settings.

**Left to the builder:** table layout, MLflow field names, helper structure.
