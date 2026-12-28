# Bitcoin trend rule: design

Status: approved, built and run once (2026-12-28). The rule failed; results are in PLAN.md, milestone 13. The design was fixed before any returns were calculated.

## Intent

Find out whether one slow trend rule on bitcoin does better than simply buying and holding it, after costs and allowing for risk.

**Goals:** one clear pass or fail, against a mark set before any result is seen.
**Non-goals:** tuning the average, short selling, borrowing, rerunning the FX patterns, live trading.
**Would make this a failure:** calling it a success because bitcoin went up, or changing the rule or pass mark after seeing results.

## Approaches

- **A. One fixed, slow, buy-or-cash rule, judged against holding (recommended).** One attempt, few trades, and possible without futures or CFDs.
- **B. Rerun the FX indicators and patterns on hourly bitcoin.** Many attempts on one market, so something would pass by luck, and fees weigh heavily on frequent trades.
- **C. Tune the length of the average.** Brings search luck back.

## The rule

- At 00:00 UTC each day, compare bitcoin's last price with the average of its last 200 daily closes.
- Above the average: hold bitcoin with all the capital. Otherwise: hold cash.
- Trade at 01:00 UTC, an hour after deciding. If nothing traded in that hour, use the next hour that day with a trade; if there is none, decide afresh the next midnight.
- Cash earns nothing, which slightly favours holding.

200 days is the conventional long-term average. It was picked because it is conventional, not from any test of ours.

## Data

- **Bitcoin:** Bitstamp BTC/USD, hourly, free and public, no login. 2012 warms up the average; results run from January 2013 to June 2025, 12.5 years.
- **Ether:** Bitstamp ETH/USD, from August 2017. Results start once 200 days exist, in early March 2018.
- **Empty hours:** in the samples checked, about three quarters of hours in early 2012 had no trades, and about a tenth in early 2013 and early 2015. Daily closes use the last real trade; trades never happen in an empty hour.
- **Cross-check:** daily closes are compared with Coinbase's from 2016, and large differences reported before the run.
- **Reserve:** the downloader stops at 30 June 2025, and the loader uses the same guard as our other data.

## Costs

0.30% of the amount traded, per side, for fees, spread and slippage together (assumed: this data has no bid and ask). Buying and holding pays it once.

## Pass mark

Judged on daily returns after costs. The rule must meet every line:

1. **Better than holding, and unlikely to be luck.** Its Sharpe is higher than buy and hold's, with at least 95% confidence, from 10,000 resamples of 90-day blocks. Both are resampled together.
2. **Smaller worst fall:** no more than two thirds of buy and hold's.
3. **Both halves:** higher Sharpe than holding in each half of the period.
4. **Costs:** still a higher Sharpe than holding at double the costs.
5. **Ether:** the same rule on ether has a higher Sharpe than holding ether.

A pass makes the rule a reserve candidate. The reserve test still needs Tom's go-ahead. A fail ends it: no other averages are tried.

**Reported, but can't change a verdict:** returns by year, number of trades, share of time held, total return against holding, and averages of 100, 150, 250 and 300 days, to show whether 200 is a lucky spot.

## What this can and can't show

- **Not blind.** Bitcoin's big rises and crashes are well known, and so is the idea that trend rules sidestepped some of the crashes. That makes a pass weaker evidence than in our FX tests. The reserve is the better check.
- **Only big improvements would show.** Rough estimate: line 1 needs a Sharpe about 0.3 above holding's, and only a true improvement of about 0.5 would be found reliably.
- **A lower total return can still pass,** because the test is about return for the risk taken.
- **Exchange risk isn't included,** such as an exchange failing or being hacked.

## Build

- `backtester/data/crypto.py`: download, clip at the cutoff, save and load hourly bars.
- `backtester/bitcoin_trend.py`: daily closes, the rule, returns after costs.
- `backtester/bitcoin_trend_study.py`: pass mark, tables, its own MLflow experiment.
- The hourly engine is unchanged.

**Tests:** the rule never sees later prices; the one-hour delay; empty hours; costs only when trading; a hand-worked example; nothing on or after the cutoff is saved or loaded; each pass line shown to fail on its own; a planted effect found; random prices pass no more often than they should.

**Check on the real run:** one run only, then a separate short script recalculates the rule's total return and Sharpe.

**Left to the builder:** table layout, MLflow field names, helper structure.
