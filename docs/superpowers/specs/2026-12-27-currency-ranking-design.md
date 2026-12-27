# Currency ranking (carry and momentum): design

Status: approved, built and run once (2026-12-27). All three rules failed; results are in PLAN.md, milestone 11. The design was fixed before any strategy returns were calculated.

## Intent

Find out whether two published ways of ranking currencies make money after costs on the eight major currencies. These rules trade monthly, so spreads, which sank the time-of-day rules, matter much less.

**Goals:** a clear pass or fail for each rule, against a mark set before any result is seen.
**Non-goals:** tuning the lookback or number of currencies, ranking by value, dashboard pages, live trading.
**Would make this a failure:** changing the rules, dates, costs or pass mark after seeing results.

## Approaches

- **A. Separate monthly study on free long history (chosen by Tom).** Older spreads must be assumed.
- **B. Extend the hourly engine, 2010 to 2025.** More work, less history, higher bar.
- **C. Tune the lookback and number of currencies.** Brings search luck back.

## The evidence

**Momentum:** Menkhoff, Sarno, Schmeling & Schrimpf, BIS working paper 366; data Jan 1976 to Jan 2010.

| 12-month ranking, held one month | Return a year |
|---|---|
| All 48 countries, before costs | 6.16% |
| 15 developed countries, before costs | 3.14% |
| 15 developed countries, after costs | 1.25% (t = 0.70, not distinguishable from zero) |

The authors call developed-country momentum "basically non-existent after transaction costs". Momentum and carry returns are almost uncorrelated in the paper, which is the case for combining them.

**Carry:** a search result for NBER working paper 14082 gave a Sharpe of 0.54 for 1983 to 2008. The site refuses automated reading, so the figure and how it was calculated are unchecked. No decision here depends on it.

**Expected result:** momentum probably fails. Carry and the combination could go either way, but a real edge of the published size could still miss the mark.

## The rules

Currencies: USD, EUR, GBP, JPY, CHF, AUD, NZD, CAD. At each month end, rank all eight, buy the top three and sell the bottom three.

1. **Carry:** rank by central bank policy rate.
2. **Momentum:** rank by return against USD over the past 12 months, including interest (as in the paper). USD scores zero.
3. **Both:** half of each rule's positions, added together, so opposite positions cancel before costs.

- **Size:** each side totals 100% of capital, a third per currency, reset monthly. Everything is traded against USD, so a USD slot needs no trade.
- **Ties:** tied currencies share the tied places equally.
- **Timing:** rank on the last business day's data, trade at the next business day's price.
- **Period:** first ranking at the end of January 2000, because momentum needs 12 months of euro prices. Results run from February 2000 to June 2025, about 25.4 years, for all three rules.

## Data

| | Source | Notes |
|---|---|---|
| Exchange rates | Federal Reserve daily rates, via FRED | Mid prices, no spread. Holidays blank, never more than 2 weekdays running since 1999 |
| Interest rates | BIS central bank policy rates, daily | Blanks take the last published rate |

- **Japan:** the BIS series is blank for three long stretches (Feb 1999 to Aug 2000, Mar 2001 to Mar 2006, Apr 2013 to Sep 2016). Carrying forward gives 0.25%, 0.15% and 0.05%, slightly high for the first two.
- **Reserve:** both loaders go through the holdout guard, and data from 1 July 2025 is dropped before anything is saved. Late-2026 EURUSD and USDJPY quotes, and recent interest rates, were seen while checking coverage. Nothing here was chosen from them.

## Costs

- **Spread:** each pair's median spread at 11:00 to 12:00 New York in our own bars, by year from 2010. Before 2010, twice the 2010 figure (assumed): from 1.0 bps for EURUSD to 6.2 bps for NZDUSD.
- **Slippage:** 0.2 bps per side, as in earlier studies.
- **Interest:** each position earns or pays the daily difference in policy rates, less a broker's cut of 0.5% a year of its size (assumed). With 200% total positions, the cut costs up to 1% of capital a year.

## Pass mark

Judged on monthly returns after all costs. A rule must meet every line:

1. Sharpe of at least 0.5.
2. Deflated score of at least 0.95, counting three rules, with the spread of luck taken as 1 / years. This also needs a Sharpe of about 0.50.
3. Profit in both halves of the period.
4. Profit from 2011 onwards, after both papers' data ends.
5. Still profitable with any one of the eight currencies removed, so no single currency makes the result.

A pass makes a rule a reserve candidate. The reserve test still needs Tom's go-ahead.

**Reported, but can't change a verdict:** returns before costs, spot and interest shown separately, largest fall from a peak (month-end values), return from August 2008 to January 2009, and the broker's cut at which profit reaches zero.

## Additions since the version agreed in conversation

- The dollar can be ranked and held like any other currency.
- Results start in February 2000, not 1999.
- Line 5, the tie rule and the one-day trading delay are new.

## Build

- `backtester/data/macro.py`: download, clip, save and load the two sources.
- `backtester/ranking.py`: rankings, positions and monthly portfolio returns.
- `backtester/ranking_study.py`: runs the rules, prints the verdict table and logs to its own MLflow experiment.
- The hourly engine is unchanged.

**Tests:** quote direction for USD-first and USD-second pairs; ranking never sees later data; ties; the one-day delay; blanks and Japan's gaps; interest sign and broker's cut on long and short; costs only on what changes; a hand-worked month; nothing on or after the cutoff is saved or loaded; each pass line shown to fail on its own; a planted effect found and a no-effect series failed.

**Check on the real run:** a separate short script recalculates one rule's total return.

**Left to the builder:** table layout, MLflow field names, helper structure.
