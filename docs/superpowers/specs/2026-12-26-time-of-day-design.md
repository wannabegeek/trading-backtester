# Time-of-day effects: design

Status: approved, built and run once (2026-12-26). All three rules failed; results are in PLAN.md, milestone 10. The design was fixed before any returns by hour were looked at.

## Intent

Find out whether two published time-of-day effects in FX still make money after costs on our seven majors. Nothing is tuned, so the search luck that produced the false Big Shadow lead cannot arise.

**Goals:** a clear pass or fail for each rule, against a mark set before any result is seen.
**Non-goals:** finding the best hours, tuning per pair, new dashboard pages, live trading.
**Would make this a failure:** changing hours, pairs or the pass mark after seeing results.

## Approaches

- **A. Fixed published rules (chosen by Tom).** One run per pair. Misses anything the papers don't describe.
- **B. Walk-forward search for the hours.** Flexible, but brings search luck back.
- **C. Map all 24 hours first, then trade the best.** 168 chances of a fluke, and it uses up clean data.

## The evidence

| | Home hours | Fixes |
|---|---|---|
| Paper | Breedon & Ranaldo, SNB working paper 2011-4 | Krohn, Mueller & Whelan, Bank of Canada working paper 2021-48 |
| Data used | Jan 1997 to Jun 2007 | Jan 1999 to Dec 2019 |
| Overlap with ours (2010 to Jun 2025) | none | 2010 to 2019; only 2020 onwards is new |
| After full spread, in the paper | only EURUSD profitable (Sharpe 1.3 and 0.9 for its two legs) | almost all negative; EURUSD around the European fixes about zero (0.05) |

The fixes paper also finds the effect weaker in 2014 to 2019.

**Expected result:** probably a fail. In 2014 to 2019 the European fix pattern earned about 5.3% a year before costs. Two round trips a day cost about 3.4% a year on EURUSD and about 6.6% averaged over our seven pairs (median spread plus 0.2 bps slippage per side, 255 days).

## The rules

Long and short refer to the named currency against the other side of the pair. All times are local clock times, so daylight saving is handled. Positions are full size, and flat outside the windows.

**1. Home hours** (six pairs)

| Currency | Short it during | Then |
|---|---|---|
| EUR, GBP, CHF | 07:00 London to 08:00 New York | short USD, 08:00 to 16:00 New York |
| JPY | 08:00 to 15:00 Tokyo | same |
| AUD, NZD | 10:00 to 16:00 Sydney | same |

USDCAD is left out: both currencies share the same home hours. NZD isn't in the paper; it uses Sydney hours.

**2. Tokyo fix** (seven pairs): long USD from 18:00 New York to 10:00 Tokyo, then short USD to 02:00 New York.

**3. European fixes** (seven pairs): long USD from 02:00 to 08:00 New York, flat, then short USD from 16:00 London to 16:00 New York.

Differences from the papers, all because of hourly bars or known spreads:

- The Tokyo fix is at 09:55, rounded to 10:00. The ECB fix is at 08:15 New York, rounded to 08:00.
- The fix windows start at 18:00, not 17:00, and end at 16:00, not 17:00. This avoids the 17:00 rollover, where spreads are widest.

No position is meant to be held over 17:00 New York, so unmodelled overnight interest doesn't matter.

## Pass mark

Each rule is judged on the equal-weight pool of its pairs, 2010 to Jun 2025, after costs. It must meet every line:

1. Pooled Sharpe of at least 0.5.
2. Deflated score of at least 0.95, counting three rules. The spread of luck is taken as 1 / years (the sampling variance of an annualised Sharpe), because three results are too few to estimate it from. In practice this needs a Sharpe of about 0.63, so it is the stricter line.
3. Profit on at least 4 pairs.
4. Profit in both halves of the period.
5. Rules 2 and 3 only: profit from 2020 onwards, the part the paper didn't use.
6. Beats at least 18 of the 23 versions of itself shifted by 1 to 23 hours, compared before costs so that wide-spread hours don't flatter it.

In a shifted version, a window that would start during the weekend is skipped, not entered late at the Sunday open.

Line 6 is run only for a rule that passes lines 1 to 5, so a failed rule doesn't reveal returns at other hours.

A pass makes a rule a reserve candidate. The reserve test itself still needs Tom's go-ahead.

**Relative volume:** only for a rule that passes. Volume in the hour before entry, divided by the average of that same hour over the previous 20 trading days; compare results above and below 1. Information only: it can't change a verdict.

## Changes from the version agreed in conversation

- The fixes rule is split into Tokyo and Europe, as in the paper, so one can't hide the other. That makes three rules, and the deflated score counts three.
- Home hours covers six pairs, so 4 of 6 must be profitable rather than 4 of 7.
- Line 5 is new. "Most" shifted versions now means 18 of 23, before costs.

## Build

- `backtester/strategies/sessions.py`: a strategy that turns a fixed schedule (time zone, start, end, direction) into positions. It uses the existing `Strategy` interface, engine and costs unchanged. The position for an hour is decided at the close of the bar before, from the clock alone.
- `backtester/sessions_study.py`: command that runs the three rules, prints one verdict table and a per-pair table (before and after costs), and logs to its own MLflow experiment so existing pages and pooled summaries are unaffected.
- Report any position carried through missing bars or over 17:00 New York, with a count.
- Loads bars through `load_bars` without `holdout=True`, so the reserve stays locked.

**Tests:** window edges in summer and winter; the weeks when London and New York clocks differ by 4 hours; Sydney and Tokyo windows that cross a date line; Friday close and Sunday open; direction for USD-first and USD-second pairs; fills at the intended hour; a synthetic series with a planted effect that the study must find, and one without that it must fail.

**Left to the builder:** table layout, MLflow field names, helper structure.
