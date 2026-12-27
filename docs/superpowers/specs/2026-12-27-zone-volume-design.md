# Volume at support and resistance zones: design

Status: approved, built and run once (2026-12-27). All three questions failed; results are in PLAN.md, milestone 12. The design was fixed before anything after an entry bar was looked at.

## Intent

When price enters a support zone, does volume help tell real support from people getting out? If so, does price then reverse, or return to an EMA?

**Goals:** a clear yes or no to three questions, against a mark set before any result is seen.
**Non-goals:** tuning, dashboard pages, position sizing, live trading. A trading strategy is a later, separate design, and only if this passes.
**Would make this a failure:** changing definitions, cut-offs or the pass mark after seeing results.

## Approaches

- **A. Measure first, then trade (chosen by Tom).** No profit curve at first, but no search luck.
- **B. Volume filter on the Naked Forex patterns.** Those patterns already lost money, and filtering leaves fewer trades.
- **C. Build and tune a full strategy.** Brings search luck back.

## Definitions

Hourly mid prices, seven majors, 2010 to June 2025. Described for support; resistance is the mirror image.

- **Zone:** the existing zone code at its defaults (swing 3, 100 bars, tolerance 0.5 ATR, at least 2 touches), without the confidence filter. Only zones known at the previous bar's close count.
- **Entry:** the previous bar closed above the zone and this bar's low reaches it. If several zones qualify, use the first one reached. Skip a bar that enters both support and resistance.
- **One at a time:** after an entry, ignore that pair for 24 bars, so results don't overlap.
- **Heavy volume:** at least 1.5 times the average for the same New York hour over its previous 20 bars. Everything else is "normal".
- **Rejection:** the bar closes back above the zone. **Breakdown:** it closes below the zone. Closes inside the zone are only reported.
- **ATR:** 14 bars, taken from the bar before entry. **EMA:** 50 bars, taken at the entry bar's close.

| Events, all pairs | Heavy | Normal |
|---|---|---|
| Rejection | 1,168 | 9,945 |
| ... with the EMA at least 1 ATR ahead | 331 | 2,687 |
| Breakdown | 866 | 3,600 |
| Closed inside | 702 | 6,542 |

In most rejections price is already past the EMA or close to it, so only about 28% can test a return to it.

## The three questions

Every measurement starts at the next bar's open and is in ATRs, so pairs can be combined.

1. **Reversal:** after a heavy rejection, how far does price move away from the zone in 24 bars?
2. **Return to the EMA:** after a heavy rejection with the EMA at least 1 ATR ahead, trade towards it. The target is the EMA's value at entry. The stop is 0.5 ATR beyond the zone's far edge or the bar's low, whichever is further. Exit after 24 bars if neither is reached. If one bar reaches both, count the stop.
3. **Breakdown:** after a heavy breakdown, how far does price keep moving in the breakdown direction in 24 bars?

**Fair comparison:** heavy-volume bars are bigger (median 1.4 ATR against 1.1 for rejections), and big bars may behave differently whatever the volume. So normal events are reweighted to the same mix of bar sizes: under 1, 1 to 2, 2 to 3, and over 3 ATR.

## Pass mark

Each question must meet every line:

1. The heavy group beats the reweighted normal group, with at least 98.3% confidence (95%, tightened for three questions). Confidence comes from resampling whole calendar weeks 10,000 times with a fixed seed, because the pairs move together.
2. The heavy group's average is above zero after costs: the spread at entry and exit, plus 0.2 bps slippage per side.
3. The heavy group beats the normal group on at least 5 of 7 pairs.
4. It does so in both halves of the period.

**If a question passes:** repeat it once on 2003 to 2009, which this project has never used, with the same definitions and lines 1 and 2. Tom approves that download first. Only a question that passes both earns a strategy design. The locked reserve stays untouched throughout.

**Reported, but can't change a verdict:** closes inside the zone; how often the EMA, the stop and the time limit are reached; the same candles away from any zone, to show whether the zone matters at all; results by pair and by year.

## Expected result and limits

- Zone strength and touches didn't predict results in the earlier study, so a fail is more likely than a pass.
- Only a fairly large effect can pass: very roughly a third of an ATR for each question. Smaller real effects would be missed.
- Volume is one provider's activity, not the whole market, and doesn't show who was buying or selling.
- These years were used in earlier zone studies, though never with volume. That is why the 2003 to 2009 check matters.
- **2003 to 2009 is only partly checked:** hourly volume exists for June 2006. Requests for 2003 and 2009 were refused by the provider's server, so coverage must be confirmed before relying on it.

## Build

- `backtester/zone_volume.py`: finds and labels entries and measures outcomes, using the existing zone, ATR and EMA code.
- `backtester/zone_volume_study.py`: comparison, pass mark, tables, and its own MLflow experiment. Its only option is `--no-track`.
- The engine, existing strategies and dashboard are unchanged.

**Tests:** labels never use later bars; support and resistance mirror each other; volume compared with the same hour across clock changes; the 24-bar gap; stop, target, time and both-in-one-bar exits; costs worked by hand; reweighting; each pass line failing on its own; a planted effect found, no effect failed, and an effect caused only by bar size failed.

**Check on the real run:** a separate short script recounts the events and recalculates one question's averages.

**Left to the builder:** table layout, MLflow field names, helper structure.
