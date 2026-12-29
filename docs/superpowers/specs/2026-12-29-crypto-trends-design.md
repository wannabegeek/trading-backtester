# Following trends across many coins: design

Status: approved, built and run once (2026-12-29). It failed, meeting three of the six lines; results are in PLAN.md, milestone 15. The pass mark was fixed before any result was seen.

## Intent

Find out whether a published rule, which follows trends across about 20 cryptocurrencies, does better than simply holding the same coins, after realistic costs.

**Source:** Zarattini, Pagani and Barbon, "Catching Crypto Trends" (2025). It reports a Sharpe of 1.57 and a worst fall of 11%, January 2015 to March 2025, at 0.10% costs.
**Goals:** one clear pass or fail.
**Non-goals:** tuning, other indicators, short selling, borrowing, live trading.
**Would make this a failure:** passing only because collapsed coins are missing, because two coins shared a name, or because the rule holds less than what it is compared with.

## Approaches

- **A. The paper's rule as published, on Binance's free archive (recommended).** One try, nothing chosen by us. The archive includes removed coins.
- **B. Tune the lengths and number of coins ourselves.** More ways to be fooled, and only about five years to judge on.
- **C. Pay for the paper's kind of data, back to 2015.** Longer history, but costs money and needs an account.

## The rule

For each coin, at each daily close (midnight UTC):

- **Buy** when the close is the highest of the last *n* days.
- **Sell** when the close is at or below a stop. The stop starts at the midpoint of the highest and lowest closes of the last *n* days, and only ever moves up.
- **Nine lengths, averaged equally:** 5, 10, 20, 30, 60, 90, 150, 250 and 360 days.
- **Size:** 25% divided by the coin's yearly volatility over the last 90 days, so jumpier coins get less.

Across coins:

- **Each month end, pick the 20 most traded coins,** by median daily volume over the last 30 days. Each must have at least 365 days of history and a median of $2 million a day.
- **Each coin gets one twentieth of the money.** Anything not invested is cash and earns nothing. With fewer than 20 eligible coins, the spare shares stay in cash.
- **Drop a coin during the month** if its 30-day median volume falls below $1 million, or its median daily move falls below 0.5%.
- **Changes in size** are traded only when more than 20% away from target. Buy and sell signals are always traded.

**Where we differ from the paper:**

| | Paper | Here | Why |
|---|---|---|---|
| Costs per side | 0.10% | 0.30% | Same as our bitcoin tests |
| Most in one coin's share | 200% | 100% | No borrowing |
| Trades fill at | the same close | the next day's open | Can't trade on a price before seeing it |
| Volume | all exchanges | Binance only | That is what is free; makes the $2 million limit stricter |

## Data

- Daily prices and volume from Binance's public archive. Free, no account. About 20,500 small monthly files, up to June 2025. Nothing from the reserve is requested.
- **Left out, from a fixed list written before the run:** stablecoins, ordinary currencies, gold tokens, wrapped or staked copies of another coin, and leveraged tokens. A name pattern won't do: `JUP` and `SYRUP` end in "UP" but are ordinary coins.
- **Reused names:** a gap of three or more days without trades starts a new coin, which needs its own 365 days of history. This separates the old Luna from the new one.
- **Coins that disappear:** a holding is sold at the last traded price, with costs. This is generous if the real exit was worse.
- **Before the run:** list every day where a price changes more than threefold, and check each is real rather than a renamed or re-counted coin. No strategy results are looked at while doing this.

**Checked before the run (2026-12-29):** 518 names became 532 coins after 14 splits, August 2017 to 30 June 2025. The only missing days are 14 trading halts of three days or more, each of which starts a new coin. All 22 threefold moves happened during continuous trading, with none between one day's close and the next day's open, which is where a renamed or re-counted coin would show. Coinbase had three of the ten sampled (NU, REQ, UNFI) and agrees. On ordinary days, seven large coins differ from Coinbase by a median of 0.04% to 0.05%. No other stablecoins or copies of coins were found, and no corrections were needed.

## The test

- **Period:** 1 January 2020 to 30 June 2025, five and a half years. Before that, too few coins have a year of history: about 5 at the end of 2018 and 20 at the end of 2019, before the volume limit and exclusions.
- **Compared with holding:** the same coins each month, with the same sizing, drop rules and costs, but always held. The only difference is the trend signal.

## Pass mark

Judged on daily returns after costs. The rule must meet every line:

1. **Better than holding, and unlikely to be luck.** Higher Sharpe than holding the same coins, with at least 95% confidence, from 10,000 resamples of 90-day blocks, both resampled together.
2. **Better than bitcoin alone.** Higher Sharpe than holding bitcoin with the same sizing and costs. Bitcoin is never dropped for being quiet. Otherwise the smaller coins add nothing.
3. **Smaller worst fall:** no more than two thirds of holding's, after scaling holding to the same overall volatility. Without scaling, simply holding less would pass.
4. **Both halves:** higher Sharpe than holding the same coins in each half.
5. **Costs:** still higher than holding the same coins at 0.60% per side.
6. **Not one lucky coin:** still higher after removing the coin that made the rule the most money, from both sides.

A pass makes it a reserve candidate. The reserve test still needs Tom's go-ahead. A fail ends it: no new lengths, coin counts or dates on this data.

**Why 95% and not last time's 99.5%:** last time was ten tuned tries. This is one published rule with nothing tuned. It is still our twelfth crypto try, so 95% is the lenient choice. The stricter figure would need a gap in Sharpe of about 1.0, which five years could almost never show, even if the paper is right.

**Reported, but can't change a verdict:** results before costs and at the paper's 0.10%, returns by year, each length alone, 10 and 30 coins, share of money invested, number of coins held, and trades.

## What this can and can't show

- **Only a large improvement would be found.** Rough estimate: line 1 needs a Sharpe about 0.6 above holding's, and only a true gap of about 0.9 to 1.0 would be found reliably. A fail would mean "not proven", not "doesn't work".
- **Not independent.** The paper's authors had already seen almost all of this period, and may have picked rules that suited it.
- **The reserve is the cleaner test.** July 2025 onwards is after the paper's data ends. About 17 months exist so far, enough to expose a rule that has stopped working but not to prove one.
- **Slightly flattering:** coins Binance never listed are missing, and small coins may cost more than 0.30%.
- **Renamed coins** that got a new trading name (MATIC to POL, for example) count as one coin ending and a new one that waits a year. The same for both sides.
- **Two readings settled before the run:** a close that is both a new high and at the stop counts as a new high, as in the paper. A coin too quiet to keep can still be picked, and its share then sits in cash that month.
- **Not included:** an exchange failing, or the dollar stablecoin used for pricing (USDT) losing its value.

## Build

- A downloader and cleaner for the archive, with the reserve guard unchanged.
- The rule and the matching holding portfolio, sharing all code except the signal.
- A study command that reuses the existing Sharpe, worst fall and confidence calculations, with its own MLflow experiment.

**Tests:** signals and coin choice never use later prices; Luna splits in two; a coin that disappears loses what it should; excluded coins never appear; costs match a hand-worked example; the holding side differs only by the signal; each pass line shown to fail on its own; a planted trend found; random prices pass no more often than they should.

**Check on the real run:** one run only, then a separate short script recalculates the main results.

**Left to the builder:** file layout, table layout, MLflow field names.
