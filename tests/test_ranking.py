"""Rankings, positions and monthly returns for the currency ranking study."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backtester import ranking
from backtester.data.macro import CURRENCIES

IX = {c: i for i, c in enumerate(CURRENCIES)}
FREE = {c: dict.fromkeys(range(1999, 2027), 0.0) for c in CURRENCIES[1:]}
RATES = dict(zip(CURRENCIES, (5.0, 8.0, 7.0, 0.0, 1.0, 6.0, 4.0, 3.0), strict=True))
# carry with RATES buys EUR, GBP, AUD; is flat in USD, NZD; sells CAD, CHF, JPY


def calendar(first=date(1999, 1, 4), last=date(2000, 4, 28), skip=()):
    n = (last - first).days + 1
    days = [first + timedelta(i) for i in range(n)]
    return days, [d for d in days if d.weekday() < 5 and d not in skip]


def frames(first=date(1999, 1, 4), last=date(2000, 4, 28), skip=(), rates=RATES, price=None):
    """Flat prices of 1 and constant rates, unless ``price(currency, day)`` says otherwise."""
    days, weekdays = calendar(first, last, skip)
    price = price or (lambda c, d: 1.0)
    values = pl.DataFrame({"date": weekdays, **{
        c: [1.0 if c == "USD" else price(c, d) for d in weekdays] for c in CURRENCIES}})
    return values, pl.DataFrame({"date": days, **{c: [rates[c]] * len(days) for c in CURRENCIES}})


def wander(seed=0):
    """Smooth, different price paths, so momentum has something to rank."""
    rng = np.random.default_rng(seed)
    slope = dict(zip(CURRENCIES, rng.normal(0, 3e-4, 8), strict=True))
    wave = dict(zip(CURRENCIES, rng.uniform(20, 90, 8), strict=True))
    return lambda c, d: float(np.exp(slope[c] * (d - date(1999, 1, 4)).days
                                     + 0.03 * np.sin(d.toordinal() / wave[c])))


# ---- slots ------------------------------------------------------------------

def test_slots():
    w = ranking.slot_weights(np.array([8.0, 7, 6, 5, 4, 3, 2, 1]))
    assert w == pytest.approx([1 / 3] * 3 + [0, 0] + [-1 / 3] * 3)
    shuffled = ranking.slot_weights(np.array([1.0, 8, 4, 7, 3, 6, 5, 2]))
    assert shuffled == pytest.approx(np.array([-1, 1, 0, 1, -1, 1, 0, -1]) / 3)


def test_ties_share():
    w = ranking.slot_weights(np.array([5.0, 4, 3, 3, 2, 1, 0, -1]))
    assert w == pytest.approx([1 / 3, 1 / 3, 1 / 6, 1 / 6, 0, -1 / 3, -1 / 3, -1 / 3])
    assert ranking.slot_weights(np.full(8, 2.0)) == pytest.approx(np.zeros(8))


def test_seven_currencies():
    r = ranking.run_rule("carry", *frames(), FREE, exclude="EUR")
    want = {"EUR": 0, "GBP": 1, "AUD": 1, "USD": 1, "NZD": 0, "CAD": -1, "CHF": -1, "JPY": -1}
    assert r.weights[0] == pytest.approx([want[c] / 3 for c in CURRENCIES])
    assert ranking.run_rule("carry", *frames(), FREE, exclude="USD").weights[0, IX["USD"]] == 0


# ---- returns and costs ------------------------------------------------------

def test_hand_worked_month():
    # Ranked Mon 31 Jan 2000, traded Tue 1 Feb, held to the last price on Tue 29 Feb: 28 days.
    # Buy EUR, GBP, AUD; sell CHF, JPY, CAD; a third each. Only EUR (+3%) and JPY (+6%) move.
    #   spot      (3% - 6%) / 3                                       = -0.01
    #   interest  ((8+7+6) - (1+0+3) - 0 x USD) / 3 = 17/3 % a year,   x 28/365
    #   cut       2 x 0.5% x 28/365
    #   trading   0.2 bps + half spread per side. EUR 1.0 bps spread -> 0.7, the rest free -> 0.2.
    #             open 1/3 x (0.7 + 5 x 0.2) bps; close 1/3 x (1.03 x 0.7 + 1.06 x 0.2 + 4 x 0.2)
    moved = {"EUR": 1.03, "JPY": 1.06}
    values, rates = frames(last=date(2000, 2, 29), price=lambda c, d: (
        moved.get(c, 1.0) if d >= date(2000, 2, 15) else 1.0))
    spreads = {**FREE, "EUR": dict.fromkeys(range(1999, 2027), 1.0)}
    r = ranking.run_rule("carry", values, rates, spreads)
    assert r.months.tolist() == [date(2000, 2, 1)]
    spot, interest, cut = -0.01, 17 / 3 / 100 * 28 / 365, 0.01 * 28 / 365
    trading = (1.7 + (1.03 * 0.7 + 1.06 * 0.2 + 0.8)) / 3 * 1e-4
    assert r.spot[0] == pytest.approx(spot, abs=1e-12)
    assert r.interest[0] == pytest.approx(interest, abs=1e-12)
    assert r.cut[0] == pytest.approx(cut, abs=1e-12)
    assert r.trading[0] == pytest.approx(trading, abs=1e-12)
    assert r.net[0] == pytest.approx(spot + interest - cut - trading, abs=1e-12)


def test_interest_sign():
    values, rates = frames(price=wander())
    r = ranking.run_rule("carry", values, rates, FREE)
    assert (r.interest > 0).all() and (r.cut > 0).all()
    # Momentum that buys low-rate currencies pays the difference instead.
    lead = {"JPY": 3, "CHF": 2, "CAD": 1.5, "EUR": -3, "GBP": -2, "AUD": -1.5}
    values, rates = frames(price=lambda c, d: float(
        np.exp(lead.get(c, 0) * 1e-3 * (d - date(1999, 1, 4)).days)))
    m = ranking.run_rule("momentum", values, rates, FREE)
    assert m.weights[0, IX["JPY"]] > 0 > m.weights[0, IX["EUR"]]
    assert (m.interest < 0).all() and (m.cut > 0).all()


def test_rate_change_counts_from_its_day():
    values, rates = frames(last=date(2000, 2, 29))
    rates = rates.with_columns(EUR=pl.when(pl.col("date") >= date(2000, 2, 15))
                               .then(11.0).otherwise(pl.col("EUR")))
    extra = ranking.run_rule("carry", values, rates, FREE).interest[0]
    base = ranking.run_rule("carry", *frames(last=date(2000, 2, 29)), FREE).interest[0]
    assert extra - base == pytest.approx(3 / 3 / 100 * 14 / 365, abs=1e-12)  # 15th to 28th


def test_usd_slot_is_free():
    rates = {**RATES, "USD": 9.0}  # USD is now bought and AUD is flat
    r = ranking.run_rule("carry", *frames(last=date(2000, 2, 29), rates=rates), FREE)
    assert r.weights[0, IX["USD"]] == pytest.approx(1 / 3)
    assert r.cut[0] == pytest.approx(5 / 3 * 0.005 * 28 / 365)
    assert r.trading[0] == pytest.approx(2 * 5 / 3 * 0.2e-4)
    assert r.interest[0] == pytest.approx((-1 - 2 + 8 + 9 + 6) / 3 / 100 * 28 / 365)


def test_only_changes_cost():
    r = ranking.run_rule("carry", *frames(), FREE)
    assert r.trading == pytest.approx([2 * 0.2e-4, 0, 2 * 0.2e-4])


def test_drift_is_traded_back():
    # EUR doubles during February, so 1/3 must be sold in March to get back to 1/3.
    r = ranking.run_rule("carry", *frames(price=lambda c, d: (
        2.0 if c == "EUR" and d >= date(2000, 2, 15) else 1.0)), FREE)
    assert r.trading[1] == pytest.approx(0.2e-4 / 3)


def test_spread_follows_the_trade_year():
    spreads = {c: {**FREE[c], 2001: 10.0} for c in FREE}
    r = ranking.run_rule("carry", *frames(last=date(2001, 1, 31)), spreads)
    assert r.trading[0] == pytest.approx(2 * 0.2e-4)        # opened in 2000
    assert r.trading[-1] == pytest.approx(2 * (5 + 0.2) * 1e-4)  # closed in 2001


def test_both_nets_before_costs():
    lead = {"JPY": 3, "CHF": 2, "CAD": 1.5, "EUR": -3, "GBP": -2, "AUD": -1.5}  # reverse of carry
    values, rates = frames(price=lambda c, d: float(
        np.exp(lead.get(c, 0) * 1e-3 * (d - date(1999, 1, 4)).days)))
    r = ranking.run_rule("both", values, rates, FREE)
    assert r.weights == pytest.approx(np.zeros_like(r.weights))
    assert r.trading == pytest.approx(0) and r.cut == pytest.approx(0)


def test_both_is_half_of_each():
    args = (*frames(price=wander()), FREE)
    carry, mom, both = (ranking.run_rule(k, *args).weights for k in ranking.RULES)
    assert both == pytest.approx((carry + mom) / 2)


# ---- timing -----------------------------------------------------------------

def test_momentum_includes_interest():
    # AUD gained 1% and CAD nothing, but CAD paid 4 points more interest over the year.
    values, rates = frames(rates={**dict.fromkeys(CURRENCIES, 1.0), "CAD": 5.0},
                           price=lambda c, d: 1.01 if c == "AUD" and d.year == 2000 else 1.0)
    w = ranking.run_rule("momentum", values, rates, FREE).weights[0]
    assert w[IX["CAD"]] == pytest.approx(1 / 3) and w[IX["AUD"]] == pytest.approx(1 / 3)
    s = ranking.scores("momentum", values, rates)[0]
    assert s[IX["USD"]] == 0
    assert s[IX["AUD"]] == pytest.approx(0.01)
    # 29 Jan 1999 up to but not including 31 Jan 2000: 367 days
    assert s[IX["CAD"]] == pytest.approx(0.04 * 367 / 365)


@pytest.mark.parametrize("rule", ranking.RULES)
def test_no_later_data_used(rule):
    values, rates = frames(price=wander())
    base = ranking.run_rule(rule, values, rates, FREE)
    ranked = date(2000, 2, 29)  # decides March, the second month
    later = pl.col("date") > ranked
    noise = {c: pl.when(later).then(pl.col(c) * (1 + 0.1 * i)).otherwise(pl.col(c))
             for i, c in enumerate(CURRENCIES[1:], 1)}
    changed = ranking.run_rule(rule, values.with_columns(**noise),
                               rates.with_columns(**noise), FREE)
    assert changed.weights[:2] == pytest.approx(base.weights[:2])
    trade_day = values.with_columns(EUR=pl.when(pl.col("date") == date(2000, 3, 1))
                                    .then(pl.col("EUR") * 1.5).otherwise(pl.col("EUR")))
    moved = ranking.run_rule(rule, trade_day, rates, FREE)
    assert moved.weights == pytest.approx(base.weights)
    if base.weights[1, IX["EUR"]]:
        assert moved.spot[1] != pytest.approx(base.spot[1])


def test_holiday_month_end():
    # 31 January and 1 February 2000 are missing: rank on Fri 28 January, trade on Wed 2 February.
    values, rates = frames(skip=(date(2000, 1, 31), date(2000, 2, 1)), last=date(2000, 2, 29))
    late = rates.with_columns(JPY=pl.when(pl.col("date") >= date(2000, 1, 29))
                              .then(99.0).otherwise(pl.col("JPY")))
    r = ranking.run_rule("carry", values, late, FREE)
    assert r.weights[0, IX["JPY"]] < 0
    assert r.cut[0] == pytest.approx(0.01 * 27 / 365)
    assert r.months.tolist() == [date(2000, 2, 1)]


@pytest.mark.parametrize("rule", ranking.RULES)
def test_period(rule):
    r = ranking.run_rule(rule, *frames(last=date(2025, 6, 30), price=wander()), FREE)
    assert len(r.months) == len(r.net) == len(r.weights) == 305
    assert r.months[0] == np.datetime64("2000-02") and r.months[-1] == np.datetime64("2025-06")
    assert (np.diff(r.months) == np.timedelta64(1, "M")).all()


def test_no_empty_last_month():
    # Prices stop on a trade day, so that month was never held.
    r = ranking.run_rule("carry", *frames(last=date(2000, 3, 1)), FREE)
    assert r.months.tolist() == [date(2000, 2, 1)]


# ---- spreads and bad input --------------------------------------------------

def test_spreads():
    ts = pl.datetime_range(datetime(2010, 1, 1, tzinfo=UTC), datetime(2011, 12, 31, tzinfo=UTC),
                           "1h", eager=True, time_unit="us")
    local = ts.dt.convert_time_zone("America/New_York")
    wide = local.dt.hour() != 11
    bars = pl.DataFrame({"timestamp": ts, "close": [2.0] * len(ts)}).with_columns(
        spread=pl.when(wide).then(1.0).when(local.dt.year() == 2010).then(2e-4).otherwise(4e-4))
    s = ranking.spreads_by_year({c: bars for c in CURRENCIES[1:]})
    assert set(s) == set(CURRENCIES[1:])
    assert s["JPY"][2010] == pytest.approx(1.0) and s["JPY"][2011] == pytest.approx(2.0)
    assert s["JPY"][1999] == s["JPY"][2009] == pytest.approx(2.0)


def test_unknown_rule_or_currency():
    with pytest.raises(ValueError, match="rule"):
        ranking.run_rule("value", *frames(), FREE)
    with pytest.raises(ValueError, match="SEK"):
        ranking.run_rule("carry", *frames(), FREE, exclude="SEK")
