"""Tuning each year on bitcoin, joining the years, and daily returns."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
import torch

from backtester import bitcoin_indicators as bi
from backtester.engine import CostModel, Market, run_backtest
from backtester.optimise.search import make_space

EMA = {"slow_period": 20.0, "fast_ratio": 0.3}
FAST = {"slow_period": 10.0, "fast_ratio": 0.2}
DAILY_BARS = {"1d": 1, "4h": 6}


def market(timeframe="1d", start="2012-01-01", end="2025-07-01", seed=0, vol=.03):
    step = np.timedelta64(24 // DAILY_BARS[timeframe], "h")
    ts = np.arange(np.datetime64(start, "us"), np.datetime64(end, "us") + step, step)
    r = np.random.default_rng(seed).normal(.0005, vol / DAILY_BARS[timeframe] ** .5, len(ts))
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]]
    o[-1] = c[-1] = c[-2]    # the closing row
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    return Market("X", timeframe, ts, t(o), t(np.maximum(o, c) * 1.001),
                  t(np.minimum(o, c) * .999), t(c), t(np.zeros(len(ts))))


def shaken(m, i):
    """The same market with every price from bar ``i`` on replaced."""
    k = torch.ones(len(m), dtype=torch.float64)
    k[i:] = 1 + .3 * torch.sin(torch.arange(len(m) - i, dtype=torch.float64))
    return replace(m, open=m.open * k, high=m.high * k, low=m.low * k, close=m.close * k)


def at(m, day):
    return int(np.searchsorted(m.timestamps, np.datetime64(day, "us")))


def every_year(params, seeds=1):
    return {(k, y): params for k in range(seeds) for y in bi.YEARS}


@pytest.mark.parametrize("timeframe", ["1d", "4h"])
def test_training_ends_before_gap(timeframe):
    m = market(timeframe)
    first = at(m, "2017-07-01") - 1     # the year's first decision
    args = dict(years=(2017,), seeds=3, trials=12, workers=1)
    base = bi.tune(m, "ema_crossover", **args)
    # training decisions stop at first - 250; the last is filled and closed 2 bars on
    assert bi.tune(shaken(m, first - 250 + 2), "ema_crossover", **args) == base
    assert bi.tune(shaken(m, first - 700), "ema_crossover", **args) != base


def test_training_is_four_years():
    for timeframe in bi.TIMEFRAMES:
        m = market(timeframe)
        for year in bi.YEARS:
            start, end = bi.training_window(m, year)
            first = at(m, f"{year}-07-01") - 1
            assert end == first - 250
            years = (m.timestamps[end] - m.timestamps[start]) / np.timedelta64(24, "h") / 365.25
            assert years == pytest.approx(4, abs=.003)
    with pytest.raises(ValueError, match="history"):
        bi.training_window(market(start="2013-06-01"), 2017)


@pytest.mark.parametrize("strategy", bi.STRATEGIES)
def test_positions_ignore_later_prices(strategy):
    m = market(end="2019-07-01")
    space = make_space(strategy, {"long_only": "true"})
    params = {d.name: (d.low * d.high) ** .5 for d in space.dimensions()}
    i = at(m, "2018-03-01")
    args = strategy, {(0, 2017): params, (0, 2018): params}, 0, (2017, 2018)
    start = at(m, "2017-07-01") - 1
    a, b = bi.joined_positions(m, *args), bi.joined_positions(shaken(m, i), *args)
    assert torch.equal(a[:i - start], b[:i - start])
    assert not torch.equal(a, b)


def test_year_boundary():
    m = market()
    chosen = every_year(EMA) | {(0, 2018): FAST}
    got = bi.joined_positions(m, "ema_crossover", chosen, 0, bi.YEARS)
    slow, fast = (bi.build("ema_crossover", p).positions(m) for p in (EMA, FAST))
    start = at(m, "2017-07-01") - 1
    june30, next30 = at(m, "2018-06-30"), at(m, "2019-06-30")
    want = slow.clone()
    want[june30:next30] = fast[june30:next30]
    assert torch.equal(got[:-2], want[start:len(m) - 2])


def test_cost_where_years_join(monkeypatch):
    m = market()
    monkeypatch.setattr(bi, "build", lambda s, p: Always())
    chosen = every_year(None) | {(0, 2017): {}}
    free = bi.replay(m, "ema_crossover", chosen, cost=0.)[0]
    paid = bi.replay(m, "ema_crossover", chosen, cost=.01)[0]
    lost = np.flatnonzero(np.abs(free.rule - paid.rule) > 1e-12)
    assert [free.dates[i] for i in lost] == [date(2017, 7, 1), date(2018, 7, 1)]
    assert (free.rule - paid.rule)[lost] == pytest.approx([.01, .01])
    assert paid.trades == 2
    assert not paid.rule[366:].any() and paid.held[:365].all() and not paid.held[365:].any()


class Always:
    def execution(self, m):
        return torch.ones(len(m), dtype=torch.float64), None


def test_matches_engine():
    m = market()
    run = bi.replay(m, "ema_crossover", every_year(EMA))[0]
    start = at(m, "2017-07-01") - 1
    pos = make_space("ema_crossover", {"long_only": "true"}).from_params(EMA).positions(m)
    r = run_backtest(m.window(start, len(m)), pos[start:], CostModel(30, 0))
    np.testing.assert_allclose(run.rule, r.net.numpy(), atol=1e-12)


def test_four_hour_returns_compound_by_day():
    m = market("4h")
    run = bi.replay(m, "ema_crossover", every_year(EMA))[0]
    start = at(m, "2017-07-01") - 1
    pos = make_space("ema_crossover", {"long_only": "true"}).from_params(EMA).positions(m)
    r = run_backtest(m.window(start, len(m)), pos[start:], CostModel(30, 0))
    want = (1 + r.net.numpy()).reshape(-1, 6).prod(1) - 1
    np.testing.assert_allclose(run.rule, want, atol=1e-12)


def test_seeds_split_money():
    m = market()
    chosen = every_year(EMA) | {(1, y): FAST for y in bi.YEARS}
    both, each = bi.replay(m, "ema_crossover", chosen)
    assert len(each) == 2 and not np.allclose(each[0].rule, each[1].rule)
    value = np.mean([np.cumprod(1 + r.rule) for r in each], 0)
    np.testing.assert_allclose(np.cumprod(1 + both.rule), value, rtol=1e-12)


def test_same_days():
    for timeframe in bi.TIMEFRAMES:
        run = bi.replay(market(timeframe), "ema_crossover", every_year(EMA))[0]
        assert (run.dates[0], run.dates[-1]) == (date(2017, 7, 1), date(2025, 6, 30))
        assert len(run.dates) == len(run.rule) == len(run.hold) == len(run.held) == 2922


def test_missing_day_returns_zero():
    m, i = market(), at(market(), "2018-02-03")
    keep = np.arange(len(m)) != i
    cut = Market("X", "1d", m.timestamps[keep], *(x[torch.tensor(keep)] for x in (
        m.open, m.high, m.low, m.close, m.spread_open)))
    run = bi.replay(cut, "ema_crossover", every_year(EMA))[0]
    assert len(run.dates) == 2922
    assert run.hold[run.dates.index(date(2018, 2, 3))] == 0


def test_hold_pays_once():
    m = market()
    run = bi.replay(m, "ema_crossover", every_year(EMA), cost=.01)[0]
    bars = (m.open[1:] / m.open[:-1] - 1).numpy()[at(m, "2017-07-01"):]
    assert run.hold[0] == pytest.approx(bars[0] - .01)
    np.testing.assert_allclose(run.hold[1:], bars[1:], atol=1e-12)


def test_later_start():
    # ether: fewer years than were tuned
    m = market(start="2017-08-17")
    run = bi.replay(m, "ema_crossover", every_year(EMA), years=range(2020, 2025))[0]
    assert (run.dates[0], run.dates[-1]) == (date(2020, 7, 1), date(2025, 6, 30))


def test_failed_search_is_cash():
    m = market(vol=1e-9)     # prices only drift up: one trade at most
    chosen = bi.tune(m, "ema_crossover", years=(2017,), seeds=1, trials=4, workers=1)
    assert chosen == {(0, 2017): None}
    run = bi.replay(m, "ema_crossover", chosen, years=(2017,))[0]
    assert not run.rule.any() and run.trades == 0 and len(run.rule) == 365


@pytest.mark.parametrize("strategy", bi.STRATEGIES)
def test_never_short(strategy):
    m = market(end="2018-07-01")
    chosen = bi.tune(m, strategy, years=(2017,), seeds=2, trials=5, workers=1)
    assert None not in chosen.values()
    for k in range(2):
        pos = bi.joined_positions(m, strategy, chosen, k, (2017,))
        assert set(pos.tolist()) <= {0., 1.}


def test_repeatable():
    m = market(end="2019-07-01")
    args = dict(years=(2017, 2018), seeds=2, trials=5)
    one = bi.tune(m, "macd", workers=1, **args)
    assert one == bi.tune(m, "macd", workers=4, **args)
    assert list(one) == [(0, 2017), (0, 2018), (1, 2017), (1, 2018)]
    assert len({str(v) for v in one.values()}) == 4     # every search has its own seed


def test_constants():
    assert (bi.SEEDS, bi.TRIALS, bi.MIN_TRADES, bi.GAP, bi.TRAIN_YEARS, bi.COST) == (
        20, 100, 10, 250, 4, .003)
    assert bi.YEARS == tuple(range(2017, 2025)) and bi.TIMEFRAMES == ("1d", "4h")
    for s in bi.STRATEGIES:
        assert make_space(s, {}).max_lookback() <= bi.GAP


def test_each_search_is_set_up_right(monkeypatch):
    seen, real = [], bi.optimise

    def spy(space, m, train, costs, **kw):
        seen.append((space.long_only, train, costs, kw))
        return real(space, m, train, costs, **kw)

    monkeypatch.setattr(bi, "optimise", spy)
    m = market(end="2019-07-01")
    bi.tune(m, "macd", years=(2017, 2018), seeds=2, trials=3, workers=1)
    costs = CostModel(commission_bps=30, slippage_bps=0)
    assert seen == [(True, bi.training_window(m, y), costs,
                     {"n_trials": 3, "seed": seed, "min_trades": 10})
                    for y, seed in ((2017, 0), (2018, 1), (2017, 1000), (2018, 1001))]
