import math

import numpy as np
import torch

from backtester.engine import CostModel, Fills, Market, run_backtest, trade_log
from backtester.optimise.evaluate import backtest_window
from backtester.reserve import frame_results, result_frame
from backtester.strategies import EMACrossover, Strategy
from tests.test_rules import random_walk

OPENS = [1.00, 1.00, 1.02, 1.03, 1.04, 1.05]


def small_market(opens=OPENS):
    o = torch.tensor(opens, dtype=torch.float64)
    ts = np.datetime64("2024-01-08T00:00", "us") + np.arange(len(o)) * np.timedelta64(1, "h")
    return Market("TEST", "1h", ts, o, o * 1.001, o * 0.999, o, torch.zeros_like(o))


def nan_fills(n):
    nan = torch.full((n,), float("nan"), dtype=torch.float64)
    return Fills(nan.clone(), nan.clone())


def pos(*p):
    return torch.tensor(p, dtype=torch.float64)


def test_no_fills_is_bit_identical():
    m = random_walk()
    p = EMACrossover(8, 30).positions(m, soft=False)
    costs = CostModel(commission_bps=0.5, swap_long_annual=0.02, swap_short_annual=0.01)
    base = run_backtest(m, p, costs)
    assert torch.equal(run_backtest(m, p, costs, fills=None).net, base.net)
    nan = run_backtest(m, p, costs, fills=nan_fills(len(m)))
    assert torch.equal(nan.net, base.net)
    assert torch.equal(nan.gross, base.gross)
    assert torch.equal(nan.entry_prices, base.entry_prices)


def test_entry_fill_inside_bar():
    f = nan_fills(6)
    f.entry[2] = 1.015
    r = run_backtest(small_market(), pos(0, 1, 1, 0, 0, 0), fills=f)
    assert r.gross[1].item() == 1 * (1.03 / 1.015 - 1)
    assert r.entry_prices[1].item() == 1.015


def test_exit_fill_inside_bar():
    f = nan_fills(6)
    f.exit[3] = 1.035
    r = run_backtest(small_market(), pos(0, 1, 1, 0, 0, 0), fills=f)
    assert r.gross[2].item() == 1.035 / 1.03 - 1
    assert trade_log(r)["exit_price"][0] == 1.035


def test_entry_and_exit_in_one_bar():
    f = nan_fills(6)
    f.entry[2], f.exit[2] = 1.021, 1.025
    r = run_backtest(small_market(), pos(0, -1, 0, 0, 0, 0), fills=f)
    assert r.gross[1].item() == -(1.025 / 1.021 - 1)


def test_trade_open_at_window_end():
    r = run_backtest(small_market(), pos(0, 0, 0, 1, 1, 1), fills=nan_fills(6))
    log = trade_log(r)
    assert len(log) == 1
    assert math.isnan(log["exit_price"][0])


def test_exit_prices_carried_and_reloaded():
    f = nan_fills(6)
    f.exit[3] = 1.035
    r = run_backtest(small_market(), pos(0, 1, 1, 0, 0, 0), fills=f)
    assert r.exit_prices is not None and r.detach().exit_prices[2].item() == 1.035
    s, bh = frame_results(result_frame(r, r), 8760.0)
    assert trade_log(s)["exit_price"][0] == 1.035
    old = result_frame(r, r).drop("exit_price", "bh_exit_price")
    s_old, _ = frame_results(old, 8760.0)
    assert s_old.exit_prices is None
    assert trade_log(s_old)["exit_price"][0] == 1.04


def test_fills_window():
    f = Fills(torch.arange(10.0), torch.arange(10.0) + 100)
    w = f.window(2, 5)
    assert w.entry.tolist() == [2.0, 3.0, 4.0] and w.exit.tolist() == [102.0, 103.0, 104.0]


class Fixed(Strategy):
    name = "fixed"

    def __init__(self, full, p, fills):
        super().__init__()
        self.full, self.p, self.fills = full, p, fills

    def execution(self, market):
        lo = int(np.searchsorted(self.full.timestamps, market.timestamps[0]))
        sl = slice(lo, lo + len(market))
        return self.p[sl], self.fills.window(sl.start, sl.stop)


def test_backtest_window_passes_fills():
    m = random_walk(60)
    p = torch.zeros(60, dtype=torch.float64)
    p[12:20], p[25:30] = 1.0, -1.0
    entry = torch.full((60,), float("nan"), dtype=torch.float64)
    exit_ = entry.clone()
    entry[13] = m.open[13] * 1.001
    exit_[20] = m.open[20] * 0.999
    fills = Fills(entry, exit_)
    got = backtest_window(Fixed(m, p, fills), m, 10, 40)
    want = run_backtest(m.window(10, 42), p[10:42], fills=fills.window(10, 42))
    assert torch.equal(got.net, want.net)
    assert torch.equal(got.exit_prices, want.exit_prices)
    assert got.entry_prices[2].item() == entry[13].item()
