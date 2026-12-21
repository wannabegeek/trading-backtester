import numpy as np
import torch

from backtester.engine import CostModel, Market, run_backtest
from backtester.patterns.orders import Setup, simulate


def bars(rows):
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2]


def flat(n, price=10.0):
    return [(price, price + 0.1, price - 0.1)] * n


def long_setup(bar=1, entry=11.0, stop=9.0, target=15.0):
    return Setup(bar=bar, direction=1, entry=entry, stop=stop, target=target)


def test_stop_entry_fills_at_entry_price():
    rows = flat(8)
    rows[2] = (10.0, 11.5, 9.8)
    r = simulate(*bars(rows), [long_setup()])
    t = r.trades[0]
    assert (t.entry_bar, t.entry) == (2, 11.0)
    assert r.fills.entry[2] == 11.0
    assert r.positions[1] == 1.0


def test_gap_above_entry_fills_at_open():
    rows = flat(8)
    rows[2] = (11.4, 11.6, 11.2)
    t = simulate(*bars(rows), [long_setup()]).trades[0]
    assert t.entry == 11.4


def test_order_expires_after_entry_bars():
    rows = flat(8)
    rows[3] = (10.0, 12.0, 10.0)  # reached only in bar s+2
    r = simulate(*bars(rows), [long_setup()], entry_bars=1)
    assert r.trades == []
    assert not r.positions.any()
    r2 = simulate(*bars(rows), [long_setup()], entry_bars=2)
    assert r2.trades[0].entry_bar == 3


def test_target_hit_exits_at_target():
    rows = flat(10)
    rows[2] = (10.0, 11.5, 10.0)
    rows[4] = (11.0, 15.5, 10.5)
    r = simulate(*bars(rows), [long_setup()])
    t = r.trades[0]
    assert (t.reason, t.exit, t.exit_bar) == ("target", 15.0, 4)
    assert r.fills.exit[4] == 15.0
    assert list(r.positions[:5]) == [0, 1, 1, 1, 0]


def test_stop_hit_exits_at_stop():
    rows = flat(10)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (10.5, 10.8, 8.5)
    t = simulate(*bars(rows), [long_setup()]).trades[0]
    assert (t.reason, t.exit, t.exit_bar) == ("stop", 9.0, 3)


def test_stop_wins_when_both_in_one_bar():
    rows = flat(10)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (10.5, 16.0, 8.5)
    t = simulate(*bars(rows), [long_setup()]).trades[0]
    assert t.reason == "stop"
    assert t.exit == 9.0


def test_entered_and_stopped_in_the_same_bar():
    rows = flat(8)
    rows[2] = (10.0, 11.5, 8.5)
    r = simulate(*bars(rows), [long_setup()])
    t = r.trades[0]
    assert (t.entry_bar, t.exit_bar, t.reason, t.exit) == (2, 2, "stop", 9.0)
    assert r.positions[1] == 1.0
    assert r.positions[2] == 0.0
    assert r.fills.entry[2] == 11.0
    assert r.fills.exit[2] == 9.0


def test_weekend_gap_through_stop_exits_at_open():
    rows = flat(10)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (8.0, 8.4, 7.9)
    r = simulate(*bars(rows), [long_setup()])
    t = r.trades[0]
    assert (t.reason, t.exit, t.exit_bar) == ("stop", 8.0, 3)
    assert (t.exit - t.entry) < -(t.entry - t.stop)  # worse than -1R
    assert r.positions[2] == 0.0
    assert torch.isnan(r.fills.exit[2])


def test_gap_through_target_fills_at_target_not_open():
    rows = flat(10)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (16.0, 16.5, 15.5)
    t = simulate(*bars(rows), [long_setup()]).trades[0]
    assert (t.reason, t.exit) == ("target", 15.0)


def test_time_stop_after_max_hold():
    rows = flat(12)
    rows[2] = (10.0, 11.5, 10.0)
    r = simulate(*bars(rows), [long_setup()], max_hold=3)
    t = r.trades[0]
    assert (t.reason, t.entry_bar, t.exit_bar, t.exit) == ("time", 2, 5, 10.0)
    assert list(r.positions[:6]) == [0, 1, 1, 1, 0, 0]
    assert torch.isnan(r.fills.exit).all()


def test_trade_open_at_end():
    rows = flat(6)
    rows[4] = (10.0, 11.5, 10.0)
    r = simulate(*bars(rows), [long_setup(bar=3)])
    t = r.trades[0]
    assert t.reason == "open"
    assert t.exit_bar == -1
    assert np.isnan(t.exit)


def test_setup_near_end_ignored():
    rows = flat(6)
    assert simulate(*bars(rows), [long_setup(bar=5)]).trades == []


def test_overlapping_setups_ignored():
    rows = flat(14)
    rows[2] = (10.0, 11.5, 10.0)
    rows[4] = (10.0, 15.5, 10.0)
    r = simulate(*bars(rows), [long_setup(bar=1), long_setup(bar=2), long_setup(bar=3)])
    assert len(r.trades) == 1
    assert r.trades[0].setup_bar == 1


def test_new_setup_after_exit_accepted():
    rows = flat(14)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (10.5, 15.5, 10.0)
    rows[6] = (10.0, 11.5, 10.0)
    r = simulate(*bars(rows), [long_setup(bar=1), long_setup(bar=5)])
    assert [t.entry_bar for t in r.trades] == [2, 6]


def test_invalid_setup_skipped():
    rows = flat(8)
    rows[2] = (10.0, 11.5, 9.8)
    bad = [
        Setup(1, 1, 11.0, 12.0, 15.0),
        Setup(1, 1, 11.0, 9.0, 10.5),
        Setup(1, -1, 9.0, 8.0, 7.0),
        Setup(1, 0, 11.0, 9.0, 15.0),
    ]
    assert simulate(*bars(rows), bad).trades == []


def test_short_mirrors_long():
    rows = flat(10)
    rows[2] = (10.0, 10.0, 8.5)
    rows[3] = (9.0, 9.2, 4.5)
    s = Setup(bar=1, direction=-1, entry=9.0, stop=11.0, target=5.0)
    r = simulate(*bars(rows), [s])
    t = r.trades[0]
    assert (t.entry, t.reason, t.exit) == (9.0, "target", 5.0)
    assert r.positions[1] == -1.0


def test_long_only_skips_shorts():
    rows = flat(8)
    rows[2] = (10.0, 10.0, 8.5)
    s = Setup(bar=1, direction=-1, entry=9.0, stop=11.0, target=5.0)
    assert simulate(*bars(rows), [s], long_only=True).trades == []
    assert len(simulate(*bars(rows), [s]).trades) == 1


def test_sim_result_through_engine():
    rows = flat(16)
    rows[2] = (10.0, 11.5, 10.0)
    rows[4] = (11.0, 15.5, 10.5)  # long target
    rows[7] = (10.0, 10.0, 8.5)   # short entry at 9.0
    rows[8] = (8.0, 8.2, 7.0)     # short held, target 5 not hit
    rows[9] = (7.0, 7.2, 4.0)     # short target 5.0
    o, h, lo = bars(rows)
    setups = [
        long_setup(bar=1),
        Setup(bar=6, direction=-1, entry=9.0, stop=11.0, target=5.0),
    ]
    r = simulate(o, h, lo, setups)
    assert [t.reason for t in r.trades] == ["target", "target"]
    T = len(o)
    t_ = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    m = Market("X", "1h", np.arange(T).astype("datetime64[h]").astype("datetime64[us]"),
               t_(o), t_(h), t_(lo), t_(o), torch.zeros(T, dtype=torch.float64))
    res = run_backtest(m, torch.tensor(r.positions, dtype=torch.float64),
                       CostModel(slippage_bps=0), r.fills)
    gross = res.gross.numpy()
    for t in r.trades:
        seg = gross[t.entry_bar - 1:t.exit_bar]
        got = np.prod(1 + seg) - 1
        if t.direction == 1:
            want = t.exit / t.entry - 1
        else:
            # A short compounds its (negated) per-bar legs, so the path matters.
            path = [t.entry, *o[t.entry_bar + 1:t.exit_bar + 1], t.exit]
            want = np.prod([1 - (b / a - 1) for a, b in zip(path, path[1:], strict=False)]) - 1
        assert abs(got - want) < 1e-12


def test_back_to_back_trades_have_a_flat_step_and_two_round_trips():
    from backtester.engine.trades import trade_log

    rows = flat(14)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (10.5, 15.5, 10.0)   # target, intrabar exit in bar 3
    rows[5] = (10.0, 11.5, 10.0)   # second entry in bar 5
    rows[6] = (10.5, 15.5, 10.0)   # target again
    o, h, lo = bars(rows)
    # Setup at bar 3 (the exit bar) is refused; bar 4 is the earliest allowed.
    r = simulate(o, h, lo, [long_setup(bar=1), long_setup(bar=3), long_setup(bar=4)])
    assert [t.entry_bar for t in r.trades] == [2, 5]
    assert r.positions[3] == 0.0
    T = len(o)
    t_ = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    m = Market("X", "1h", np.arange(T).astype("datetime64[h]").astype("datetime64[us]"),
               t_(o), t_(h), t_(lo), t_(o), torch.zeros(T, dtype=torch.float64))
    costs = CostModel(slippage_bps=1.0)
    res = run_backtest(m, torch.tensor(r.positions, dtype=torch.float64), costs, r.fills)
    assert res.trading_cost.sum().item() > 0
    # two round trips = four unit turnovers at 1bp each
    assert abs(res.trading_cost.sum().item() - 4e-4) < 1e-12
    assert len(trade_log(res)) == 2


# ---- time stop vs gaps (F4) ---------------------------------------------------------

def test_gap_through_target_at_the_time_stop_bar_exits_at_target():
    rows = flat(12)
    rows[2] = (10.0, 11.5, 10.0)
    rows[5] = (16.0, 16.5, 15.5)  # the time-stop bar opens beyond the target
    r = simulate(*bars(rows), [long_setup()], max_hold=3)
    t = r.trades[0]
    assert (t.reason, t.exit_bar, t.exit) == ("target", 5, 15.0)
    assert r.fills.exit[5] == 15.0


def test_gap_through_stop_at_the_time_stop_bar_is_a_stop():
    rows = flat(12)
    rows[2] = (10.0, 11.5, 10.0)
    rows[5] = (8.0, 8.4, 7.9)
    t = simulate(*bars(rows), [long_setup()], max_hold=3).trades[0]
    assert (t.reason, t.exit_bar, t.exit) == ("stop", 5, 8.0)
