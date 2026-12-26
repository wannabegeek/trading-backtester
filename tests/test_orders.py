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


# ---- levels are execution prices: triggers on bid/ask (F2) --------------------------

HS = 0.2  # half spread in the hand-built cases below


def test_long_target_touched_only_by_the_mid_high_does_not_fill():
    rows = flat(12)
    rows[2] = (10.0, 11.5, 10.0)
    rows[4] = (11.0, 15.1, 10.5)  # mid high 15.1 >= 15, but the bid high 14.9 < 15
    hs = np.full(len(rows), HS)
    t = simulate(*bars(rows), [long_setup()], half_spread=hs).trades[0]
    assert not (t.reason == "target" and t.exit_bar == 4)
    t0 = simulate(*bars(rows), [long_setup()]).trades[0]  # on mids it would have filled
    assert (t0.reason, t0.exit_bar) == ("target", 4)


def test_long_stop_reached_only_by_the_bid_low_fills():
    rows = flat(12)
    rows[2] = (10.0, 11.5, 10.0)
    rows[3] = (10.5, 10.8, 9.1)  # mid low 9.1 > 9, bid low 8.9 <= 9
    hs = np.full(len(rows), HS)
    r = simulate(*bars(rows), [long_setup()], half_spread=hs)
    t = r.trades[0]
    assert (t.reason, t.exit_bar) == ("stop", 3)
    # sold at the bid 9.0: recorded as the mid 9.2; the engine's half spread makes it 9.0
    assert r.fills.exit[3].item() == 9.0 + HS
    assert t.exit == 9.0 + HS
    t0 = simulate(*bars(rows), [long_setup()]).trades[0]
    assert t0.exit_bar != 3


def test_long_entry_triggers_on_the_ask_and_records_the_mid():
    rows = flat(8)
    rows[2] = (10.0, 10.9, 10.0)  # mid high 10.9 < 11, ask high 11.1 >= 11
    hs = np.full(len(rows), HS)
    r = simulate(*bars(rows), [long_setup()], half_spread=hs)
    assert r.trades[0].entry_bar == 2
    assert r.fills.entry[2].item() == 11.0 - HS  # bought at the ask 11.0
    assert simulate(*bars(rows), [long_setup()]).trades == []


def test_gap_fills_stay_at_the_mid_open():
    rows = flat(10)
    rows[2] = (10.9, 11.6, 10.8)  # ask open 11.1 is beyond the entry: fill at the open
    rows[3] = (8.85, 8.9, 8.5)    # bid open 8.65 below the stop: exit at the open
    hs = np.full(len(rows), HS)
    r = simulate(*bars(rows), [long_setup()], half_spread=hs)
    t = r.trades[0]
    assert (t.entry, t.reason, t.exit_bar, t.exit) == (10.9, "stop", 3, 8.85)
    assert torch.isnan(r.fills.exit[2])  # exit at bar 3's open


def test_short_triggers_mirror_long():
    rows = flat(12)
    rows[2] = (10.0, 10.0, 9.1)   # mid low 9.1 > 9, bid low 8.9 <= 9: short entry at 9.0
    rows[3] = (8.0, 8.2, 5.1)     # mid low 5.1 > 5, ask low 5.3 > 5: no target
    rows[4] = (7.0, 10.85, 6.0)   # mid high 10.85 < 11, ask high 11.05 >= 11: stop
    hs = np.full(len(rows), HS)
    s = Setup(bar=1, direction=-1, entry=9.0, stop=11.0, target=5.0)
    r = simulate(*bars(rows), [s], half_spread=hs)
    t = r.trades[0]
    assert (t.entry_bar, t.entry) == (2, 9.0 + HS)  # sold at the bid 9.0
    assert (t.reason, t.exit_bar, t.exit) == ("stop", 4, 11.0 - HS)  # bought at the ask 11


def test_target_exit_through_engine_nets_the_level_return_once():
    """Spread on: the engine's half spread per fill turns the recorded mids back into
    the levels, so a long target trade nets target/entry - 1 (no second spread)."""
    entry, stop, target, hs = 1.1000, 1.0950, 1.1100, 0.00005
    rows = [(1.0990, 1.0995, 1.0985)] * 8
    rows[2] = (1.0990, 1.1002, 1.0985)  # ask high 1.10025 >= entry
    rows[3] = (1.1050, 1.1110, 1.1040)  # bid high 1.11095 >= target
    o, h, lo = bars(rows)
    T = len(o)
    half = np.full(T, hs)
    s = Setup(bar=1, direction=1, entry=entry, stop=stop, target=target)
    t_ = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    m = Market("X", "1h", np.arange(T).astype("datetime64[h]").astype("datetime64[us]"),
               t_(o), t_(h), t_(lo), t_(o), t_(2 * half))
    costs = CostModel(slippage_bps=0.0)

    def net(sim):
        res = run_backtest(m, torch.tensor(sim.positions, dtype=torch.float64), costs,
                           sim.fills)
        return float(np.prod(1 + res.net.numpy()) - 1)

    r = simulate(o, h, lo, [s], half_spread=half)
    assert [(x.reason, x.entry_bar, x.exit_bar) for x in r.trades] == [("target", 2, 3)]
    want = target / entry - 1
    assert abs(net(r) - want) < 1e-6
    # without the conversion the spread is paid on top: about 2 * hs / entry worse
    r0 = simulate(o, h, lo, [s])
    assert net(r0) < want - 1.5 * hs / entry


# ---- break-even stop -------------------------------------------------------------

def _went_halfway_then_back(back_to=8.5):
    """Long 11 -> 15: bar 2 fills at 11, bar 3 reaches 13.5 (62% of the way), bar 5
    falls to ``back_to``."""
    rows = flat(12, 11.0)
    rows[2] = (10.9, 11.2, 10.9)
    rows[3] = (11.1, 13.5, 11.1)
    rows[4] = (13.0, 13.2, 12.0)
    rows[5] = (12.0, 12.0, back_to)
    return rows


def test_breakeven_stop_exits_at_entry_after_the_trigger():
    rows = _went_halfway_then_back()
    plain = simulate(*bars(rows), [long_setup()]).trades[0]
    assert (plain.reason, plain.exit) == ("stop", 9.0)
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.5).trades[0]
    assert (t.reason, t.exit, t.exit_bar) == ("breakeven", 11.0, 5)
    assert t.stop == 9.0  # the setup's own stop is still reported


def test_breakeven_not_triggered_below_its_level():
    rows = _went_halfway_then_back()
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.7).trades[0]  # 13.8 needed
    assert (t.reason, t.exit) == ("stop", 9.0)


def test_breakeven_moves_the_stop_only_from_the_next_bar():
    rows = flat(12, 11.0)
    rows[2] = (10.9, 11.2, 10.9)
    rows[3] = (11.1, 13.5, 10.5)  # reaches the trigger and dips under the entry in one bar
    rows[5] = (10.0, 10.0, 8.5)
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.5).trades[0]
    assert (t.reason, t.exit_bar) == ("breakeven", 4)  # bar 4 opens at 11 = the new stop


def test_breakeven_gap_through_the_moved_stop_exits_at_the_open():
    rows = _went_halfway_then_back()
    rows[4] = (10.5, 10.6, 10.4)
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.5).trades[0]
    assert (t.reason, t.exit, t.exit_bar) == ("breakeven", 10.5, 4)


def test_breakeven_uses_the_actual_fill_and_mirrors_for_shorts():
    rows = flat(12, 11.0)
    rows[2] = (11.4, 11.6, 11.2)    # gaps over the 11 entry: filled at 11.4
    rows[3] = (11.5, 13.3, 11.5)    # 13.2 = 11.4 + 0.5 * (15 - 11.4)
    rows[4] = (12.0, 12.0, 11.0)
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.5).trades[0]
    assert (t.reason, t.exit) == ("breakeven", 11.4)
    short = [(2 * 11.0 - o, 2 * 11.0 - lo, 2 * 11.0 - h) for o, h, lo in rows]
    s = Setup(bar=1, direction=-1, entry=11.0, stop=13.0, target=7.0)
    ts = simulate(*bars(short), [s], breakeven_at=0.5).trades[0]
    assert (ts.reason, ts.exit) == ("breakeven", 10.6)


def test_breakeven_with_spread_triggers_on_the_bid_and_exits_at_the_ask_fill():
    rows = _went_halfway_then_back()
    hs = np.full(len(rows), 0.05)
    t = simulate(*bars(rows), [long_setup()], breakeven_at=0.5, half_spread=hs).trades[0]
    # bought at the 11 ask; the bid reached 13.45 >= 13, then fell back to 11: sold at
    # 11 on the bid, recorded as the mid-equivalent like every fill
    assert t.reason == "breakeven" and abs(t.exit - 11.05) < 1e-12
    r = simulate(*bars(rows), [long_setup()], breakeven_at=0.5, half_spread=hs)
    assert r.fills.entry[2] == 11.0 - 0.05 and r.fills.exit[5] == 11.0 + 0.05


def test_breakeven_zero_changes_nothing():
    rows = _went_halfway_then_back()
    a = simulate(*bars(rows), [long_setup()])
    b = simulate(*bars(rows), [long_setup()], breakeven_at=0.0)
    assert a.trades == b.trades and (a.positions == b.positions).all()
