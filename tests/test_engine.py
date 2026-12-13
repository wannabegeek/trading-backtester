from datetime import date

import numpy as np
import pytest
import torch

from backtester.data.dukascopy import DukascopyClient
from backtester.data.fetch import fetch
from backtester.data.store import BarStore
from backtester.engine import CostModel, Market, run_backtest, trade_log
from backtester.metrics import summary
from backtester.metrics.differentiable import sharpe
from backtester.metrics.report import max_drawdown
from backtester.strategies import BuyAndHold, EMACrossover
from tests.conftest import FakeDownloader

NO_COSTS = CostModel(slippage_bps=0.0, use_spread=False)


def make_market(opens, spread=0.0, start="2024-01-08T00:00", step_hours=1,
                closes=None) -> Market:
    opens = torch.tensor(opens, dtype=torch.float64)
    closes = opens if closes is None else torch.tensor(closes, dtype=torch.float64)
    ts = np.datetime64(start, "us") + np.arange(len(opens)) * np.timedelta64(step_hours, "h")
    return Market("TEST", "1h", ts, opens, opens.clone(), opens.clone(), closes,
                  torch.full_like(opens, spread))


def trending(n=3000, drift=0.0002, noise=0.0005, seed=1) -> Market:
    rng = np.random.default_rng(seed)
    path = 1.1 * np.exp(np.cumsum(drift + rng.normal(0, noise, n)))
    return make_market(path.tolist())


# ---- engine -----------------------------------------------------------------

def test_fill_at_next_open():
    m = make_market([100, 101, 102, 103, 104])
    r = run_backtest(m, torch.ones(5, dtype=torch.float64), NO_COSTS)
    # p_0 filled at open_1 (101), held to open_2 (102).
    expected = [102 / 101 - 1, 103 / 102 - 1, 104 / 103 - 1]
    np.testing.assert_allclose(r.net.numpy(), expected)
    assert r.positions.shape == (3,)


def test_spread_and_slippage_charged_on_turnover_only():
    m = make_market([100.0] * 6, spread=0.02)
    costs = CostModel(slippage_bps=1.0)
    r = run_backtest(m, torch.ones(6, dtype=torch.float64), costs)
    per_unit = 0.01 / 100 + 1e-4
    np.testing.assert_allclose(r.trading_cost.numpy(), [per_unit, 0, 0, 0])
    # Flip from long to short costs two units of turnover.
    r2 = run_backtest(m, torch.tensor([1, 1, -1, -1, -1, -1], dtype=torch.float64), costs)
    np.testing.assert_allclose(r2.trading_cost.numpy(), [per_unit, 0, 2 * per_unit, 0])


def test_financing_uses_calendar_time():
    m = make_market([100.0] * 4, step_hours=24)
    costs = CostModel(slippage_bps=0, use_spread=False, swap_long_annual=0.0365,
                      swap_short_annual=0.073)
    r = run_backtest(m, torch.tensor([1, -1, 0, 0], dtype=torch.float64), costs)
    np.testing.assert_allclose(r.financing.numpy(), [0.0001, 0.0002])


def test_shape_checks():
    m = make_market([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        run_backtest(m, torch.ones(2, dtype=torch.float64))


# ---- strategy ---------------------------------------------------------------

@pytest.mark.parametrize("bias_corrected", [False, True])
def test_strategy_has_no_look_ahead(bias_corrected):
    m = trending()
    s = EMACrossover(10, 40, bias_corrected=bias_corrected)
    base = s.positions(m)
    closes = m.close.clone()
    closes[2000:] *= 1.5
    m2 = Market(m.instrument, m.timeframe, m.timestamps, m.open, m.high, m.low, closes,
                m.spread_open)
    after = s.positions(m2)
    torch.testing.assert_close(base[:2000], after[:2000])


def test_hard_positions_and_warmup():
    m = trending()
    s = EMACrossover(10, 40)
    p = s.positions(m)
    assert set(p.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert s.warmup() == 120
    assert (p[:120] == 0).all() and (p[120:] != 0).all()
    lo = EMACrossover(10, 40, long_only=True).positions(m)
    assert set(lo.unique().tolist()) <= {0.0, 1.0}


def test_uptrend_long_only_makes_money():
    m = trending(drift=0.0005, noise=0.0003)
    r = run_backtest(m, EMACrossover(10, 40, long_only=True).positions(m), NO_COSTS)
    assert summary(r)["total_return"] > 0


def test_soft_positions_give_gradients():
    m = trending()
    s = EMACrossover(10, 40, bias_corrected=True)
    r = run_backtest(m, s.positions(m, soft=True))
    loss = -sharpe(r.net, r.periods_per_year)
    loss.backward()
    for prm in (s.fast_logit, s.slow_logit):
        assert prm.grad is not None and torch.isfinite(prm.grad) and prm.grad.abs() > 0


def test_soft_approaches_hard_as_sharpness_grows():
    m = trending()
    hard = EMACrossover(10, 40).positions(m)
    soft = EMACrossover(10, 40, sharpness=1e7).positions(m, soft=True).detach()
    assert (soft.sign() == hard.sign()).float().mean() > 0.99


def test_fast_must_be_shorter():
    with pytest.raises(ValueError):
        EMACrossover(30, 20)


# ---- trades and metrics -----------------------------------------------------

def test_trade_log():
    m = make_market([100, 101, 102, 101, 100, 99, 100, 101, 102], spread=0.02)
    p = torch.tensor([0, 1, 1, -1, -1, 0, 1, 1, 1], dtype=torch.float64)
    r = run_backtest(m, p, CostModel(slippage_bps=0))
    t = trade_log(r)
    assert t["direction"].to_list() == ["long", "short", "long"]
    # The last two decisions are never filled (no later open), so 7 filled positions.
    assert t["bars"].to_list() == [2, 2, 1]
    # Every cost is attributed to exactly one trade.
    assert t["costs"].sum() == pytest.approx(float(r.trading_cost.sum()))
    first = t.row(0, named=True)
    assert first["entry_price"] == 102 and first["exit_price"] == 100
    assert first["gross_return"] == pytest.approx(100 / 102 - 1)
    assert np.isnan(t["exit_price"][-1])  # still open at the end


def test_max_drawdown():
    assert max_drawdown(np.array([1.0, 1.2, 0.9, 1.3, 1.17])) == pytest.approx(-0.25)
    assert max_drawdown(np.array([0.8, 1.0])) == pytest.approx(-0.2)


def test_summary_values():
    m = make_market([100, 101, 102, 103, 104], start="2024-01-01T00:00", step_hours=24 * 91)
    r = run_backtest(m, BuyAndHold().positions(m), NO_COSTS)
    s = summary(r)
    assert s["total_return"] == pytest.approx(104 / 101 - 1)
    assert s["trades"] == 1 and s["win_rate"] == 1.0
    assert s["max_drawdown"] == 0.0
    assert s["time_in_market"] == 1.0
    net = r.net.numpy()
    assert s["sharpe"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(r.periods_per_year))


# ---- end to end -------------------------------------------------------------

def test_run_cli_on_stored_data(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    cfg = tmp_path / "settings.toml"
    cfg.write_text(f'[data]\nroot = "{data}"\n[holdout]\ncutoff = "2024-03-01T00:00:00Z"\n'
                   f'access_log = "{data}/holdout_access.jsonl"\n')
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(cfg))
    client = DukascopyClient(tmp_path / "raw", FakeDownloader())
    fetch("EURUSD", date(2024, 1, 1), date(2024, 3, 15), client, BarStore(data),
          log=lambda *_: None)

    from backtester.run import main
    assert main(["EURUSD", "1h", "--fast", "8", "--slow", "30", "--trades", "3"]) == 0
    out = capsys.readouterr().out
    assert "EMA crossover" in out and "Buy and hold" in out and "Sharpe" in out
    # Default end is the reserve cutoff.
    assert "2024-03-01" not in out.split("\n")[0].split(" to ")[1]
