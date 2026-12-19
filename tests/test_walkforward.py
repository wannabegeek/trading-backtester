import numpy as np
import pytest
import torch

from backtester.engine import CostModel, run_backtest
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.walkforward import walk_forward_folds
from backtester.strategies import BuyAndHold, EMACrossover
from tests.test_engine import make_market, trending


def daily(years: float, start="2010-01-01") -> np.ndarray:
    n = int(years * 365.25)
    return np.datetime64(start, "us") + np.arange(n) * np.timedelta64(1, "D")


DAY = np.timedelta64(1, "D")


# ---- splitter ---------------------------------------------------------------

def test_rolling_folds_shape():
    ts = daily(10)
    folds = walk_forward_folds(ts, train_years=4, validate_years=1, gap_bars=5)
    assert len(folds) == 5
    for f in folds:
        a, b = f.train
        v0, v1 = f.validate
        assert 0 <= a < b and b + 5 == v0 and v0 < v1 <= len(ts)
        # train spans ~4 years, validation ~1 year
        assert abs((ts[b - 1] - ts[a]) / DAY - 4 * 365.25) <= 2
        assert abs((ts[v1 - 1] - ts[v0]) / DAY - 365.25) <= 2
    # rolling: train start moves forward a year per fold
    starts = [f.train[0] for f in folds]
    assert all(np.diff(starts) > 300)


def test_validation_windows_tile_without_overlap():
    folds = walk_forward_folds(daily(10), train_years=3, validate_years=0.5, gap_bars=20)
    for prev, nxt in zip(folds, folds[1:], strict=False):
        assert prev.validate[1] == nxt.validate[0]


def test_anchored_train_starts_at_zero_and_grows():
    folds = walk_forward_folds(daily(10), train_years=4, validate_years=1, gap_bars=5,
                               anchored=True)
    assert all(f.train[0] == 0 for f in folds)
    lengths = [f.train[1] - f.train[0] for f in folds]
    assert lengths == sorted(lengths) and lengths[0] < lengths[-1]


def test_only_full_validation_windows():
    ts = daily(10)
    folds = walk_forward_folds(ts, train_years=4, validate_years=1, gap_bars=5)
    last = folds[-1].validate
    assert (ts[-1] - ts[last[0]]) / DAY >= 365.25 - 1


def test_not_enough_data_raises():
    with pytest.raises(ValueError, match="not enough data"):
        walk_forward_folds(daily(4.5), train_years=4, validate_years=1, gap_bars=5)


def test_negative_gap_rejected():
    with pytest.raises(ValueError):
        walk_forward_folds(daily(10), train_years=4, validate_years=1, gap_bars=-1)


# ---- market window ------------------------------------------------------------

def test_market_window():
    m = make_market([1.0, 2, 3, 4, 5, 6])
    w = m.window(2, 5)
    assert len(w) == 3 and w.open.tolist() == [3.0, 4, 5]
    assert w.timestamps[0] == m.timestamps[2]
    assert w.instrument == m.instrument


# ---- scoring a window ---------------------------------------------------------

def test_window_warms_up_on_earlier_bars():
    m = trending(3000)
    s = EMACrossover(10, 40)
    assert s.warmup() == 120
    r = backtest_window(s, m, 1000, 1500, CostModel())
    # decisions for bars 1000..1499, filled at the next open
    assert r.positions.shape == (500,)
    assert r.entry_times[0] == m.timestamps[1001]
    # live from the first bar of the window, not flat for 120 bars
    assert (r.positions[:120] != 0).all()


def test_window_on_its_own_would_waste_warmup():
    m = trending(3000)
    s = EMACrossover(10, 40)
    alone = run_backtest(m.window(1000, 1502), s.positions(m.window(1000, 1502)))
    assert (alone.positions[:120] == 0).all()


def test_window_scores_only_its_own_bars():
    m = trending(3000)
    r = backtest_window(BuyAndHold(), m, 1000, 1500, CostModel(slippage_bps=0, use_spread=False))
    expected = (m.open[1002:1502] / m.open[1001:1501] - 1)
    torch.testing.assert_close(r.net, expected)


def test_window_at_end_of_data_is_truncated():
    m = trending(1000)
    r = backtest_window(BuyAndHold(), m, 900, 1000, CostModel())
    assert r.positions.shape == (98,)  # the last two bars can't be filled and exited
