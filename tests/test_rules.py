import numpy as np
import optuna
import pytest
import torch

from backtester.engine import CostModel, Market
from backtester.optimise.runner import walk_forward
from backtester.optimise.search import (
    SPACES,
    BollingerSpace,
    DonchianSpace,
    MACDSpace,
    RSIReversionSpace,
    make_space,
    space_from_logged,
)
from backtester.strategies import (
    BollingerReversion,
    DonchianBreakout,
    EMACrossover,
    MACDCrossover,
    RSIReversion,
)
from backtester.strategies.base import hold_positions, latch, summarise
from tests.test_optimise import market_4h

optuna.logging.set_verbosity(optuna.logging.WARNING)


def ohlc_market(close, spread=0.0001, start="2024-01-08T00:00"):
    close = np.asarray(close, dtype=float)
    opens = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(opens, close) * 1.0005
    low = np.minimum(opens, close) * 0.9995
    t = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    ts = np.datetime64(start, "us") + np.arange(len(close)) * np.timedelta64(1, "h")
    return Market("TEST", "1h", ts, t(opens), t(high), t(low), t(close),
                  torch.full((len(close),), spread, dtype=torch.float64))


def random_walk(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    return ohlc_market(1.1 * np.exp(np.cumsum(rng.normal(0, 0.002, n))))


# ---- latching --------------------------------------------------------------------

def test_latch_holds_from_on_until_off():
    on = np.array([0, 1, 0, 0, 1, 0, 0, 0], bool)
    off = np.array([1, 0, 0, 1, 0, 0, 1, 1], bool)
    assert latch(on, off).astype(int).tolist() == [0, 1, 1, 0, 1, 1, 0, 0]


def test_latch_on_wins_a_tie():
    assert latch(np.array([1, 0], bool), np.array([1, 0], bool)).tolist() == [True, True]


def test_hold_positions_flips_and_never_overlaps():
    le = np.array([0, 1, 0, 0, 0, 0, 0], bool)
    lx = np.zeros(7, bool)
    se = np.array([0, 0, 0, 1, 0, 0, 0], bool)
    sx = np.array([0, 0, 0, 0, 0, 1, 0], bool)
    assert hold_positions(le, lx, se, sx).tolist() == [0, 1, 1, -1, -1, 0, 0]
    assert hold_positions(le, lx, se, sx, long_only=True).tolist() == [0, 1, 1, 0, 0, 0, 0]


def test_hold_positions_ignores_simultaneous_entries():
    both = np.array([1, 0], bool)
    none = np.zeros(2, bool)
    assert hold_positions(both, none, both, none).tolist() == [0, 0]


# ---- strategies ----------------------------------------------------------------

STRATEGIES = [
    EMACrossover(8, 30), MACDCrossover(12, 26, 9), RSIReversion(14, 20),
    BollingerReversion(20, 2.0), DonchianBreakout(40, 15),
]


@pytest.mark.parametrize("s", STRATEGIES, ids=lambda s: s.name)
def test_no_look_ahead(s):
    # Changing prices after bar k must not change any position up to bar k.
    m = random_walk()
    k = 900
    other = random_walk(seed=9)
    joined = ohlc_market(np.concatenate([m.close.numpy()[:k + 1],
                                         m.close.numpy()[k] * other.close.numpy()[k + 1:]
                                         / other.close.numpy()[k]]))
    torch.testing.assert_close(s.positions(m)[:k + 1], s.positions(joined)[:k + 1])


@pytest.mark.parametrize("s", STRATEGIES, ids=lambda s: s.name)
def test_positions_are_hard_and_flat_through_warmup(s):
    pos = s.positions(random_walk())
    assert set(pos.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert (pos[:s.warmup()] == 0).all()
    assert (pos != 0).any()


@pytest.mark.parametrize("cls", [RSIReversion, BollingerReversion, DonchianBreakout])
def test_long_only_never_goes_short(cls):
    pos = cls(long_only=True).positions(random_walk())
    assert (pos >= 0).all() and (pos > 0).any()


def test_rsi_buys_a_selloff_and_exits_at_fifty():
    close = np.concatenate([np.full(120, 1.0) + np.random.default_rng(0).normal(0, 1e-4, 120),
                            np.linspace(1.0, 0.95, 20), np.linspace(0.95, 1.0, 40)])
    m = ohlc_market(close)
    s = RSIReversion(period=10, band=20)
    pos = s.positions(m).numpy()
    r = s.indicators(m)["RSI"].values.numpy()
    first_long = int(np.argmax(pos > 0))
    assert 120 <= first_long < 140 and r[first_long] < 30
    exit_ = first_long + int(np.argmax(pos[first_long:] <= 0))
    assert r[exit_] >= 50 and (r[first_long:exit_] < 50).all()


def test_bollinger_buys_below_the_lower_band():
    m = random_walk(seed=3)
    s = BollingerReversion(20, 2.0)
    pos = s.positions(m).numpy()
    lines = s.indicators(m)
    lo, mid = lines["lower band"].values.numpy(), lines["middle"].values.numpy()
    c = m.close.numpy()
    entries = np.flatnonzero((pos > 0) & (np.concatenate([[0], pos[:-1]]) <= 0))
    assert entries.size and (c[entries] < lo[entries]).all()
    exits = np.flatnonzero((pos <= 0) & (np.concatenate([[0], pos[:-1]]) > 0))
    assert (c[exits] >= mid[exits]).all()


def test_donchian_follows_a_breakout():
    close = np.concatenate([1.0 + 0.001 * np.sin(np.arange(100)), np.linspace(1.0, 1.1, 60)])
    m = ohlc_market(close)
    pos = DonchianBreakout(50, 20).positions(m).numpy()
    assert pos[105:].min() == 1.0  # long soon after the breakout, and stays long
    assert DonchianBreakout(50, 20).describe() == {"entry": 50, "exit": 20, "long_only": False}


def test_macd_soft_positions_are_smooth_and_differentiable():
    m = random_walk()
    s = MACDCrossover(12, 26, 9)
    soft = s.positions(m, soft=True)
    assert soft.abs().max() <= 1 and ((soft > -1) & (soft < 1)).any()
    hard = s.positions(m)
    live = hard != 0
    assert (torch.sign(soft[live]) == hard[live]).float().mean() > 0.99


def test_rule_strategies_have_no_soft_positions():
    with pytest.raises(NotImplementedError):
        RSIReversion().positions(random_walk(), soft=True)


def test_summarise_parameters():
    assert summarise(EMACrossover(12, 26).describe()) == "fast 12, slow 26"
    assert summarise(DonchianBreakout(55, 20).describe()) == "entry 55, exit 20"


# ---- search spaces -------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(SPACES))
def test_every_space_builds_valid_strategies(name):
    space = make_space(name)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(40):
        trial = study.ask()
        s = space.build(trial)
        assert s.name == name
        assert s.warmup() >= 0
        study.tell(trial, 0.0)
    assert space.max_lookback() > 0
    assert len(space.dimensions()) >= 2


@pytest.mark.parametrize("name", sorted(SPACES))
def test_space_round_trips_through_logged_params(name):
    space = make_space(name, {"long_only": "true"})
    logged = {f"space_{k}": str(v) for k, v in space.describe().items()}
    assert space_from_logged(name, logged) == space


def test_make_space_overrides_and_errors():
    s = make_space("ema_crossover", {"slow_max": "400", "bias_corrected": "TRUE"})
    assert s.slow_max == 400.0 and s.bias_corrected is True
    assert make_space("bollinger_reversion", {"window_max": "150"}).window_max == 150
    with pytest.raises(ValueError, match="no setting 'slowmax'"):
        make_space("ema_crossover", {"slowmax": "1"})
    with pytest.raises(ValueError, match="unknown strategy"):
        make_space("nope")
    with pytest.raises(ValueError):
        RSIReversionSpace(band_min=10, band_max=60)


def test_donchian_space_keeps_exit_inside_entry():
    s = DonchianSpace().from_params({"entry": 10, "exit_ratio": 1.0})
    assert s.exit == s.entry == 10
    assert DonchianSpace().from_params({"entry": 10, "exit_ratio": 0.01}).exit == 2


def test_spaces_cover_integer_dimensions():
    dims = {d.name: d for d in BollingerSpace().dimensions()}
    assert dims["window"].integer and dims["window"].log
    assert [d.name for d in MACDSpace().dimensions()] == ["slow_period", "fast_ratio",
                                                          "signal_period"]


@pytest.mark.parametrize("name", ["macd", "rsi_reversion", "bollinger_reversion",
                                  "donchian_breakout"])
def test_walk_forward_runs_with_every_strategy(name):
    wf = walk_forward(market_4h(3), make_space(name), CostModel(), train_years=1,
                      validate_years=0.5, n_trials=4, seed=0, min_trades=1, random_runs=3)
    assert wf.strategy == name and wf.folds
    assert set(wf.folds[0].best_params) == {d.name for d in make_space(name).dimensions()}
