import math
import time

import numpy as np
import pytest
import torch

from backtester.engine import Market
from backtester.engine.trades import trade_log
from backtester.optimise.evaluate import backtest_window
from backtester.patterns.zones import ZoneParams
from backtester.strategies import (
    BigBelt,
    BigShadow,
    KangarooTail,
    LastKiss,
    TrendyKangaroo,
    WammieMoolah,
)

SIG = 0.002
# Injected candles in the long view, as offsets from the open in units of r:
# (open, high, low, close). Shorts mirror them.
SHAPES = {
    1: (0.0, 0.1, -0.9, 0.05),     # kangaroo tail: long lower tail, body at the top
    2: (0.0, 0.6, -0.5, 0.5),      # big shadow: engulfs the bar before, closes near its high
    3: (-0.25, 0.75, -0.27, 0.7),  # big belt: gaps down, opens at its low, runs up
}


def pattern_walk(n=3000, seed=0, scale=1.1, inject=0.06) -> Market:
    """An hourly random walk with realistic wicks and occasional injected pattern candles.

    Each bar opens at the previous close; ordinary bars get exponential wicks on both
    sides. A fraction ``inject`` of bars is replaced by a kangaroo tail, an engulfing
    (big shadow) bar or a gapping big belt, each 4-7 typical moves in size.
    """
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, SIG, n)
    up, down = rng.exponential(0.6 * SIG, n), rng.exponential(0.6 * SIG, n)
    kind = np.where(rng.random(n) < inject, rng.integers(1, 4, n), 0)
    kind[:2] = 0
    sign = rng.choice([-1, 1], n)
    size = rng.uniform(4, 7, n)
    o, h, lo, c = (np.empty(n) for _ in range(4))
    prev = scale
    for t in range(n):
        if kind[t]:
            v = prev + sign[t] * prev * SIG * size[t] * np.array(SHAPES[kind[t]])
            o[t], c[t] = v[0], v[3]
            h[t], lo[t] = v[1:3].max(), v[1:3].min()
        else:
            o[t], c[t] = prev, prev * math.exp(ret[t])
            h[t] = max(o[t], c[t]) * (1 + up[t])
            lo[t] = min(o[t], c[t]) * (1 - down[t])
        prev = c[t]
    ts = np.datetime64("2024-01-08T00:00", "us") + np.arange(n) * np.timedelta64(1, "h")
    f = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    return Market("TEST", "1h", ts, f(o), f(h), f(lo), f(c),
                  torch.full((n,), 1e-4 * scale, dtype=torch.float64))


ZONE = ZoneParams(swing=3, lookback=60)
BUILDERS = {
    "kangaroo_tail": lambda **kw: KangarooTail(ZONE, 1.5, **kw),
    "big_shadow": lambda **kw: BigShadow(ZONE, 7, **kw),
    "wammie_moolah": lambda **kw: WammieMoolah(ZONE, 5, **kw),
    "last_kiss": lambda **kw: LastKiss(ZONE, 5, **kw),
    "big_belt": lambda **kw: BigBelt(ZONE, 1.5, **kw),
    "trendy_kangaroo": lambda **kw: TrendyKangaroo(ZONE, 50, **kw),
}
NAMES = list(BUILDERS)


@pytest.fixture(scope="module")
def walk():
    return pattern_walk()


def hard(strategy, market):
    return strategy.positions(market).numpy()


@pytest.mark.parametrize("name", NAMES)
def test_name_matches(name):
    assert BUILDERS[name]().name == name


@pytest.mark.parametrize("name", NAMES)
def test_no_look_ahead(name, walk):
    other = pattern_walk(seed=7)
    k = 2000
    s = BUILDERS[name]()
    spliced = Market(
        walk.instrument, walk.timeframe, walk.timestamps,
        *(torch.cat([getattr(walk, f)[:k + 1], getattr(other, f)[k + 1:]
                     * (walk.close[k] / other.close[k])])
          for f in ("open", "high", "low", "close")),
        walk.spread_open)
    a, b = s.simulation(walk), s.simulation(spliced)
    assert np.array_equal(a.positions[:k], b.positions[:k])
    assert a.positions[:k].any()
    early = lambda sim: [(x.setup_bar, x.direction, x.stop, x.target)  # noqa: E731
                         for x in sim.trades if x.setup_bar <= k]
    assert early(a) == early(b) and early(a)
    done = lambda sim: [x for x in sim.trades if 0 <= x.exit_bar <= k]  # noqa: E731
    assert done(a) == done(b)


@pytest.mark.parametrize("name", NAMES)
def test_positions_hard_flat_through_warmup(name, walk):
    s = BUILDERS[name]()
    p = hard(s, walk)
    assert s.warmup() > 0
    assert not p[:s.warmup()].any()
    assert p.any()
    assert set(np.unique(p)) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("name", NAMES)
def test_soft_raises(name, walk):
    with pytest.raises(NotImplementedError):
        BUILDERS[name]().positions(walk, soft=True)


@pytest.mark.parametrize("name", NAMES)
def test_trades_respect_stop_and_target(name, walk):
    sim = BUILDERS[name]().simulation(walk)
    o, hs = walk.open.numpy(), walk.spread_open.numpy() / 2
    closed = [x for x in sim.trades if x.exit_bar >= 0]
    assert closed
    for x in closed:
        # levels are execution prices, recorded as mids (a sell at X is the mid X + hs)
        h = x.direction * hs[x.exit_bar]
        assert x.exit in (x.stop + h, x.target + h, o[x.exit_bar])


@pytest.mark.parametrize("name", NAMES)
def test_orders_trigger_on_bid_and_ask(name, walk):
    from backtester.patterns.orders import simulate
    s = BUILDERS[name]()
    setups, _ = s.setups(walk)
    want = simulate(walk.open.numpy(), walk.high.numpy(), walk.low.numpy(), setups,
                    max_hold=s.max_hold, entry_bars=s.entry_bars,
                    half_spread=walk.spread_open.numpy() / 2)
    got = s.simulation(walk).trades
    assert [repr(x) for x in got] == [repr(x) for x in want.trades]  # NaN-safe


@pytest.mark.parametrize("name", NAMES)
def test_targets_at_least_min_rr(name, walk):
    for min_rr in (1.0, 1.5):
        setups, _ = BUILDERS[name](min_rr=min_rr).setups(walk)
        assert setups
        for x in setups:
            assert abs(x.target - x.entry) >= min_rr * abs(x.entry - x.stop) - 1e-12


@pytest.mark.parametrize("name", ["kangaroo_tail", "big_shadow", "big_belt"])
def test_use_zones_false_trades_at_least_as_often(name, walk):
    zoned = BUILDERS[name]()
    anywhere = BUILDERS[name](use_zones=False)
    assert len(anywhere.simulation(walk).trades) >= len(zoned.simulation(walk).trades)
    assert len(anywhere.setups(walk)[0]) > len(zoned.setups(walk)[0])


@pytest.mark.parametrize("name", ["wammie_moolah", "last_kiss"])
def test_zone_defined_patterns_refuse_use_zones_false(name):
    with pytest.raises(ValueError):
        BUILDERS[name](use_zones=False)


@pytest.mark.parametrize("name", NAMES)
def test_long_only(name, walk):
    p = hard(BUILDERS[name](long_only=True), walk)
    assert p.min() >= 0 and p.max() == 1


@pytest.mark.parametrize("name", NAMES)
def test_price_scale_invariance(name, walk):
    big = Market(walk.instrument, walk.timeframe, walk.timestamps,
                 *(getattr(walk, f) * 100 for f in ("open", "high", "low", "close",
                                                     "spread_open")))
    assert np.array_equal(hard(BUILDERS[name](), walk), hard(BUILDERS[name](), big))


@pytest.mark.parametrize("name", NAMES)
def test_execution_matches_trade_list(name, walk):
    s = BUILDERS[name]()
    start, end = 1000, 2500
    lo, hi = start - s.warmup(), end + 2
    window = walk.window(lo, hi)
    sim = s.simulation(window)
    log = trade_log(backtest_window(s, walk, start, end))
    n = hi - start - 2  # decisions scored
    want_entry, want_exit = [], []
    for x in sim.trades:
        assert x.entry_bar - 1 >= start - lo
        if x.entry_bar - 1 - (start - lo) >= n:
            continue  # entered after the last scored decision
        want_entry.append(x.entry)
        intrabar = x.exit_bar >= 0 and not np.isnan(sim.fills.exit[x.exit_bar].item())
        last_held = (x.exit_bar if intrabar else x.exit_bar - 1) if x.exit_bar >= 0 else hi - lo
        # the log closes a trade only if a scored decision after it is flat
        want_exit.append(x.exit if last_held - (start - lo) < n else math.nan)
    assert len(log) == len(want_entry) > 0
    assert log["entry_price"].to_list() == want_entry
    np.testing.assert_array_equal(log["exit_price"].to_numpy(), np.array(want_exit))


@pytest.mark.parametrize("name", NAMES)
def test_indicator_lines_present(name, walk):
    s = BUILDERS[name]()
    lines = s.indicators(walk)
    assert set(lines) == {"support", "resistance", "stop", "target"}
    for line in lines.values():
        assert line.values.shape == (len(walk),) and not line.panel
    assert lines["support"].group == lines["resistance"].group == "zone"
    assert lines["stop"].dash and lines["target"].dash
    c = walk.close.numpy()
    sup, res = lines["support"].values.numpy(), lines["resistance"].values.numpy()
    assert np.isfinite(sup).any() and np.isfinite(res).any()
    assert (sup[np.isfinite(sup)] < c[np.isfinite(sup)]).all()
    assert (res[np.isfinite(res)] > c[np.isfinite(res)]).all()
    held = np.concatenate([[0.0], hard(s, walk)[:-1]]) != 0  # position held in each bar
    stop = lines["stop"].values.numpy()
    assert np.array_equal(np.isfinite(stop), held)
    assert np.array_equal(np.isfinite(lines["target"].values.numpy()), held)


def test_describe_flat_and_rounded():
    d = TrendyKangaroo(ZoneParams(swing=3, lookback=60, tol=0.12345), 50.123456,
                       trend="htf_ema", htf_bars=4).describe()
    assert d["tol"] == 0.123 and d["trend_period"] == 50.123 and d["trend"] == "htf_ema"
    assert d["swing"] == 3 and d["use_zones"] is True and d["target_r"] == 2.0
    assert all(not isinstance(v, dict) for v in d.values())


def test_trendy_kangaroo_warmup():
    z = ZoneParams(swing=3, lookback=60)
    assert TrendyKangaroo(z, 50).warmup() == 60 + 3 + 150
    assert TrendyKangaroo(z, 50.5, trend="zlema").warmup() == 60 + 3 + 152
    assert TrendyKangaroo(z, 50, trend="htf_ema", htf_bars=4).warmup() == 60 + 3 + 600
    with pytest.raises(ValueError):
        TrendyKangaroo(z, 50, trend="sma")


def test_trendy_kangaroo_trades_with_the_trend(walk):
    from backtester.patterns.trend import trend_direction
    s = TrendyKangaroo(ZONE, 50)
    trend = trend_direction(walk.timestamps, walk.close.numpy(), "1h", kind="ema", period=50)
    setups, _ = s.setups(walk)
    assert setups and all(trend[x.bar] == x.direction for x in setups)


def test_simulation_cache_checks_identity(walk):
    s = BUILDERS["kangaroo_tail"]()
    a = s.simulation(walk)
    assert s.simulation(walk) is a
    assert s.simulation(walk.window(0, len(walk))) is not a


SPEED_BUILDERS = {
    "kangaroo_tail": lambda z: KangarooTail(z, 1.5),
    "big_shadow": lambda z: BigShadow(z, 7),
    "wammie_moolah": lambda z: WammieMoolah(z, 5),
    "last_kiss": lambda z: LastKiss(z, 5),
    "big_belt": lambda z: BigBelt(z, 1.5),
    "trendy_kangaroo": lambda z: TrendyKangaroo(z, 50),
}


@pytest.mark.parametrize("lookback, confidence, limit", [(480, 0.0, 1.0), (480, 0.4, 1.5),
                                                         (2400, 0.0, 3.0), (2400, 0.4, 3.0)])
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.timing
def test_speed(name, lookback, confidence, limit):
    """One hourly training window (25k bars) per Global Constraints; zone lookbacks of 20
    and 100 days."""
    s = SPEED_BUILDERS[name](ZoneParams(swing=3, lookback=lookback, confidence=confidence))
    m = pattern_walk(25_000 + s.warmup(), seed=2)
    t0 = time.perf_counter()
    backtest_window(s, m, s.warmup(), len(m))
    assert time.perf_counter() - t0 < limit


@pytest.mark.parametrize("name", NAMES)
def test_memory_stays_small(name, walk):
    """The strategy keeps its finder alive; the finder must not hold per-bar state."""
    import tracemalloc
    z = ZoneParams(swing=3, lookback=600, confidence=0.4)
    s = SPEED_BUILDERS[name](z)
    tracemalloc.start()
    s.simulation(walk)
    s.indicators(walk)
    retained = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    setups, finder = s.setups(walk)
    assert len(finder._cache) <= len(setups)  # at(t) only for targets at setup bars
    assert retained < 5_000_000


# ---- search spaces -------------------------------------------------------------

from backtester.optimise.search import (  # noqa: E402
    SPACES,
    TrendyKangarooSpace,
    WammieMoolahSpace,
    make_space,
)

PATTERN_SPACES = ["kangaroo_tail", "big_shadow", "wammie_moolah", "last_kiss", "big_belt",
                  "trendy_kangaroo"]


def _params(space):
    return {d.name: (d.low if not d.integer else int(d.low)) for d in space.dimensions()}


@pytest.mark.parametrize("name", PATTERN_SPACES)
def test_zone_days_scale_with_timeframe(name):
    daily = make_space(name)
    hourly = make_space(name, {"bars_per_day": "24"})
    p = {d.name: d.low for d in daily.dimensions()}
    p["zone_days"] = 100.0
    assert daily.from_params(p).zone.lookback == 100
    assert hourly.from_params(p).zone.lookback == 2400
    extra = (hourly.max_lookback() - daily.max_lookback())
    assert extra >= 23 * 250


@pytest.mark.parametrize("name", PATTERN_SPACES)
def test_density_off_drops_two_dimensions(name):
    on = make_space(name)
    off = make_space(name, {"use_density": "false"})
    gone = {d.name for d in on.dimensions()} - {d.name for d in off.dimensions()}
    assert gone == {"bandwidth", "confidence"}
    z = off.from_params(_params(off)).zone
    assert z.use_density is False and z.confidence == 0.0 and z.bandwidth == ZoneParams().bandwidth


def test_trend_choice_parsed():
    assert make_space("trendy_kangaroo", {"trend": "zlema"}).trend == "zlema"
    with pytest.raises(ValueError, match="unknown trend"):
        make_space("trendy_kangaroo", {"trend": "sma"})


def test_trendy_htf_bars_follow_timeframe_and_lookback():
    s = make_space("trendy_kangaroo", {"trend": "htf_ema", "bars_per_day": "24"})
    assert s.from_params(_params(s)).htf_bars == 4
    assert make_space("trendy_kangaroo", {"bars_per_day": "6"}).from_params(
        _params(make_space("trendy_kangaroo"))).htf_bars == 6
    plain = make_space("trendy_kangaroo", {"bars_per_day": "24"})
    # trend periods: htf_ema 10-50 higher-timeframe bars (x4 on 1h), ema 20-200 bars
    assert s.max_lookback() - plain.max_lookback() == 50 * 4 - 200
    with pytest.raises(ValueError):
        TrendyKangarooSpace(bars_per_day=12.0)


@pytest.mark.parametrize("cls", [WammieMoolahSpace, SPACES["last_kiss"]])
def test_zone_defined_spaces_reject_no_zones(cls):
    with pytest.raises(ValueError, match="zones"):
        cls(use_zones=False)


def test_pattern_spaces_defaults():
    assert make_space("big_belt").default_min_trades == 5
    assert make_space("big_belt").daily_validate_years == 2.0
    assert make_space("macd").default_min_trades == 10
    assert make_space("macd").daily_validate_years == 1.0


@pytest.mark.parametrize("name", ["kangaroo_tail", "big_shadow", "wammie_moolah", "last_kiss",
                                  "big_belt", "trendy_kangaroo"])
def test_walk_forward_runs_with_every_pattern(name):
    from backtester.engine import CostModel
    from backtester.optimise.runner import walk_forward
    from backtester.optimise.search import make_space
    wf = walk_forward(pattern_walk(16000), make_space(name), CostModel(),
                      train_years=1, validate_years=0.5, n_trials=4, seed=0, min_trades=1,
                      random_runs=3)
    assert wf.strategy == name and wf.folds


# ---- trend period units and the window gap (F3) ---------------------------------------

def test_trendy_max_lookback_adds_one_trend_period():
    ema = make_space("trendy_kangaroo")
    assert ema.max_lookback() == math.ceil(250.0) + 10 + 200
    htf = make_space("trendy_kangaroo", {"trend": "htf_ema"})
    assert htf.max_lookback() == math.ceil(250.0) + 10 + math.ceil(50 * 5)


def test_trendy_htf_ema_period_range_is_in_higher_timeframe_bars():
    htf = make_space("trendy_kangaroo", {"trend": "htf_ema"})
    dim = next(d for d in htf.dimensions() if d.name == "trend_period")
    assert (dim.low, dim.high, dim.log) == (10.0, 50.0, True)
    for kind in ("ema", "zlema"):
        dim = next(d for d in make_space("trendy_kangaroo", {"trend": kind}).dimensions()
                   if d.name == "trend_period")
        assert (dim.low, dim.high) == (20.0, 200.0)
    custom = make_space("trendy_kangaroo", {"trend": "htf_ema", "trend_period_max": "80"})
    assert (custom.trend_period_min, custom.trend_period_max) == (10.0, 80.0)


@pytest.mark.parametrize("trend", ["ema", "htf_ema"])
def test_trendy_space_round_trips_through_logged_params(trend):
    from backtester.optimise.search import space_from_logged
    space = make_space("trendy_kangaroo", {"trend": trend, "bars_per_day": "6"})
    logged = {f"space_{k}": str(v) for k, v in space.describe().items()}
    assert logged["space_trend_period_max"] == ("50.0" if trend == "htf_ema" else "200.0")
    again = space_from_logged("trendy_kangaroo", logged)
    assert again == space and again.max_lookback() == space.max_lookback()


# ---- scaled exits and tight-stop skipping ---------------------------------------------

@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_exit_scale_scales_stop_and_target_keeping_the_ratio(name, walk, scale):
    base, _ = BUILDERS[name]().setups(walk)
    got, _ = BUILDERS[name](exit_scale=scale).setups(walk)
    assert base and [s.bar for s in got] == [s.bar for s in base]
    for a, b in zip(base, got, strict=True):
        assert (b.direction, b.entry) == (a.direction, a.entry)
        assert b.stop - b.entry == pytest.approx(scale * (a.stop - a.entry), rel=1e-12)
        assert b.target - b.entry == pytest.approx(scale * (a.target - a.entry), rel=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_min_stop_spreads_skips_setups_with_tight_stops(name, walk):
    base, _ = BUILDERS[name]().setups(walk)
    spread = walk.spread_open.numpy()
    n = len(spread)
    ratios = [abs(s.entry - s.stop) / spread[min(s.bar + 1, n - 1)] for s in base]
    for k in (3.0, float(np.median(ratios))):
        got, _ = BUILDERS[name](min_stop_spreads=k).setups(walk)
        want = [s for s in base if abs(s.entry - s.stop) >= k * spread[min(s.bar + 1, n - 1)]]
        assert [repr(s) for s in got] == [repr(s) for s in want]
    assert 0 < len(want) < len(base)  # the median cut skips some and keeps some
    assert BUILDERS[name](min_stop_spreads=1e9).setups(walk)[0] == []


def test_skipping_checks_the_scaled_stop(walk):
    base, _ = BUILDERS["big_shadow"]().setups(walk)
    spread = walk.spread_open.numpy()
    k = float(np.median([abs(s.entry - s.stop) / spread[s.bar + 1] for s in base]))
    plain = BUILDERS["big_shadow"](min_stop_spreads=k).setups(walk)[0]
    wide = BUILDERS["big_shadow"](min_stop_spreads=k, exit_scale=2.0).setups(walk)[0]
    assert len(wide) > len(plain)


def test_new_exit_settings_validated_and_described():
    with pytest.raises(ValueError):
        BUILDERS["big_shadow"](exit_scale=0.0)
    with pytest.raises(ValueError):
        BUILDERS["big_shadow"](min_stop_spreads=-1.0)
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            BUILDERS["big_shadow"](breakeven_at=bad)
    d = BUILDERS["big_shadow"]().describe()
    assert not {"exit_scale", "min_stop_spreads", "breakeven_at"} & set(d)  # as old runs
    d = BUILDERS["big_shadow"](exit_scale=1.5, min_stop_spreads=2.0,
                               breakeven_at=0.6).describe()
    assert (d["exit_scale"], d["min_stop_spreads"], d["breakeven_at"]) == (1.5, 2.0, 0.6)


@pytest.mark.parametrize("name", PATTERN_SPACES)
def test_exit_switches_add_their_dimensions(name):
    plain = make_space(name)
    both = make_space(name, {"scale_exits": "true", "skip_tight": "true",
                             "breakeven": "true"})
    added = {d.name: d for d in both.dimensions()}
    assert set(added) - {d.name for d in plain.dimensions()} == {
        "exit_scale", "min_stop_spreads", "breakeven_at"}
    assert (added["breakeven_at"].low, added["breakeven_at"].high) == (0.3, 0.9)
    assert (added["exit_scale"].low, added["exit_scale"].high, added["exit_scale"].log) == (
        0.5, 2.0, True)
    assert (added["min_stop_spreads"].low, added["min_stop_spreads"].high) == (0.0, 10.0)
    p = _params(both) | {"exit_scale": 1.7, "min_stop_spreads": 4.0, "breakeven_at": 0.6}
    s = both.from_params(p)
    assert (s.exit_scale, s.min_stop_spreads, s.breakeven_at) == (1.7, 4.0, 0.6)
    s = plain.from_params(_params(plain))
    assert (s.exit_scale, s.min_stop_spreads, s.breakeven_at) == (1.0, 0.0, 0.0)


def test_exit_switches_round_trip_and_pool_apart_but_old_runs_pool_with_new_defaults():
    from backtester.dashboard.compare import _setup, fixed_params
    from backtester.optimise.search import space_from_logged
    base = {"strategy": "wammie_moolah", "train_years": "4", "validate_years": "1"}
    logged = lambda sp: base | {f"space_{k}": str(v)  # noqa: E731
                                for k, v in sp.describe().items()}
    default = make_space("wammie_moolah")
    scaled = make_space("wammie_moolah", {"scale_exits": "true"})
    assert space_from_logged("wammie_moolah", logged(scaled)) == scaled
    old = {k: v for k, v in logged(default).items()
           if not k.startswith(("space_scale_exits", "space_skip_tight", "space_exit_scale",
                                "space_min_stop_spreads", "space_breakeven"))}
    assert fixed_params(old) == fixed_params(logged(default))
    assert fixed_params(logged(scaled)) != fixed_params(logged(default))
    be = make_space("wammie_moolah", {"breakeven": "true"})
    assert space_from_logged("wammie_moolah", logged(be)) == be
    assert fixed_params(logged(be)) != fixed_params(logged(default))
    assert "breakeven at 0.3-0.9" in _setup(logged(be))
    assert "scale exits" in _setup(logged(scaled)) and "exit scale 0.5-2" in _setup(
        logged(scaled))
    assert "exit scale" not in _setup(logged(default))


@pytest.mark.parametrize("name", NAMES)
def test_breakeven_reaches_the_simulator(name, walk):
    plain = BUILDERS[name]().simulation(walk).trades
    be = BUILDERS[name](breakeven_at=0.3).simulation(walk).trades
    assert plain and "breakeven" not in {t.reason for t in plain}
    assert "breakeven" in {t.reason for t in be}
