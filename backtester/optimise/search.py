"""Optuna search over a strategy's parameters on one training window."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np
import optuna
import torch

from backtester.engine import CostModel, Market
from backtester.metrics import sharpe_ratio
from backtester.optimise.evaluate import backtest_window
from backtester.patterns.zones import ZoneParams
from backtester.strategies import (
    BollingerReversion,
    DonchianBreakout,
    EMACrossover,
    MACDCrossover,
    RSIReversion,
    Strategy,
)
from backtester.strategies.patterns import (
    TREND_KINDS,
    BigBelt,
    BigShadow,
    KangarooTail,
    LastKiss,
    TrendyKangaroo,
    WammieMoolah,
)


@dataclass(frozen=True)
class Dim:
    """One searched parameter: a range, sampled on a log scale or not, whole or not."""

    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False


class SearchSpace(Protocol):
    name: ClassVar[str]

    def dimensions(self) -> list[Dim]: ...
    def build(self, trial: optuna.Trial) -> Strategy: ...
    def from_params(self, params: dict[str, Any]) -> Strategy: ...
    def max_lookback(self) -> int: ...
    def describe(self) -> dict[str, Any]: ...


class _Space:
    """Shared behaviour; subclasses are frozen dataclasses with a ``name``."""

    name: ClassVar[str]
    gradient: ClassVar[bool] = False    # True if the gradient search can tune it
    default_min_trades: ClassVar[int] = 10
    daily_validate_years: ClassVar[float] = 1.0

    def dimensions(self) -> list[Dim]:
        raise NotImplementedError

    def from_params(self, params: dict[str, Any]) -> Strategy:
        raise NotImplementedError

    def build(self, trial: optuna.Trial) -> Strategy:
        params: dict[str, Any] = {}
        for d in self.dimensions():
            if d.integer:
                params[d.name] = trial.suggest_int(d.name, int(d.low), int(d.high), log=d.log)
            else:
                params[d.name] = trial.suggest_float(d.name, d.low, d.high, log=d.log)
        return self.from_params(params)

    def describe(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # type: ignore[call-overload]

    def _check(self) -> None:
        for d in self.dimensions():
            if not d.low < d.high or (d.log and d.low <= 0):
                raise ValueError(f"bad range for {d.name}: {d.low}..{d.high}")


def _num(v: Any) -> Any:
    """A tensor carrying a gradient as it is (the gradient search), anything else as a float."""
    return v if isinstance(v, torch.Tensor) and v.requires_grad else float(v)


def _at_least_one(v: Any) -> Any:
    return v.clamp(min=1.0) if isinstance(v, torch.Tensor) else max(1.0, v)


@dataclass(frozen=True)
class EMACrossoverSpace(_Space):
    """Slow period on a log scale, and the fast period as a fraction of it,
    so every trial satisfies fast < slow without rejecting any."""

    slow_min: float = 10.0
    slow_max: float = 200.0
    fast_ratio_min: float = 0.1
    fast_ratio_max: float = 0.8
    bias_corrected: bool = False
    long_only: bool = False
    name: ClassVar[str] = "ema_crossover"
    gradient: ClassVar[bool] = True     # has soft positions, so the gradient search works

    def __post_init__(self):
        if not 2 < self.slow_min < self.slow_max:
            raise ValueError("need 2 < slow_min < slow_max")
        if not 0 < self.fast_ratio_min < self.fast_ratio_max < 1:
            raise ValueError("need 0 < fast_ratio_min < fast_ratio_max < 1")

    def dimensions(self) -> list[Dim]:
        return [Dim("slow_period", self.slow_min, self.slow_max, log=True),
                Dim("fast_ratio", self.fast_ratio_min, self.fast_ratio_max)]

    def from_params(self, params: dict[str, Any]) -> EMACrossover:
        slow = _num(params["slow_period"])
        # Periods below 1 bar aren't meaningful for an EMA.
        fast = _at_least_one(_num(params["fast_ratio"]) * slow)
        return EMACrossover(fast, slow, bias_corrected=self.bias_corrected,
                            long_only=self.long_only)

    def max_lookback(self) -> int:
        return math.ceil(self.slow_max)


@dataclass(frozen=True)
class MACDSpace(_Space):
    """Slow period (log scale), fast as a fraction of slow, signal period (log)."""

    slow_min: float = 10.0
    slow_max: float = 200.0
    fast_ratio_min: float = 0.1
    fast_ratio_max: float = 0.8
    signal_min: float = 2.0
    signal_max: float = 50.0
    long_only: bool = False
    name: ClassVar[str] = "macd"
    gradient: ClassVar[bool] = True

    def __post_init__(self):
        self._check()
        if not (0 < self.fast_ratio_min and self.fast_ratio_max < 1):
            raise ValueError("need 0 < fast_ratio_min < fast_ratio_max < 1")

    def dimensions(self) -> list[Dim]:
        return [Dim("slow_period", self.slow_min, self.slow_max, log=True),
                Dim("fast_ratio", self.fast_ratio_min, self.fast_ratio_max),
                Dim("signal_period", self.signal_min, self.signal_max, log=True)]

    def from_params(self, params: dict[str, Any]) -> MACDCrossover:
        slow = _num(params["slow_period"])
        return MACDCrossover(_at_least_one(_num(params["fast_ratio"]) * slow), slow,
                             _num(params["signal_period"]), long_only=self.long_only)

    def max_lookback(self) -> int:
        return math.ceil(self.slow_max + self.signal_max)


@dataclass(frozen=True)
class RSIReversionSpace(_Space):
    """RSI period (log scale) and the distance of the entry thresholds from 50."""

    period_min: float = 2.0
    period_max: float = 50.0
    band_min: float = 5.0
    band_max: float = 40.0
    long_only: bool = False
    name: ClassVar[str] = "rsi_reversion"

    def __post_init__(self):
        self._check()
        if not (0 < self.band_min and self.band_max < 50):
            raise ValueError("need 0 < band_min < band_max < 50")

    def dimensions(self) -> list[Dim]:
        return [Dim("period", self.period_min, self.period_max, log=True),
                Dim("band", self.band_min, self.band_max)]

    def from_params(self, params: dict[str, Any]) -> RSIReversion:
        return RSIReversion(float(params["period"]), float(params["band"]),
                            long_only=self.long_only)

    def max_lookback(self) -> int:
        return math.ceil(self.period_max)


@dataclass(frozen=True)
class BollingerSpace(_Space):
    """Band window in bars (log scale) and band width in standard deviations."""

    window_min: int = 10
    window_max: int = 200
    width_min: float = 1.0
    width_max: float = 3.0
    long_only: bool = False
    name: ClassVar[str] = "bollinger_reversion"

    def __post_init__(self):
        self._check()
        if self.window_min < 2:
            raise ValueError("need window_min >= 2")

    def dimensions(self) -> list[Dim]:
        return [Dim("window", self.window_min, self.window_max, log=True, integer=True),
                Dim("width", self.width_min, self.width_max)]

    def from_params(self, params: dict[str, Any]) -> BollingerReversion:
        return BollingerReversion(int(round(float(params["window"]))), float(params["width"]),
                                  long_only=self.long_only)

    def max_lookback(self) -> int:
        return int(self.window_max)


@dataclass(frozen=True)
class DonchianSpace(_Space):
    """Entry channel in bars (log scale), exit channel as a fraction of it."""

    entry_min: int = 10
    entry_max: int = 200
    exit_ratio_min: float = 0.2
    exit_ratio_max: float = 1.0
    long_only: bool = False
    name: ClassVar[str] = "donchian_breakout"

    def __post_init__(self):
        self._check()
        if self.entry_min < 2 or not (0 < self.exit_ratio_min and self.exit_ratio_max <= 1):
            raise ValueError("need entry_min >= 2 and 0 < exit_ratio_min < exit_ratio_max <= 1")

    def dimensions(self) -> list[Dim]:
        return [Dim("entry", self.entry_min, self.entry_max, log=True, integer=True),
                Dim("exit_ratio", self.exit_ratio_min, self.exit_ratio_max)]

    def from_params(self, params: dict[str, Any]) -> DonchianBreakout:
        entry = int(round(float(params["entry"])))
        exit_ = min(entry, max(2, int(round(float(params["exit_ratio"]) * entry))))
        return DonchianBreakout(entry, exit_, long_only=self.long_only)

    def max_lookback(self) -> int:
        return int(self.entry_max)


# ---- Naked Forex pattern spaces ------------------------------------------------

# bars_per_day -> bars in one higher-timeframe bar (1h->4h, 4h->1d, 1d->1w)
_HTF_BARS = {24.0: 4, 6.0: 6, 1.0: 5}
# default trend_period range: chart bars (ema, zlema), higher-timeframe bars (htf_ema)
_TREND_PERIODS = {False: (20.0, 200.0), True: (10.0, 50.0)}


@dataclass(frozen=True)
class PatternSpace(_Space):
    """Zone dimensions shared by every pattern strategy, then the pattern's own.

    ``zone_days`` is a look-back in days, turned into bars with ``bars_per_day``
    (1 / 6 / 24 for 1d / 4h / 1h), so one range suits every timeframe.
    """

    tol_min: float = 0.1
    tol_max: float = 1.5
    zone_days_min: float = 20.0
    zone_days_max: float = 250.0
    swing_min: int = 2
    swing_max: int = 10
    touches_min: int = 2
    touches_max: int = 5
    bandwidth_min: float = 0.1
    bandwidth_max: float = 1.0
    confidence_min: float = 0.0
    confidence_max: float = 0.8
    use_zones: bool = True
    use_density: bool = True
    long_only: bool = False
    bars_per_day: float = 1.0
    buffer: float = 0.1
    min_rr: float = 1.0
    target_r: float = 2.0
    max_hold: int = 20
    entry_bars: int = 1
    scale_exits: bool = False       # search exit_scale: stop and target distances x scale
    exit_scale_min: float = 0.5
    exit_scale_max: float = 2.0
    skip_tight: bool = False        # search min_stop_spreads: skip stops under k spreads
    min_stop_spreads_min: float = 0.0
    min_stop_spreads_max: float = 10.0
    breakeven: bool = False         # search breakeven_at: stop to the fill once this far
    breakeven_at_min: float = 0.3   # (fraction of the way to the target)
    breakeven_at_max: float = 0.9
    default_min_trades: ClassVar[int] = 5
    daily_validate_years: ClassVar[float] = 2.0

    def __post_init__(self):
        self._check()
        if self.zone_days_min <= 0 or self.bars_per_day <= 0:
            raise ValueError("need zone_days_min > 0 and bars_per_day > 0")

    def _pattern_dims(self) -> list[Dim]:
        return []

    def _make(self, zone: ZoneParams, params: dict[str, Any], **kw: Any) -> Strategy:
        raise NotImplementedError

    def _extra_lookback(self) -> int:
        return 0

    def dimensions(self) -> list[Dim]:
        dims = [Dim("tol", self.tol_min, self.tol_max),
                Dim("zone_days", self.zone_days_min, self.zone_days_max, log=True),
                Dim("swing", self.swing_min, self.swing_max, integer=True),
                Dim("touches", self.touches_min, self.touches_max, integer=True)]
        if self.use_density:
            dims += [Dim("bandwidth", self.bandwidth_min, self.bandwidth_max),
                     Dim("confidence", self.confidence_min, self.confidence_max)]
        dims += self._pattern_dims()
        if self.scale_exits:
            dims.append(Dim("exit_scale", self.exit_scale_min, self.exit_scale_max, log=True))
        if self.skip_tight:
            dims.append(Dim("min_stop_spreads", self.min_stop_spreads_min,
                            self.min_stop_spreads_max))
        if self.breakeven:
            dims.append(Dim("breakeven_at", self.breakeven_at_min, self.breakeven_at_max))
        return dims

    def from_params(self, params: dict[str, Any]) -> Strategy:
        common = dict(swing=int(round(float(params["swing"]))),
                      lookback=max(1, round(float(params["zone_days"]) * self.bars_per_day)),
                      tol=float(params["tol"]), touches=int(round(float(params["touches"]))))
        if self.use_density:
            zone = ZoneParams(**common, bandwidth=float(params["bandwidth"]),
                              confidence=float(params["confidence"]))
        else:
            zone = ZoneParams(**common, confidence=0.0, use_density=False)
        return self._make(zone, params, use_zones=self.use_zones, long_only=self.long_only,
                          buffer=self.buffer, min_rr=self.min_rr, target_r=self.target_r,
                          max_hold=self.max_hold, entry_bars=self.entry_bars,
                          exit_scale=(float(params["exit_scale"]) if self.scale_exits
                                      else 1.0),
                          min_stop_spreads=(float(params["min_stop_spreads"])
                                            if self.skip_tight else 0.0),
                          breakeven_at=(float(params["breakeven_at"]) if self.breakeven
                                        else 0.0))

    def max_lookback(self) -> int:
        return (math.ceil(self.zone_days_max * self.bars_per_day) + int(self.swing_max)
                + self._extra_lookback())


class _NeedsZones:
    """Mixin for spaces whose pattern is made of zones."""

    def _require_zones(self) -> None:
        if not self.use_zones:  # type: ignore[attr-defined]
            raise ValueError(f"{self.name} is defined by zones; "  # type: ignore[attr-defined]
                             "use_zones=false makes no sense")


@dataclass(frozen=True)
class KangarooTailSpace(PatternSpace):
    size_mult_min: float = 1.0
    size_mult_max: float = 3.0
    room: int = 7
    name: ClassVar[str] = "kangaroo_tail"

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("size_mult", self.size_mult_min, self.size_mult_max)]

    def _make(self, zone, params, **kw):
        return KangarooTail(zone, float(params["size_mult"]), room=self.room, **kw)


@dataclass(frozen=True)
class BigShadowSpace(PatternSpace):
    room_min: int = 5
    room_max: int = 30
    name: ClassVar[str] = "big_shadow"

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("room", self.room_min, self.room_max, integer=True)]

    def _make(self, zone, params, **kw):
        return BigShadow(zone, int(round(float(params["room"]))), **kw)


@dataclass(frozen=True)
class WammieMoolahSpace(_NeedsZones, PatternSpace):
    gap_min_min: int = 3
    gap_min_max: int = 30
    name: ClassVar[str] = "wammie_moolah"

    def __post_init__(self):
        super().__post_init__()
        self._require_zones()

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("gap_min", self.gap_min_min, self.gap_min_max, integer=True)]

    def _make(self, zone, params, **kw):
        return WammieMoolah(zone, int(round(float(params["gap_min"]))), **kw)


@dataclass(frozen=True)
class LastKissSpace(_NeedsZones, PatternSpace):
    kiss_bars_min: int = 2
    kiss_bars_max: int = 20
    name: ClassVar[str] = "last_kiss"

    def __post_init__(self):
        super().__post_init__()
        self._require_zones()

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("kiss_bars", self.kiss_bars_min, self.kiss_bars_max, integer=True)]

    def _make(self, zone, params, **kw):
        return LastKiss(zone, int(round(float(params["kiss_bars"]))), **kw)


@dataclass(frozen=True)
class BigBeltSpace(PatternSpace):
    size_mult_min: float = 1.0
    size_mult_max: float = 3.0
    name: ClassVar[str] = "big_belt"

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("size_mult", self.size_mult_min, self.size_mult_max)]

    def _make(self, zone, params, **kw):
        return BigBelt(zone, float(params["size_mult"]), **kw)


@dataclass(frozen=True)
class TrendyKangarooSpace(PatternSpace):
    """``trend_period`` counts bars of the trend's own timeframe: chart bars for ema and
    zlema (default 20-200), higher-timeframe bars for htf_ema (default 10-50). A range
    left unset (None) takes the trend's default, so ``describe()`` logs the numbers."""

    trend_period_min: float | None = None
    trend_period_max: float | None = None
    trend: str = "ema"
    size_mult: float = 1.5
    name: ClassVar[str] = "trendy_kangaroo"

    def __post_init__(self):
        if self.trend not in TREND_KINDS:
            raise ValueError(f"unknown trend {self.trend!r}; choose from "
                             f"{', '.join(TREND_KINDS)}")
        low, high = _TREND_PERIODS[self.trend == "htf_ema"]
        if self.trend_period_min is None:
            object.__setattr__(self, "trend_period_min", low)
        if self.trend_period_max is None:
            object.__setattr__(self, "trend_period_max", high)
        super().__post_init__()
        self._htf_bars()

    def _htf_bars(self) -> int:
        try:
            return _HTF_BARS[float(self.bars_per_day)]
        except KeyError:
            raise ValueError(f"bars_per_day must be 24, 6 or 1, not {self.bars_per_day}") from None

    def _pattern_dims(self) -> list[Dim]:
        return [Dim("trend_period", float(self.trend_period_min),  # type: ignore[arg-type]
                    float(self.trend_period_max), log=True)]  # type: ignore[arg-type]

    def _make(self, zone, params, **kw):
        return TrendyKangaroo(zone, float(params["trend_period"]), trend=self.trend,
                              size_mult=self.size_mult, htf_bars=self._htf_bars(), **kw)

    def _extra_lookback(self) -> int:
        # one trend period; the strategy's 3x warm-up only reads bars before the window
        htf = self._htf_bars() if self.trend == "htf_ema" else 1
        return math.ceil(float(self.trend_period_max) * htf)  # type: ignore[arg-type]


SPACES: dict[str, type] = {cls.name: cls for cls in (
    EMACrossoverSpace, MACDSpace, RSIReversionSpace, BollingerSpace, DonchianSpace,
    KangarooTailSpace, BigShadowSpace, WammieMoolahSpace, LastKissSpace, BigBeltSpace,
    TrendyKangarooSpace)}


def make_space(strategy: str, overrides: dict[str, str] | None = None) -> SearchSpace:
    """A strategy's search space, with fields overridden from text (CLI or MLflow).

    Unknown fields are an error; booleans accept true/false (any case).
    """
    if strategy not in SPACES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(SPACES)}")
    cls = SPACES[strategy]
    fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, text in (overrides or {}).items():
        if key not in fields:
            raise ValueError(f"{strategy} has no setting {key!r}; it has {', '.join(fields)}")
        default = fields[key].default
        if isinstance(default, bool):
            kwargs[key] = str(text).lower() == "true"
        elif isinstance(default, int):
            kwargs[key] = int(float(text))
        elif isinstance(default, str):
            kwargs[key] = str(text)
        else:
            kwargs[key] = float(text)
    return cls(**kwargs)


def space_from_logged(strategy: str, params: dict[str, str]) -> SearchSpace:
    """Rebuild a run's search space from its MLflow ``space_*`` params."""
    return make_space(strategy, {k[len("space_"):]: v for k, v in params.items()
                                 if k.startswith("space_")})


def count_trades(positions: np.ndarray) -> int:
    """Number of runs of constant non-zero position (as in the trade log)."""
    prev = np.concatenate([[0.0], positions[:-1]])
    return int(np.sum((positions != 0) & (positions != prev)))


def optimise(space: SearchSpace, market: Market, train: tuple[int, int],
             costs: CostModel | None = None, *, n_trials: int = 100, seed: int = 0,
             min_trades: int = 10) -> optuna.Study:
    """Maximise annualised Sharpe (after costs, hard positions) on bars [train).

    Trials with fewer than ``min_trades`` trades, or no variation in returns,
    are pruned: a high Sharpe from a handful of trades is luck, not an edge.
    """
    start, end = train

    def objective(trial: optuna.Trial) -> float:
        strategy = space.build(trial)
        r = backtest_window(strategy, market, start, end, costs)
        trades = count_trades(r.positions.numpy())
        trial.set_user_attr("trades", trades)
        if trades < min_trades:
            raise optuna.TrialPruned(f"{trades} trades < {min_trades}")
        value = sharpe_ratio(r.net.numpy(), r.periods_per_year)
        if not math.isfinite(value):
            raise optuna.TrialPruned("Sharpe undefined")
        return value

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study
