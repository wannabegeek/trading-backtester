"""Optuna search over a strategy's parameters on one training window."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import optuna

from backtester.engine import CostModel, Market
from backtester.metrics import sharpe_ratio
from backtester.optimise.evaluate import backtest_window
from backtester.strategies import EMACrossover, Strategy


class SearchSpace(Protocol):
    name: str

    def build(self, trial: optuna.Trial) -> Strategy: ...
    def from_params(self, params: dict[str, Any]) -> Strategy: ...
    def max_lookback(self) -> int: ...
    def describe(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class EMACrossoverSpace:
    """Slow period on a log scale, and the fast period as a fraction of it,
    so every trial satisfies fast < slow without rejecting any."""

    slow_min: float = 10.0
    slow_max: float = 200.0
    fast_ratio_min: float = 0.1
    fast_ratio_max: float = 0.8
    bias_corrected: bool = False
    long_only: bool = False
    name: str = "ema_crossover"

    def __post_init__(self):
        if not 2 < self.slow_min < self.slow_max:
            raise ValueError("need 2 < slow_min < slow_max")
        if not 0 < self.fast_ratio_min < self.fast_ratio_max < 1:
            raise ValueError("need 0 < fast_ratio_min < fast_ratio_max < 1")

    def build(self, trial: optuna.Trial) -> EMACrossover:
        return self.from_params({
            "slow_period": trial.suggest_float("slow_period", self.slow_min, self.slow_max,
                                               log=True),
            "fast_ratio": trial.suggest_float("fast_ratio", self.fast_ratio_min,
                                              self.fast_ratio_max),
        })

    def from_params(self, params: dict[str, Any]) -> EMACrossover:
        slow = float(params["slow_period"])
        # Periods below 1 bar aren't meaningful for an EMA.
        fast = max(1.0, float(params["fast_ratio"]) * slow)
        return EMACrossover(fast, slow, bias_corrected=self.bias_corrected,
                            long_only=self.long_only)

    def max_lookback(self) -> int:
        return math.ceil(self.slow_max)

    def describe(self) -> dict[str, Any]:
        return {"slow_min": self.slow_min, "slow_max": self.slow_max,
                "fast_ratio_min": self.fast_ratio_min, "fast_ratio_max": self.fast_ratio_max,
                "bias_corrected": self.bias_corrected, "long_only": self.long_only}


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
