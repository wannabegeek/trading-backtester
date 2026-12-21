"""Gradient search: tune a strategy's parameters with PyTorch.

The search runs over the same space as Optuna. Each dimension gets an
unconstrained variable z, mapped into its range by a sigmoid (on a log scale
where the space searches that way), so every step stays inside the space:

    value = low + (high - low) * sigmoid(z)            (log: in log space)

From each of ``restarts`` random starting points, Adam maximises the
annualised Sharpe ratio of the *soft* positions (tanh of the signal), after
costs, on the training window; turnover costs are |p_t - p_{t-1}|, so the
gradient sees them. Soft positions only approximate the hard ones that are
traded, so each restart's end point is scored with hard positions, exactly
as an Optuna trial is, and the best of those wins. Restarts that end with
fewer than ``min_trades`` trades are dropped, as pruned trials are.

Each restart counts as one trial for the deflated Sharpe ratio. That is
generous to the gradient route: every step looks at a new parameter set,
but neighbouring steps are close, so counting steps would overstate it too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import optuna
import torch

from backtester.engine import CostModel, Market
from backtester.metrics import sharpe_ratio
from backtester.metrics.differentiable import sharpe as soft_sharpe
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import Dim, SearchSpace, count_trades

METHODS = ("optuna", "gradient")


@dataclass
class TrialRecord:
    number: int
    params: dict[str, float]
    value: float | None              # training Sharpe, hard positions; None if dropped
    trades: int
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchOutcome:
    """What a search on one training window found, whichever method ran it."""

    method: str
    trials: list[TrialRecord]

    @property
    def complete(self) -> list[TrialRecord]:
        return [t for t in self.trials if t.value is not None]

    @property
    def best(self) -> TrialRecord:
        done = self.complete
        if not done:
            raise RuntimeError("no trial completed")
        return max(done, key=lambda t: t.value)  # type: ignore[arg-type,return-value]

    @property
    def best_params(self) -> dict[str, float]:
        return dict(self.best.params)


def from_study(study: optuna.Study) -> SearchOutcome:
    return SearchOutcome("optuna", [
        TrialRecord(t.number, {k: float(v) for k, v in t.params.items()}, t.value,
                    t.user_attrs.get("trades", 0))
        for t in study.trials])


# ---- the mapping between dimensions and unconstrained variables ---------------------

def to_values(z: torch.Tensor, dims: list[Dim]) -> dict[str, torch.Tensor]:
    out = {}
    for zi, d in zip(z, dims, strict=True):
        s = torch.sigmoid(zi)
        if d.log:
            lo, hi = math.log(d.low), math.log(d.high)
            out[d.name] = torch.exp(lo + (hi - lo) * s)
        else:
            out[d.name] = d.low + (d.high - d.low) * s
    return out


def to_z(values: dict[str, float], dims: list[Dim]) -> torch.Tensor:
    zs = []
    for d in dims:
        v = values[d.name]
        if d.log:
            s = (math.log(v) - math.log(d.low)) / (math.log(d.high) - math.log(d.low))
        else:
            s = (v - d.low) / (d.high - d.low)
        s = min(max(s, 1e-6), 1 - 1e-6)
        zs.append(math.log(s / (1 - s)))
    return torch.tensor(zs, dtype=torch.float64)


def random_start(dims: list[Dim], rng: np.random.Generator) -> dict[str, float]:
    """A point drawn evenly over each range (log-evenly where it's searched on a log scale),
    kept off the very edges, where the sigmoid's gradient vanishes."""
    out = {}
    for d in dims:
        s = rng.uniform(0.05, 0.95)
        if d.log:
            out[d.name] = math.exp(math.log(d.low) + s * (math.log(d.high) - math.log(d.low)))
        else:
            out[d.name] = d.low + s * (d.high - d.low)
    return out


# ---- the search ------------------------------------------------------------------

def check_space(space: SearchSpace) -> None:
    if not getattr(space, "gradient", False):
        raise ValueError(f"{space.name} has no soft positions, so it can't be tuned by "
                         f"gradient; use --method optuna (gradient works for "
                         f"ema_crossover and macd)")
    if any(d.integer for d in space.dimensions()):
        raise ValueError(f"{space.name} has whole-number parameters; use --method optuna")


def gradient_search(space: SearchSpace, market: Market, train: tuple[int, int],
                    costs: CostModel | None = None, *, restarts: int = 10, steps: int = 60,
                    lr: float = 0.1, seed: int = 0, min_trades: int = 10) -> SearchOutcome:
    """Maximise soft-position Sharpe on bars [train) from ``restarts`` starting points;
    score each end point with hard positions."""
    check_space(space)
    dims = space.dimensions()
    start, end = train
    rng = np.random.default_rng(seed)
    trials = []
    for r in range(restarts):
        init = random_start(dims, rng)
        z = to_z(init, dims).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        first = last = float("nan")
        for step in range(steps):
            opt.zero_grad()
            strategy = space.from_params(to_values(z, dims))
            res = backtest_window(strategy, market, start, end, costs, soft=True)
            loss = -soft_sharpe(res.net, res.periods_per_year)
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()
            last = -float(loss.detach())
            if step == 0:
                first = last
        with torch.no_grad():
            params = {k: float(v) for k, v in to_values(z.detach(), dims).items()}
        hard = backtest_window(space.from_params(params), market, start, end, costs)
        trades = count_trades(hard.positions.numpy())
        value = sharpe_ratio(hard.net.numpy(), hard.periods_per_year)
        ok = trades >= min_trades and math.isfinite(value)
        trials.append(TrialRecord(r, params, value if ok else None, trades,
                                  {"soft_sharpe_start": first, "soft_sharpe_end": last,
                                   **{f"start_{k}": v for k, v in init.items()}}))
    return SearchOutcome("gradient", trials)
