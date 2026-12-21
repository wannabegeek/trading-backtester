"""Vectorised, differentiable backtest engine.

Timing (no look-ahead): the position p_t is decided from information up to
the close of bar t, and is filled at the open of bar t+1. It is then held
until the open of bar t+2, when the next decision takes effect. So

    gross_t   = p_t * (open_{t+2} / open_{t+1} - 1)
    turnover_t = |p_t - p_{t-1}|                    (p_{-1} = 0)
    trading_t = turnover_t * (half_spread_{t+1} + commission + slippage)
    finance_t = p_t^+ * long_rate * days_held + p_t^- * short_rate * days_held
    net_t     = gross_t - trading_t - finance_t

for t = 0 .. T-3. Costs are fractions of notional. The same code runs on
soft (training) and hard (evaluation) positions, so gradients flow through
every cost term.

Optional ``Fills`` replace open_{t+1} / open_{t+2} with intrabar entry / exit
prices (stop orders, stops and targets); NaN keeps the open.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from backtester.engine.market import Market


@dataclass(frozen=True)
class CostModel:
    """Trading costs. Spread comes from the data; the rest are assumptions.

    commission_bps, slippage_bps: per unit of turnover, in basis points.
    swap_long_annual, swap_short_annual: annual financing cost as a fraction
    of notional (positive = you pay, negative = you receive), charged on
    calendar time held, so weekends are included.
    """

    commission_bps: float = 0.0
    slippage_bps: float = 0.2
    swap_long_annual: float = 0.0
    swap_short_annual: float = 0.0
    use_spread: bool = True


@dataclass(frozen=True)
class Fills:
    """Optional intrabar fill prices, both length T and aligned to market bars.

    ``entry[b]`` is the price at which a position held during bar b starts
    (NaN: bar b's open); ``exit[b]`` the price at which it ends (NaN: bar
    b+1's open). Stop-order entries and stop/target exits use these.
    """

    entry: torch.Tensor
    exit: torch.Tensor

    def window(self, start: int, stop: int) -> Fills:
        return Fills(self.entry[start:stop], self.exit[start:stop])


@dataclass
class BacktestResult:
    positions: torch.Tensor   # p_t, length T-2 (the decisions that were filled)
    gross: torch.Tensor
    trading_cost: torch.Tensor
    financing: torch.Tensor
    net: torch.Tensor
    entry_times: np.ndarray   # open time of bar t+1 for each p_t
    entry_prices: torch.Tensor  # open_{t+1}
    periods_per_year: float
    exit_prices: torch.Tensor | None = None  # fill at the end of each p_t

    @property
    def equity(self) -> torch.Tensor:
        return torch.cumprod(1 + self.net, dim=0)

    def detach(self) -> BacktestResult:
        return BacktestResult(
            self.positions.detach(), self.gross.detach(), self.trading_cost.detach(),
            self.financing.detach(), self.net.detach(), self.entry_times,
            self.entry_prices.detach(), self.periods_per_year,
            None if self.exit_prices is None else self.exit_prices.detach())


def run_backtest(market: Market, positions: torch.Tensor,
                 costs: CostModel | None = None,
                 fills: Fills | None = None) -> BacktestResult:
    costs = costs or CostModel()
    T = len(market)
    if positions.shape != (T,):
        raise ValueError(f"positions must have shape ({T},)")
    if T < 3:
        raise ValueError("need at least three bars")
    p = positions[:-2]
    o = market.open
    entry, exit_ = o[1:-1], o[2:]
    if fills is not None:
        if fills.entry.shape != (T,) or fills.exit.shape != (T,):
            raise ValueError(f"fills must have shape ({T},)")
        entry = torch.where(torch.isnan(fills.entry[1:-1]), entry, fills.entry[1:-1])
        exit_ = torch.where(torch.isnan(fills.exit[1:-1]), exit_, fills.exit[1:-1])
    gross = p * (exit_ / entry - 1)

    prev = torch.cat([torch.zeros(1, dtype=p.dtype), p[:-1]])
    turnover = (p - prev).abs()
    per_unit = torch.full_like(entry, (costs.commission_bps + costs.slippage_bps) / 1e4)
    if costs.use_spread:
        per_unit = per_unit + (market.spread_open[1:-1] / 2) / entry
    trading = turnover * per_unit

    held = market.timestamps[2:] - market.timestamps[1:-1]
    days = torch.tensor(held / np.timedelta64(1, "s") / 86400, dtype=p.dtype)
    financing = (p.clamp(min=0) * costs.swap_long_annual
                 + (-p).clamp(min=0) * costs.swap_short_annual) * days / 365.0

    return BacktestResult(
        positions=p, gross=gross, trading_cost=trading, financing=financing,
        net=gross - trading - financing,
        entry_times=market.timestamps[1:-1], entry_prices=entry,
        periods_per_year=market.periods_per_year(), exit_prices=exit_,
    )


def concat_results(results: list[BacktestResult]) -> BacktestResult:
    """Join backtests of consecutive windows into one record.

    periods_per_year is the bar-weighted mean of the parts.
    """
    if not results:
        raise ValueError("no results to join")
    cat = lambda name: torch.cat([getattr(r, name) for r in results])  # noqa: E731
    sizes = [r.net.shape[0] for r in results]
    ppy = sum(r.periods_per_year * n for r, n in zip(results, sizes, strict=True)) / sum(sizes)
    return BacktestResult(
        positions=cat("positions"), gross=cat("gross"), trading_cost=cat("trading_cost"),
        financing=cat("financing"), net=cat("net"),
        entry_times=np.concatenate([r.entry_times for r in results]),
        entry_prices=cat("entry_prices"), periods_per_year=ppy,
        exit_prices=(None if any(r.exit_prices is None for r in results)
                     else cat("exit_prices")),
    )
