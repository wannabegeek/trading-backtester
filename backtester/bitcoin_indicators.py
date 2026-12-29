"""The five indicator strategies on bitcoin: tuned each year, traded the next.

Each year from July is traded with settings found on four earlier years, ending a
gap before it. All in the coin or in cash, never short. The years are joined into
one account per search seed, so nothing is bought or sold for free where they meet.
Design: docs/superpowers/specs/2026-12-28-bitcoin-indicators-design.md
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from typing import Any

import numpy as np
import optuna
import torch

from backtester.bitcoin_trend import COST, TrendRun
from backtester.engine import CostModel, Market, run_backtest
from backtester.optimise.search import make_space, optimise
from backtester.strategies import Strategy

STRATEGIES = ("ema_crossover", "macd", "rsi_reversion", "bollinger_reversion",
              "donchian_breakout")
TIMEFRAMES = ("1d", "4h")
YEARS = tuple(range(2017, 2025))    # each starts on 1 July
SEEDS, TRIALS, MIN_TRADES = 20, 100, 10
TRAIN_YEARS, GAP = 4, 250           # the gap is in bars

Params = dict[str, Any]
Chosen = dict[tuple[int, int], Params | None]   # (seed number, year); None is cash


def _costs(cost: float) -> CostModel:
    return CostModel(commission_bps=cost * 1e4, slippage_bps=0.0)


def _space(strategy: str):
    return make_space(strategy, {"long_only": "true"})


def build(strategy: str, params: Params) -> Strategy:
    return _space(strategy).from_params(params)


def _first_bar(market: Market, year: int) -> int:
    """The first bar on or after 1 July; the decision to trade it is one bar earlier."""
    return int(np.searchsorted(market.timestamps, np.datetime64(f"{year}-07-01", "us")))


def training_window(market: Market, year: int) -> tuple[int, int]:
    """Bars [start, end) whose decisions tune ``year``."""
    end = _first_bar(market, year) - 1 - GAP
    since = (market.timestamps[max(end, 0)]
             - np.timedelta64(round(TRAIN_YEARS * 365.25 * 24), "h"))
    if end <= 0 or market.timestamps[0] > since:
        raise ValueError(f"not enough history to tune {year}")
    return int(np.searchsorted(market.timestamps, since)), end


def _search(market: Market, strategy: str, year: int, seed: int, trials: int) -> Params | None:
    study = optimise(_space(strategy), market, training_window(market, year), _costs(COST),
                     n_trials=trials, seed=seed, min_trades=MIN_TRADES)
    found = any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    return study.best_params if found else None


_shared: Market | None = None   # each worker's copy of the market


def _start_worker(name: str, timeframe: str, times: np.ndarray, prices: np.ndarray) -> None:
    global _shared
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _shared = Market(name, timeframe, times, *torch.from_numpy(prices))


def _work(job: tuple[str, int, int, int]) -> Params | None:
    assert _shared is not None
    return _search(_shared, *job)


def tune(market: Market, strategy: str, years: Sequence[int] = YEARS, seeds: int = SEEDS,
         trials: int = TRIALS, workers: int = 8) -> Chosen:
    """The best settings each search found; None if none traded often enough."""
    keys = [(k, y) for k in range(seeds) for y in years]
    jobs = [(strategy, y, 1000 * k + years.index(y), trials) for k, y in keys]
    if workers == 1:
        found = [_search(market, *job) for job in jobs]
    else:
        prices = torch.stack([market.open, market.high, market.low, market.close,
                              market.spread_open]).numpy()
        with ProcessPoolExecutor(
                workers, multiprocessing.get_context("spawn"), _start_worker,
                (market.instrument, market.timeframe, market.timestamps, prices)) as pool:
            found = list(pool.map(_work, jobs))
    return dict(zip(keys, found, strict=True))


def joined_positions(market: Market, strategy: str, chosen: Chosen, seed: int,
                     years: Iterable[int]) -> torch.Tensor:
    """One seed's position at each close, from the one before the first year.

    A year's settings make every decision that is traded in that year. The last two
    are never traded and stay zero.
    """
    years = list(years)
    begin, stop = _first_bar(market, years[0]) - 1, _first_bar(market, years[-1] + 1)
    out = torch.zeros(stop + 1 - begin, dtype=torch.float64)
    for y in years:
        params = chosen[seed, y]
        if params is None:
            continue
        a, b = _first_bar(market, y) - 1, _first_bar(market, y + 1) - 1
        with torch.no_grad():
            # b is the first decision that belongs to the next year
            pos, _ = build(strategy, params).execution(market.window(0, b))
        out[a - begin:b - begin] = pos[a:b]
    return out


def _daily(market: Market, positions: torch.Tensor, years: list[int], cost: float
           ) -> tuple[list[date], np.ndarray, np.ndarray, int]:
    """(dates, returns after costs, share of day held, trades)."""
    begin = _first_bar(market, years[0]) - 1
    if begin < 0 or begin + len(positions) > len(market):
        raise ValueError(f"no prices for all of July {years[0]} to June {years[-1] + 1}")
    r = run_backtest(market.window(begin, begin + len(positions)), positions, _costs(cost))
    first = date(years[0], 7, 1)
    n = (date(years[-1] + 1, 7, 1) - first).days
    day = (r.entry_times.astype("datetime64[D]") - np.datetime64(first)).astype(int)
    value, held = np.ones(n), np.zeros(n)
    np.multiply.at(value, day, 1 + r.net.numpy())
    np.add.at(held, day, r.positions.numpy())
    held /= np.maximum(np.bincount(day, minlength=n), 1)
    trades = int(np.count_nonzero(np.diff(r.positions.numpy(), prepend=0.0)))
    return [first + timedelta(i) for i in range(n)], value - 1, held, trades


def replay(market: Market, strategy: str, chosen: Chosen, years: Iterable[int] = YEARS,
           cost: float = COST) -> tuple[TrendRun, list[TrendRun]]:
    """Trade the chosen settings: all seeds together, then each alone.

    Together means equal money in each at the start, then left alone. ``trades`` is
    then the average per seed.
    """
    years = list(years)
    each, hold = [], None
    for k in sorted({k for k, _ in chosen}):
        pos = joined_positions(market, strategy, chosen, k, years)
        if hold is None:
            hold = _daily(market, torch.ones_like(pos), years, cost)[1]
        dates, rule, held, trades = _daily(market, pos, years, cost)
        each.append(TrendRun(dates, rule, hold, held, trades))
    if hold is None:
        raise ValueError("no settings")
    value = np.mean([np.cumprod(1 + r.rule) for r in each], axis=0)
    rule = value / np.concatenate([[1.0], value[:-1]]) - 1
    together = TrendRun(each[0].dates, rule, hold, np.mean([r.held for r in each], axis=0),
                        round(np.mean([r.trades for r in each])))
    return together, each
