"""Random entries with the same trade count and holding periods as a strategy.

The baseline answers: could you have done as well by trading just as often,
holding just as long, but entering at random? Trade durations are the
strategy's own, shuffled; the flat time between trades is spread at random.
Directions follow the strategy's long/short mix. Two trades that touch must
point in opposite directions, or the trade log would read them as one; a
one-sided strategy (e.g. long-only) always has a flat bar between trades,
so the random version does too.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch


def _random_split(total: int, parts: int, rng: np.random.Generator) -> np.ndarray:
    """``total`` split into ``parts`` non-negative integers, uniformly at random."""
    cuts = np.sort(rng.integers(0, total + 1, size=parts - 1))
    return np.diff(np.concatenate([[0], cuts, [total]]))


def random_entry_positions(trades: pl.DataFrame, n: int, rng: np.random.Generator,
                           dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Positions (-1, 0, +1) for n decisions, matching ``trades`` (a trade log)."""
    pos = np.zeros(n)
    k = trades.height
    if k == 0:
        return torch.tensor(pos, dtype=dtype)
    durations = rng.permutation(trades["bars"].to_numpy())
    directions = trades["direction"].to_list()
    one_sided = len(set(directions)) == 1
    min_gap = 1 if one_sided else 0
    flat = n - int(durations.sum())
    if flat < min_gap * (k - 1):
        raise ValueError("trades don't fit in n bars")
    # k+1 flat stretches: before the first trade, between trades, after the last.
    gaps = _random_split(flat - min_gap * (k - 1), k + 1, rng)
    gaps[1:-1] += min_gap
    p_long = sum(d == "long" for d in directions) / k

    i = gaps[0]
    prev = 0.0
    for j in range(k):
        if one_sided:
            side = 1.0 if directions[0] == "long" else -1.0
        elif j > 0 and gaps[j] == 0:
            side = -prev  # touching the previous trade: must flip
        else:
            side = 1.0 if rng.random() < p_long else -1.0
        pos[i:i + durations[j]] = side
        prev = side
        i += durations[j] + gaps[j + 1]
    return torch.tensor(pos, dtype=dtype)
