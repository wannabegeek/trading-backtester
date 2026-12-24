"""Exponential moving averages, differentiable in the smoothing factor alpha.

Both functions take a 1-D price tensor and alpha as a float or a 0-d tensor
(which may require grad). They are computed blockwise: within a block of
``block`` bars the recursion is unrolled into a lower-triangular matrix of
powers of beta = 1 - alpha, and the state is carried between blocks. That
keeps the cost at O(T x block), is numerically stable (only non-negative
powers of beta appear) and lets gradients flow to alpha.

Definitions (t = 0, 1, ...):

* ``ema``: the classic recursion seeded with the first price,
  e_0 = x_0, e_t = beta * e_{t-1} + alpha * x_t
  (pandas ``ewm(alpha=a, adjust=False)``).
* ``bias_corrected_ema``: the recursion seeded with zero, then divided by
  the total weight so far, as in the Adam optimiser:
  m_t = beta * m_{t-1} + alpha * x_t, m_{-1} = 0, result m_t / (1 - beta^(t+1)).
  The early values are not dragged towards zero (or towards x_0); it equals
  pandas ``ewm(alpha=a, adjust=True)``.
"""

from __future__ import annotations

import math

import torch

Number = float | torch.Tensor


def period_to_alpha(period: Number) -> Number:
    """The usual span convention: alpha = 2 / (period + 1). Keeps a tensor's gradient."""
    if float(period.detach() if isinstance(period, torch.Tensor) else period) < 1:
        raise ValueError("period must be >= 1")
    return 2.0 / (period + 1.0)


def alpha_to_period(alpha: Number) -> float:
    a = float(alpha.detach()) if isinstance(alpha, torch.Tensor) else float(alpha)
    if not 0 < a <= 1:
        raise ValueError("alpha must be in (0, 1]")
    return 2.0 / a - 1.0


def alpha_from_logit(logit: torch.Tensor) -> torch.Tensor:
    """Map an unconstrained parameter to alpha in (0, 1), for optimisers."""
    return torch.sigmoid(logit)


def logit_from_period(period: float) -> torch.Tensor:
    # period 1 means alpha = 1 (the price itself), whose logit is infinite;
    # cap alpha just below 1, which is the same average to within 1e-12.
    a = min(period_to_alpha(period), 1 - 1e-12)
    return torch.tensor(math.log(a / (1 - a)), dtype=torch.float64)


def _as_alpha(alpha: Number, like: torch.Tensor) -> torch.Tensor:
    if isinstance(alpha, torch.Tensor):
        a = alpha.to(dtype=like.dtype, device=like.device)
    else:
        a = torch.tensor(float(alpha), dtype=like.dtype, device=like.device)
    if a.ndim != 0:
        raise ValueError("alpha must be a scalar")
    if not a.requires_grad and not 0 < float(a) <= 1:
        raise ValueError("alpha must be in (0, 1]")
    return a


def _filter(x: torch.Tensor, alpha: torch.Tensor, init: torch.Tensor,
            block: int) -> torch.Tensor:
    """y_t = beta * y_{t-1} + alpha * x_t with y_{-1} = init, blockwise."""
    beta = 1 - alpha
    n = x.shape[0]
    L = min(block, n)
    idx = torch.arange(L, device=x.device, dtype=x.dtype)
    lag = idx[:, None] - idx[None, :]                       # i - j
    mask = lag >= 0
    # beta ** lag on and below the diagonal, 0 above (clamp avoids negative powers).
    powers = torch.where(mask, beta ** lag.clamp(min=0), torch.zeros((), dtype=x.dtype))
    carry_w = beta ** (idx + 1)                             # weight of the carried state
    out, state = [], init
    for s in range(0, n, L):
        xb = x[s:s + L]
        m = xb.shape[0]
        yb = alpha * (powers[:m, :m] @ xb) + carry_w[:m] * state
        out.append(yb)
        state = yb[-1]
    return torch.cat(out)


def ema(x: torch.Tensor, alpha: Number, block: int = 256) -> torch.Tensor:
    """Classic EMA seeded with the first value."""
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("x must be a non-empty 1-D tensor")
    a = _as_alpha(alpha, x)
    # Seeding with x_0 is the same as a carried state of x_0 before t=0.
    return _filter(x, a, x[0], block)


def bias_corrected_ema(x: torch.Tensor, alpha: Number, block: int = 256) -> torch.Tensor:
    """EMA seeded with zero and divided by (1 - beta^(t+1))."""
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("x must be a non-empty 1-D tensor")
    a = _as_alpha(alpha, x)
    m = _filter(x, a, torch.zeros((), dtype=x.dtype, device=x.device), block)
    t = torch.arange(1, x.shape[0] + 1, device=x.device, dtype=x.dtype)
    return m / (1 - (1 - a) ** t)


def zlema(x: torch.Tensor, period: float) -> torch.Tensor:
    """Zero-lag EMA: an EMA of 2x - x_lagged, with lag L = round((period - 1) / 2).

    x_lagged[t] = x[max(t - L, 0)], so the first values reuse x[0].
    """
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("x must be a non-empty 1-D tensor")
    n = x.shape[0]
    lag = min(int(round((period - 1) / 2)), n - 1)
    if lag > 0:
        lagged = torch.cat([x[:1].expand(lag), x[:n - lag]])
    else:
        lagged = x
    return ema(2 * x - lagged, period_to_alpha(period))
