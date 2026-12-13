"""Differentiable risk-adjusted returns, for use as training losses."""

from __future__ import annotations

import math

import torch


def sharpe(net: torch.Tensor, periods_per_year: float, eps: float = 1e-12) -> torch.Tensor:
    return net.mean() / (net.std() + eps) * math.sqrt(periods_per_year)


def sortino(net: torch.Tensor, periods_per_year: float, eps: float = 1e-12) -> torch.Tensor:
    downside = torch.sqrt(torch.mean(torch.clamp(net, max=0) ** 2) + eps)
    return net.mean() / downside * math.sqrt(periods_per_year)
