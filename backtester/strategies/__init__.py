"""Strategies: map market data to target positions in [-1, +1]."""

from backtester.strategies.base import BuyAndHold, Strategy
from backtester.strategies.ema_crossover import EMACrossover

__all__ = ["BuyAndHold", "EMACrossover", "Strategy"]
