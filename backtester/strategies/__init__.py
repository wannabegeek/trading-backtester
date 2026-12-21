"""Strategies: map market data to target positions in [-1, +1]."""

from backtester.strategies.base import BuyAndHold, IndicatorLine, Strategy
from backtester.strategies.ema_crossover import EMACrossover
from backtester.strategies.rules import (
    BollingerReversion,
    DonchianBreakout,
    MACDCrossover,
    RSIReversion,
)

__all__ = ["BollingerReversion", "BuyAndHold", "DonchianBreakout", "EMACrossover",
           "IndicatorLine", "MACDCrossover", "RSIReversion", "Strategy"]
