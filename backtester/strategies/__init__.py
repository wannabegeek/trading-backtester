"""Strategies: map market data to target positions in [-1, +1]."""

from backtester.strategies.base import BuyAndHold, IndicatorLine, Strategy
from backtester.strategies.ema_crossover import EMACrossover
from backtester.strategies.patterns import (
    BigBelt,
    BigShadow,
    KangarooTail,
    LastKiss,
    PatternStrategy,
    TrendyKangaroo,
    WammieMoolah,
)
from backtester.strategies.rules import (
    BollingerReversion,
    DonchianBreakout,
    MACDCrossover,
    RSIReversion,
)

__all__ = ["BigBelt", "BigShadow", "BollingerReversion", "BuyAndHold", "DonchianBreakout",
           "EMACrossover", "IndicatorLine", "KangarooTail", "LastKiss", "MACDCrossover",
           "PatternStrategy", "RSIReversion", "Strategy", "TrendyKangaroo", "WammieMoolah"]
