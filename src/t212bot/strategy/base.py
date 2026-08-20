"""Strategy interface and the signal type it produces.

Important constraint: Trading 212 Invest and Stocks ISA accounts - the only
account types the public API supports - are **long-only**. There is no short
selling, so strategies emit BUY (open/increase) and SELL (close/reduce) only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    FLAT = "FLAT"


@dataclass
class Signal:
    """A trading intention for one instrument on one bar."""

    symbol: str
    side: Side
    # Conviction in [0, 1]; used to rank and to scale position size.
    strength: float
    price: float
    # ATR at signal time, used for stop placement and sizing.
    atr: float
    reasons: list[str] = field(default_factory=list)
    volatility: float = 0.0
    #: Name of the strategy that produced this signal. Positions carry it so
    #: the exit decision can be delegated back to the model that opened them.
    source: str = ""

    def __post_init__(self) -> None:
        self.strength = float(min(max(self.strength, 0.0), 1.0))

    @property
    def actionable(self) -> bool:
        return self.side in (Side.BUY, Side.SELL) and self.strength > 0

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"Signal({self.symbol} {self.side.value} "
            f"strength={self.strength:.2f} px={self.price:.2f})"
        )


class Strategy(ABC):
    """Turns a price history into a signal."""

    name: str = "base"

    @abstractmethod
    def generate(self, symbol: str, df: pd.DataFrame) -> Signal:
        """Evaluate the most recent bar of ``df`` and return a Signal."""

    def min_bars(self) -> int:
        """Bars required before this strategy produces meaningful output."""
        return 50

    def should_exit(self, df: pd.DataFrame, source: str | None = None) -> tuple[bool, str]:
        """Whether an open position should be closed. Default: never.

        ``source`` names the strategy that opened the position, letting
        composite strategies route the decision to the right member.
        """
        return False, ""

    def evaluate(self, symbol: str, df: pd.DataFrame) -> Signal:
        """Generate a signal and stamp it with this strategy's name.

        Done centrally so individual strategies never have to remember to set
        ``source`` on every return path.
        """
        sig = self.generate(symbol, df)
        if not sig.source:
            sig.source = self.name
        return sig

    def scan(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        """Run over a universe, returning actionable signals, best first."""
        signals = []
        for symbol, df in data.items():
            if len(df) < self.min_bars():
                continue
            try:
                sig = self.evaluate(symbol, df)
            except (ValueError, KeyError, ZeroDivisionError):
                continue
            if sig.actionable:
                signals.append(sig)
        return sorted(signals, key=lambda s: s.strength, reverse=True)
