"""Broker abstraction shared by paper and live execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Fill:
    """The result of an execution attempt."""

    symbol: str
    ticker: str
    side: str
    quantity: float
    price: float
    notional: float
    commission: float = 0.0
    order_id: str = ""
    ok: bool = True
    error: str = ""
    timestamp: str = ""

    @classmethod
    def rejected(cls, symbol: str, ticker: str, side: str, reason: str) -> "Fill":
        return cls(symbol, ticker, side, 0.0, 0.0, 0.0, ok=False, error=reason,
                   timestamp=datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time account figures used by the engine and risk manager."""

    equity: float
    free_cash: float
    invested: float
    currency: str = "GBP"


class Broker(ABC):
    """Places orders and reports account state."""

    #: Human-readable label used in logs and reports.
    name: str = "broker"
    #: True when orders reach a real venue with real money.
    is_live: bool = False

    @abstractmethod
    def snapshot(self) -> AccountSnapshot: ...

    @abstractmethod
    def positions(self) -> dict[str, float]:
        """Open quantities keyed by T212 ticker."""

    @abstractmethod
    def buy(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill: ...

    @abstractmethod
    def sell(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill: ...
