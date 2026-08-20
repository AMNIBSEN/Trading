"""Typed views over Trading 212 API payloads.

The API returns loosely-typed JSON; these dataclasses give the rest of the
codebase a stable shape and tolerate fields being added or renamed upstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


def _f(value: Any, default: float = 0.0) -> float:
    """Coerce to float, tolerating None and non-numeric junk."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _dt(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class Cash:
    """Account cash breakdown from ``/equity/account/cash``."""

    free: float
    total: float
    invested: float
    ppl: float
    result: float
    blocked: float

    @classmethod
    def from_api(cls, d: dict[str, Any]) -> "Cash":
        return cls(
            free=_f(d.get("free")),
            total=_f(d.get("total")),
            invested=_f(d.get("invested")),
            ppl=_f(d.get("ppl")),
            result=_f(d.get("result")),
            blocked=_f(d.get("blocked")),
        )


@dataclass(frozen=True)
class Position:
    """An open equity position from ``/equity/portfolio``."""

    ticker: str
    quantity: float
    average_price: float
    current_price: float
    ppl: float
    initial_fill_date: datetime | None = None

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.average_price

    @property
    def return_pct(self) -> float:
        if self.average_price == 0:
            return 0.0
        return (self.current_price - self.average_price) / self.average_price

    @classmethod
    def from_api(cls, d: dict[str, Any]) -> "Position":
        return cls(
            ticker=str(d.get("ticker", "")),
            quantity=_f(d.get("quantity")),
            average_price=_f(d.get("averagePrice")),
            current_price=_f(d.get("currentPrice")),
            ppl=_f(d.get("ppl")),
            initial_fill_date=_dt(d.get("initialFillDate")),
        )


@dataclass(frozen=True)
class Order:
    """A working or historical order."""

    id: str
    ticker: str
    quantity: float
    type: str
    status: str
    limit_price: float | None = None
    stop_price: float | None = None
    created: datetime | None = None

    @classmethod
    def from_api(cls, d: dict[str, Any]) -> "Order":
        limit = d.get("limitPrice")
        stop = d.get("stopPrice")
        return cls(
            id=str(d.get("id", "")),
            ticker=str(d.get("ticker", "")),
            quantity=_f(d.get("quantity")),
            type=str(d.get("type", "")),
            status=str(d.get("status", "")),
            limit_price=_f(limit) if limit is not None else None,
            stop_price=_f(stop) if stop is not None else None,
            created=_dt(d.get("dateCreated") or d.get("creationTime")),
        )


@dataclass(frozen=True)
class Instrument:
    """Tradable instrument metadata from ``/equity/metadata/instruments``."""

    ticker: str
    name: str
    currency: str
    type: str
    isin: str = ""
    short_name: str = ""
    min_trade_quantity: float = 0.0
    max_open_quantity: float = 0.0
    working_schedule_id: int | None = None

    @classmethod
    def from_api(cls, d: dict[str, Any]) -> "Instrument":
        wsid = d.get("workingScheduleId")
        return cls(
            ticker=str(d.get("ticker", "")),
            name=str(d.get("name", "")),
            currency=str(d.get("currencyCode", "")),
            type=str(d.get("type", "")),
            isin=str(d.get("isin", "")),
            short_name=str(d.get("shortName", "")),
            min_trade_quantity=_f(d.get("minTradeQuantity")),
            max_open_quantity=_f(d.get("maxOpenQuantity")),
            working_schedule_id=int(wsid) if wsid is not None else None,
        )


@dataclass(frozen=True)
class AccountInfo:
    """Account currency and id from ``/equity/account/info``."""

    id: str
    currency: str

    @classmethod
    def from_api(cls, d: dict[str, Any]) -> "AccountInfo":
        return cls(
            id=str(d.get("id", "")),
            currency=str(d.get("currencyCode", "")),
        )
