"""HTTP client for the Trading 212 public API.

Base URLs and endpoints follow the published v0 spec. Note two constraints
that shape the rest of this project:

* The API exposes **no OHLC / quote history** endpoint. Prices are only
  available for instruments you already hold (via the portfolio endpoint), so
  signal generation needs an external market data provider.
* Order placement is rate limited to roughly 1 request/second and, on live
  accounts, market orders are the reliably supported type.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

import requests

from .models import AccountInfo, Cash, Instrument, Order, Position
from .ratelimit import RateLimiter

log = logging.getLogger(__name__)

Environment = Literal["demo", "live"]

BASE_URLS: dict[str, str] = {
    "demo": "https://demo.trading212.com",
    "live": "https://live.trading212.com",
}


class T212Error(RuntimeError):
    """Base class for Trading 212 API failures."""


class AuthError(T212Error):
    """API key missing, invalid, or lacking the required scope."""


class RateLimited(T212Error):
    """Server returned HTTP 429 despite client-side throttling."""


class OrderRejected(T212Error):
    """The broker refused an order (bad ticker, size, market closed, ...)."""


class T212Client:
    """Thin, rate-limited wrapper around the Trading 212 REST API."""

    def __init__(
        self,
        api_key: str,
        environment: Environment = "demo",
        *,
        timeout: float = 20.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        if not api_key:
            raise AuthError("API key is required (set T212_API_KEY)")
        if environment not in BASE_URLS:
            raise ValueError(f"environment must be one of {list(BASE_URLS)}")
        self.api_key = api_key
        self.environment = environment
        self.base_url = BASE_URLS[environment]
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = session or requests.Session()
        self._limiter = limiter or RateLimiter()
        self._instrument_cache: dict[str, Instrument] | None = None

    # ---------------------------------------------------------------- core

    def _request(
        self,
        method: str,
        path: str,
        *,
        group: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        """Issue a throttled request with retries on transient failures."""
        self._limiter.acquire(group)
        url = f"{self.base_url}{path}"
        headers = {"Authorization": self.api_key, "Content-Type": "application/json"}

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json_body,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:  # network-level failure
                last_error = exc
                backoff = 2**attempt
                log.warning("%s %s failed (%s); retrying in %ss", method, path, exc, backoff)
                time.sleep(backoff)
                continue

            if resp.status_code in (401, 403):
                raise AuthError(
                    f"{resp.status_code} for {path}: check the API key is valid for "
                    f"the '{self.environment}' environment and has the needed scopes"
                )
            if resp.status_code == 429:
                backoff = 2**attempt
                log.warning("429 for %s; backing off %ss", path, backoff)
                last_error = RateLimited(path)
                time.sleep(backoff)
                continue
            if resp.status_code >= 500:
                backoff = 2**attempt
                last_error = T212Error(f"{resp.status_code} for {path}")
                time.sleep(backoff)
                continue
            if resp.status_code >= 400:
                raise OrderRejected(f"{resp.status_code} for {path}: {resp.text[:400]}")

            if not resp.content:
                return None
            try:
                return resp.json()
            except ValueError:
                return resp.text

        raise T212Error(f"{method} {path} failed after {self.max_retries} attempts") from last_error

    # ------------------------------------------------------------- account

    def account_info(self) -> AccountInfo:
        return AccountInfo.from_api(
            self._request("GET", "/api/v0/equity/account/info", group="account") or {}
        )

    def cash(self) -> Cash:
        return Cash.from_api(
            self._request("GET", "/api/v0/equity/account/cash", group="account") or {}
        )

    # ----------------------------------------------------------- portfolio

    def portfolio(self) -> list[Position]:
        data = self._request("GET", "/api/v0/equity/portfolio", group="portfolio") or []
        return [Position.from_api(d) for d in data]

    def position(self, ticker: str) -> Position | None:
        try:
            data = self._request(
                "GET", f"/api/v0/equity/portfolio/{ticker}", group="portfolio"
            )
        except OrderRejected:
            return None  # 404 => no open position
        return Position.from_api(data) if data else None

    # -------------------------------------------------------------- orders

    def orders(self) -> list[Order]:
        data = self._request("GET", "/api/v0/equity/orders", group="orders_read") or []
        return [Order.from_api(d) for d in data]

    def place_market_order(self, ticker: str, quantity: float) -> Order:
        """Place a market order. Positive quantity buys, negative sells."""
        payload = {"ticker": ticker, "quantity": quantity}
        data = self._request(
            "POST", "/api/v0/equity/orders/market", group="orders_write", json_body=payload
        )
        return Order.from_api(data or {})

    def place_limit_order(
        self,
        ticker: str,
        quantity: float,
        limit_price: float,
        time_validity: str = "DAY",
    ) -> Order:
        payload = {
            "ticker": ticker,
            "quantity": quantity,
            "limitPrice": round(limit_price, 2),
            "timeValidity": time_validity,
        }
        data = self._request(
            "POST", "/api/v0/equity/orders/limit", group="orders_write", json_body=payload
        )
        return Order.from_api(data or {})

    def place_stop_order(
        self,
        ticker: str,
        quantity: float,
        stop_price: float,
        time_validity: str = "DAY",
    ) -> Order:
        payload = {
            "ticker": ticker,
            "quantity": quantity,
            "stopPrice": round(stop_price, 2),
            "timeValidity": time_validity,
        }
        data = self._request(
            "POST", "/api/v0/equity/orders/stop", group="orders_write", json_body=payload
        )
        return Order.from_api(data or {})

    def cancel_order(self, order_id: str) -> None:
        self._request("DELETE", f"/api/v0/equity/orders/{order_id}", group="orders_write")

    # ---------------------------------------------------------- instruments

    def instruments(self, *, refresh: bool = False) -> dict[str, Instrument]:
        """Fetch the tradable universe, keyed by T212 ticker. Cached in memory."""
        if self._instrument_cache is not None and not refresh:
            return self._instrument_cache
        data = self._request(
            "GET", "/api/v0/equity/metadata/instruments", group="metadata"
        ) or []
        self._instrument_cache = {
            inst.ticker: inst for inst in (Instrument.from_api(d) for d in data) if inst.ticker
        }
        return self._instrument_cache

    # ------------------------------------------------------------- history

    def order_history(self, limit: int = 50, cursor: int | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        return self._request(
            "GET", "/api/v0/equity/history/orders", group="history", params=params
        ) or {}

    def transactions(self, limit: int = 50) -> dict[str, Any]:
        return self._request(
            "GET", "/api/v0/history/transactions", group="history", params={"limit": limit}
        ) or {}

    def ping(self) -> bool:
        """Verify credentials work against the configured environment."""
        try:
            self.account_info()
            return True
        except T212Error:
            return False
