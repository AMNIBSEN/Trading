"""Live broker: sends real orders to Trading 212.

Guard rails, because this path moves real money:

* Construction fails unless ``confirm_live_trading`` is set.
* Only market orders are used - the type Trading 212 supports most reliably on
  live accounts.
* Order placement is throttled by the client's rate limiter to ~1/second.
* Sells are clamped to the quantity actually held, so the bot cannot
  accidentally open a short (which Invest/ISA accounts do not permit anyway).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from ..api.client import OrderRejected, T212Client, T212Error
from ..config import ExecutionConfig
from .broker import AccountSnapshot, Broker, Fill

log = logging.getLogger(__name__)


class LiveBroker(Broker):
    name = "trading212"

    def __init__(self, client: T212Client, cfg: ExecutionConfig) -> None:
        if cfg.mode != "live":
            raise ValueError("LiveBroker requires execution.mode == 'live'")
        if not cfg.confirm_live_trading:
            raise PermissionError(
                "Refusing to construct LiveBroker without "
                "execution.confirm_live_trading. This gate exists to stop an "
                "accidental config from trading real money."
            )
        self.client = client
        self.cfg = cfg
        self.is_live = client.environment == "live"
        if self.is_live:
            log.warning("LIVE TRADING ENABLED against a real Trading 212 account")
        else:
            log.info("Trading against the Trading 212 demo environment")

    # ----------------------------------------------------------------- state

    def snapshot(self) -> AccountSnapshot:
        cash = self.client.cash()
        info = self.client.account_info()
        return AccountSnapshot(
            equity=cash.total,
            free_cash=cash.free,
            invested=cash.invested,
            currency=info.currency or "GBP",
        )

    def positions(self) -> dict[str, float]:
        return {p.ticker: p.quantity for p in self.client.portfolio() if p.quantity > 0}

    # ---------------------------------------------------------------- orders

    def buy(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill:
        if quantity <= 0:
            return Fill.rejected(symbol, ticker, "BUY", "invalid quantity")
        try:
            order = self.client.place_market_order(ticker, quantity)
        except OrderRejected as exc:
            log.error("buy %s rejected: %s", ticker, exc)
            return Fill.rejected(symbol, ticker, "BUY", str(exc))
        except T212Error as exc:
            log.error("buy %s failed: %s", ticker, exc)
            return Fill.rejected(symbol, ticker, "BUY", str(exc))

        log.info("BUY %s x%.4f submitted (order %s)", ticker, quantity, order.id)
        return Fill(
            symbol, ticker, "BUY", quantity, price, quantity * price,
            0.0, order.id, True, "", datetime.now(timezone.utc).isoformat(),
        )

    def sell(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill:
        if quantity <= 0:
            return Fill.rejected(symbol, ticker, "SELL", "invalid quantity")

        # Never sell more than is held; the API would reject it and a partial
        # position is better than a failed exit.
        held = self.positions().get(ticker, 0.0)
        if held <= 0:
            return Fill.rejected(symbol, ticker, "SELL", "no position held")
        quantity = min(quantity, held)

        try:
            order = self.client.place_market_order(ticker, -quantity)
        except OrderRejected as exc:
            log.error("sell %s rejected: %s", ticker, exc)
            return Fill.rejected(symbol, ticker, "SELL", str(exc))
        except T212Error as exc:
            log.error("sell %s failed: %s", ticker, exc)
            return Fill.rejected(symbol, ticker, "SELL", str(exc))

        log.info("SELL %s x%.4f submitted (order %s)", ticker, quantity, order.id)
        return Fill(
            symbol, ticker, "SELL", quantity, price, quantity * price,
            0.0, order.id, True, "", datetime.now(timezone.utc).isoformat(),
        )

    def cancel_all(self) -> int:
        """Cancel every working order. Used when flattening on a risk halt."""
        cancelled = 0
        try:
            for order in self.client.orders():
                try:
                    self.client.cancel_order(order.id)
                    cancelled += 1
                except T212Error as exc:
                    log.warning("could not cancel %s: %s", order.id, exc)
        except T212Error as exc:
            log.warning("could not list orders: %s", exc)
        return cancelled
