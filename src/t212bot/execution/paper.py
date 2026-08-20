"""Paper broker: simulates fills locally, touching no external account.

This is the default execution path. Fills are modelled at the requested price
plus a slippage penalty in the direction that hurts, so paper results are
pessimistic rather than flattering.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from ..config import ExecutionConfig
from .broker import AccountSnapshot, Broker, Fill

log = logging.getLogger(__name__)


class PaperBroker(Broker):
    name = "paper"
    is_live = False

    def __init__(
        self,
        starting_cash: float = 10_000.0,
        cfg: ExecutionConfig | None = None,
        *,
        currency: str = "GBP",
        state_file: str | Path | None = None,
    ) -> None:
        self.cfg = cfg or ExecutionConfig()
        self.cash = float(starting_cash)
        self.currency = currency
        self._positions: dict[str, float] = {}
        self._cost_basis: dict[str, float] = {}
        self._marks: dict[str, float] = {}
        self._counter = 0
        self.state_file = Path(state_file) if state_file else None
        if self.state_file:
            self._load()

    # ------------------------------------------------------------ persistence

    def _load(self) -> None:
        import json

        if not self.state_file or not self.state_file.exists():
            return
        try:
            d = json.loads(self.state_file.read_text())
            self.cash = float(d.get("cash", self.cash))
            self._positions = {k: float(v) for k, v in (d.get("positions") or {}).items()}
            self._cost_basis = {k: float(v) for k, v in (d.get("cost_basis") or {}).items()}
            self._marks = {k: float(v) for k, v in (d.get("marks") or {}).items()}
        except (OSError, ValueError) as exc:
            log.warning("could not load paper broker state: %s", exc)

    def save(self) -> None:
        import json

        if not self.state_file:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({
            "cash": self.cash,
            "positions": self._positions,
            "cost_basis": self._cost_basis,
            "marks": self._marks,
        }, indent=2))

    # ----------------------------------------------------------------- state

    def mark(self, ticker: str, price: float) -> None:
        """Update the last known price, used to value open positions."""
        if price > 0:
            self._marks[ticker] = price

    def snapshot(self) -> AccountSnapshot:
        invested = sum(
            qty * self._marks.get(t, self._cost_basis.get(t, 0.0) / qty if qty else 0.0)
            for t, qty in self._positions.items() if qty > 0
        )
        return AccountSnapshot(
            equity=self.cash + invested,
            free_cash=self.cash,
            invested=invested,
            currency=self.currency,
        )

    def positions(self) -> dict[str, float]:
        return {k: v for k, v in self._positions.items() if v > 0}

    # ---------------------------------------------------------------- orders

    def _next_id(self) -> str:
        self._counter += 1
        return f"paper-{self._counter}"

    def buy(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill:
        if quantity <= 0 or price <= 0:
            return Fill.rejected(symbol, ticker, "BUY", "invalid quantity or price")

        fill_price = price * (1 + self.cfg.slippage_pct)  # pay up
        cost = quantity * fill_price + self.cfg.commission_per_trade
        if cost > self.cash:
            return Fill.rejected(
                symbol, ticker, "BUY",
                f"insufficient cash ({self.cash:.2f} < {cost:.2f})",
            )

        self.cash -= cost
        self._positions[ticker] = self._positions.get(ticker, 0.0) + quantity
        self._cost_basis[ticker] = self._cost_basis.get(ticker, 0.0) + quantity * fill_price
        self.mark(ticker, price)
        self.save()

        return Fill(symbol, ticker, "BUY", quantity, fill_price,
                    quantity * fill_price, self.cfg.commission_per_trade,
                    self._next_id(), True, "",
                    datetime.now(timezone.utc).isoformat())

    def sell(self, symbol: str, ticker: str, quantity: float, price: float) -> Fill:
        held = self._positions.get(ticker, 0.0)
        if quantity <= 0 or price <= 0:
            return Fill.rejected(symbol, ticker, "SELL", "invalid quantity or price")
        if held <= 0:
            return Fill.rejected(symbol, ticker, "SELL", "no position held")

        quantity = min(quantity, held)
        fill_price = price * (1 - self.cfg.slippage_pct)  # sell into the bid
        proceeds = quantity * fill_price - self.cfg.commission_per_trade

        # Reduce cost basis proportionally to the fraction sold.
        if held > 0:
            self._cost_basis[ticker] = self._cost_basis.get(ticker, 0.0) * (
                1 - quantity / held
            )
        self.cash += proceeds
        remaining = held - quantity
        if remaining <= 1e-9:
            self._positions.pop(ticker, None)
            self._cost_basis.pop(ticker, None)
        else:
            self._positions[ticker] = remaining
        self.mark(ticker, price)
        self.save()

        return Fill(symbol, ticker, "SELL", quantity, fill_price,
                    quantity * fill_price, self.cfg.commission_per_trade,
                    self._next_id(), True, "",
                    datetime.now(timezone.utc).isoformat())
