"""Position sizing.

Sizing is driven by *risk*, not by capital: the quantity is chosen so that
being stopped out costs a fixed fraction of equity. That keeps the loss from a
bad trade constant regardless of how volatile the instrument is.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import RiskConfig
from ..strategy.base import Signal


@dataclass(frozen=True)
class SizedOrder:
    """A signal converted into a concrete, risk-checked quantity."""

    symbol: str
    quantity: float
    entry_price: float
    stop_price: float
    take_profit_price: float
    risk_amount: float
    notional: float
    reason: str = ""

    @property
    def valid(self) -> bool:
        return self.quantity > 0


def stop_distance(signal: Signal, cfg: RiskConfig) -> float:
    """Distance from entry to stop, in price terms, clamped to sane bounds."""
    raw = signal.atr * cfg.stop_loss_atr_mult
    floor = signal.price * cfg.min_stop_pct
    ceiling = signal.price * cfg.max_stop_pct
    return max(floor, min(raw, ceiling))


def size_position(
    signal: Signal,
    equity: float,
    free_cash: float,
    current_exposure: float,
    cfg: RiskConfig,
    *,
    allow_fractional: bool = True,
) -> SizedOrder:
    """Convert a signal into a quantity that respects every sizing limit."""
    price = signal.price
    if price <= 0 or equity <= 0:
        return SizedOrder(signal.symbol, 0, price, 0, 0, 0, 0, "invalid price/equity")

    dist = stop_distance(signal, cfg)
    if dist <= 0:
        return SizedOrder(signal.symbol, 0, price, 0, 0, 0, 0, "zero stop distance")

    stop_px = price - dist
    take_px = price + signal.atr * cfg.take_profit_atr_mult

    # 1. Risk budget for this trade, scaled by conviction. A marginal signal
    #    gets a fraction of the risk a strong one does.
    conviction = 0.5 + 0.5 * signal.strength
    risk_budget = equity * cfg.risk_per_trade_pct * conviction
    qty = risk_budget / dist
    limiter = "risk budget"

    # 2. Never exceed the per-position cap.
    max_by_position = (equity * cfg.max_position_pct) / price
    if qty > max_by_position:
        qty, limiter = max_by_position, "max_position_pct"

    # 3. Respect the portfolio-wide exposure ceiling.
    exposure_headroom = equity * cfg.max_total_exposure_pct - current_exposure
    if exposure_headroom <= 0:
        return SizedOrder(signal.symbol, 0, price, stop_px, take_px, 0, 0,
                          "exposure ceiling reached")
    max_by_exposure = exposure_headroom / price
    if qty > max_by_exposure:
        qty, limiter = max_by_exposure, "max_total_exposure_pct"

    # 4. Can't spend cash we don't have (leave a small buffer for slippage).
    max_by_cash = (free_cash * 0.98) / price
    if qty > max_by_cash:
        qty, limiter = max_by_cash, "available cash"

    if not allow_fractional:
        qty = float(int(qty))

    qty = round(max(qty, 0.0), 6)
    if qty <= 0:
        return SizedOrder(signal.symbol, 0, price, stop_px, take_px, 0, 0,
                          f"size rounded to zero ({limiter})")

    return SizedOrder(
        symbol=signal.symbol,
        quantity=qty,
        entry_price=price,
        stop_price=round(stop_px, 4),
        take_profit_price=round(take_px, 4),
        risk_amount=round(qty * dist, 2),
        notional=round(qty * price, 2),
        reason=f"limited by {limiter}",
    )
