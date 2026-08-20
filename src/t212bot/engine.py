"""The daily trading loop.

One ``run()`` is a complete decision cycle and is safe to invoke repeatedly -
from cron once a day, or every few minutes during a session. All the state that
makes limits meaningful is persisted, so repeated invocations behave like one
continuous session.

Order of operations matters:

1. Reconcile bot state against what the broker actually holds.
2. Manage exits *before* entries, so freed capital and freed position slots are
   available to new signals in the same cycle.
3. Apply risk gates before sizing, and sizing before execution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .config import Config
from .data.base import MarketDataProvider
from .data.tickers import TickerMap
from .execution.broker import Broker, Fill
from .journal import BotState, OpenPosition, log_trade
from .risk.limits import RiskManager
from .risk.sizing import size_position
from .strategy.base import Side, Signal, Strategy

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    """Everything that happened in one cycle, for logging and CLI output."""

    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    equity: float = 0.0
    starting_equity: float = 0.0
    day_return_pct: float = 0.0
    entries: list[Fill] = field(default_factory=list)
    exits: list[Fill] = field(default_factory=list)
    signals_considered: int = 0
    blocked: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    halted: bool = False
    halt_reason: str = ""
    target_hit: bool = False

    def summary(self) -> str:
        lines = [
            f"Run {self.timestamp}",
            f"  Equity      : {self.equity:,.2f} ({self.day_return_pct:+.2%} today)",
            f"  Signals     : {self.signals_considered} considered",
            f"  Entries     : {len(self.entries)}",
            f"  Exits       : {len(self.exits)}",
        ]
        for f in self.exits:
            lines.append(f"    SELL {f.symbol} x{f.quantity:.4f} @ {f.price:.2f}")
        for f in self.entries:
            lines.append(f"    BUY  {f.symbol} x{f.quantity:.4f} @ {f.price:.2f}")
        if self.target_hit:
            lines.append("  Daily target reached - no further entries today.")
        if self.halted:
            lines.append(f"  HALTED: {self.halt_reason}")
        for b in self.blocked[:8]:
            lines.append(f"  blocked: {b}")
        for n in self.notes[:8]:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


class TradingEngine:
    """Wires strategy, risk, data and execution into one cycle."""

    def __init__(
        self,
        cfg: Config,
        broker: Broker,
        provider: MarketDataProvider,
        strategy: Strategy,
        state: BotState | None = None,
        ticker_map: TickerMap | None = None,
    ) -> None:
        self.cfg = cfg
        self.broker = broker
        self.provider = provider
        self.strategy = strategy
        self.state = state or BotState.load(cfg.state_path)
        self.ticker_map = ticker_map or TickerMap()
        self.risk = RiskManager(cfg.risk, self.state)

    # ------------------------------------------------------------- helpers

    def _fetch(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        if not symbols:
            return {}
        return self.provider.batch_history(
            symbols, self.cfg.strategy.lookback_days, self.cfg.strategy.bar_interval
        )

    def _reconcile(self) -> list[str]:
        """Drop bot-side positions the broker no longer reports.

        They may have been sold manually, liquidated, or never filled. Keeping
        a phantom position would block re-entry and mis-state exposure.
        """
        notes: list[str] = []
        held = self.broker.positions()
        for symbol, pos in list(self.state.positions.items()):
            if pos.ticker not in held or held.get(pos.ticker, 0.0) <= 0:
                self.state.positions.pop(symbol, None)
                notes.append(f"{symbol}: no longer held at broker, dropped from state")
        return notes

    def _mark_prices(self, data: dict[str, pd.DataFrame]) -> None:
        """Push latest closes into a paper broker so equity is valued correctly."""
        marker = getattr(self.broker, "mark", None)
        if not marker:
            return
        for symbol, pos in self.state.positions.items():
            df = data.get(symbol)
            if df is not None and not df.empty:
                marker(pos.ticker, float(df["close"].iloc[-1]))

    # -------------------------------------------------------------- exits

    def _manage_exits(
        self, data: dict[str, pd.DataFrame], report: RunReport, force_all: bool = False
    ) -> None:
        for symbol, pos in list(self.state.positions.items()):
            df = data.get(symbol)
            price = float(df["close"].iloc[-1]) if df is not None and not df.empty else 0.0
            if price <= 0:
                report.notes.append(f"{symbol}: no price, cannot evaluate exit")
                continue

            reason = ""
            if force_all:
                reason = "risk halt: flattening"
            else:
                hit, why = self.risk.check_exit(symbol, price)
                if hit:
                    reason = why
                else:
                    checker = getattr(self.strategy, "should_exit", None)
                    if checker and df is not None:
                        should, why2 = checker(df, pos.source)
                        if should:
                            reason = why2

            if not reason:
                if self.risk.update_trailing_stop(symbol, price):
                    report.notes.append(
                        f"{symbol}: stop trailed to {pos.stop_price:.2f}"
                    )
                continue

            fill = self.broker.sell(symbol, pos.ticker, pos.quantity, price)
            if fill.ok:
                pnl = (fill.price - pos.entry_price) * fill.quantity
                report.exits.append(fill)
                self.state.positions.pop(symbol, None)
                log_trade(self.cfg.state_path, {
                    "action": "SELL", "symbol": symbol, "ticker": pos.ticker,
                    "quantity": fill.quantity, "price": fill.price,
                    "entry_price": pos.entry_price, "pnl": round(pnl, 2),
                    "reason": reason, "mode": self.broker.name,
                })
                log.info("EXIT %s @ %.2f (%s) pnl %.2f", symbol, fill.price, reason, pnl)
            else:
                report.notes.append(f"{symbol}: exit failed - {fill.error}")

    # ------------------------------------------------------------ entries

    def _open_positions(
        self, signals: list[Signal], data: dict[str, pd.DataFrame], report: RunReport
    ) -> None:
        for sig in signals:
            if sig.side is not Side.BUY:
                continue

            snap = self.broker.snapshot()
            exposure = snap.invested
            open_count = len(self.state.positions)

            # Re-check the daily gate each iteration: an entry can move equity
            # enough to cross the target or the loss limit mid-cycle.
            day_gate = self.risk.check_day(snap.equity)
            if not day_gate:
                report.blocked.append(day_gate.reason)
                break

            ticker = self.ticker_map.to_t212(sig.symbol)
            if not ticker:
                report.blocked.append(f"{sig.symbol}: not tradable on Trading 212")
                continue

            order = size_position(
                sig, snap.equity, snap.free_cash, exposure, self.cfg.risk
            )
            if not order.valid:
                report.blocked.append(f"{sig.symbol}: {order.reason}")
                continue

            verdict = self.risk.check_entry(
                sig.symbol, order.notional, snap.equity, exposure, open_count
            )
            if not verdict:
                report.blocked.append(f"{sig.symbol}: {verdict.reason}")
                continue

            fill = self.broker.buy(sig.symbol, ticker, order.quantity, order.entry_price)
            if not fill.ok:
                report.blocked.append(f"{sig.symbol}: {fill.error}")
                continue

            self.state.positions[sig.symbol] = OpenPosition(
                symbol=sig.symbol,
                ticker=ticker,
                quantity=fill.quantity,
                entry_price=fill.price,
                stop_price=order.stop_price,
                take_profit_price=order.take_profit_price,
                source=sig.source,
            )
            report.entries.append(fill)
            log_trade(self.cfg.state_path, {
                "action": "BUY", "symbol": sig.symbol, "ticker": ticker,
                "quantity": fill.quantity, "price": fill.price,
                "stop": order.stop_price, "target": order.take_profit_price,
                "strength": round(sig.strength, 3), "reasons": sig.reasons,
                "mode": self.broker.name,
            })
            log.info("ENTRY %s x%.4f @ %.2f (strength %.2f)",
                     sig.symbol, fill.quantity, fill.price, sig.strength)

    # ---------------------------------------------------------------- run

    def run(self) -> RunReport:
        """Execute one full decision cycle."""
        report = RunReport()

        snap = self.broker.snapshot()
        if self.state.peak_equity <= 0:
            self.state.peak_equity = snap.equity
        day = self.state.today(snap.equity)
        report.starting_equity = day.starting_equity

        report.notes.extend(self._reconcile())

        # Price data for the universe plus anything currently held.
        symbols = list(dict.fromkeys(
            list(self.cfg.strategy.universe) + list(self.state.positions)
        ))
        data = self._fetch(symbols)
        if not data:
            report.notes.append("no market data available; nothing to do")
            report.equity = snap.equity
            self._finish(report, snap.equity)
            return report

        self._mark_prices(data)
        snap = self.broker.snapshot()
        report.equity = snap.equity
        day.ending_equity = snap.equity
        report.day_return_pct = day.return_pct

        # Account-level gates first - these can force a full flatten.
        account_gate = self.risk.check_account(snap.equity)
        if not account_gate:
            report.halted = True
            report.halt_reason = account_gate.reason
            if account_gate.flatten:
                self._manage_exits(data, report, force_all=True)
            self._finish(report, snap.equity)
            return report

        # Daily gates: target reached or loss limit hit both stop new entries.
        day_gate = self.risk.check_day(snap.equity)
        if not day_gate:
            report.target_hit = day.target_hit
            report.halted = not day.target_hit
            report.halt_reason = day_gate.reason
            report.blocked.append(day_gate.reason)
            # Hitting the daily target banks gains; hitting the loss limit
            # flattens to stop the bleeding. Both close open risk.
            self._manage_exits(data, report, force_all=day_gate.flatten)
            self._finish(report, self.broker.snapshot().equity)
            return report

        # Normal path: manage existing risk, then look for new opportunities.
        self._manage_exits(data, report)

        candidates = {s: df for s, df in data.items() if s not in self.state.positions}
        signals = self.strategy.scan(candidates)
        report.signals_considered = len(signals)
        self._open_positions(signals, data, report)

        self._finish(report, self.broker.snapshot().equity)
        return report

    def _finish(self, report: RunReport, equity: float) -> None:
        day = self.state.today(equity)
        day.ending_equity = equity
        day.trades = len(report.entries) + len(report.exits)
        report.equity = equity
        report.day_return_pct = day.return_pct
        report.target_hit = day.target_hit
        self.state.peak_equity = max(self.state.peak_equity, equity)
        self.state.prune()
        self.state.save(self.cfg.state_path)

    def close_day(self) -> None:
        """Finalise the day. Call once after the close to roll the streak."""
        equity = self.broker.snapshot().equity
        rec = self.state.close_day(equity)
        self.state.save(self.cfg.state_path)
        log.info("Day %s closed: %+.2f%%", rec.date, rec.return_pct * 100)
