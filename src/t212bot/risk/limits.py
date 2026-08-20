"""Pre-trade risk gates.

Every gate here can veto trading. The ordering is deliberate: account-level
kill switches are evaluated before daily limits, which are evaluated before
per-trade checks, so the most serious condition is always the reported reason.

The daily *target* is treated as a stopping condition, not just a goal. Once
the configured gain is banked the bot stops opening new positions for the day.
Continuing to trade after hitting target is how a good day becomes a bad one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from ..config import RiskConfig
from ..journal import BotState, DayRecord

log = logging.getLogger(__name__)


class Decision(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class RiskVerdict:
    decision: Decision
    reason: str = ""
    # True when the block should also close existing positions.
    flatten: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW

    def __bool__(self) -> bool:
        return self.allowed


class RiskManager:
    """Enforces account-level and per-trade risk limits."""

    def __init__(self, cfg: RiskConfig, state: BotState) -> None:
        self.cfg = cfg
        self.state = state

    # ------------------------------------------------------- account gates

    def check_account(self, equity: float) -> RiskVerdict:
        """Account-level gates that stop all new trading."""
        cfg = self.cfg

        if self.state.killed:
            return RiskVerdict(Decision.BLOCK,
                               f"kill switch active: {self.state.kill_reason}")

        peak = max(self.state.peak_equity, equity)
        if peak > 0:
            drawdown = (peak - equity) / peak
            if drawdown >= cfg.max_drawdown_pct:
                self.state.killed = True
                self.state.kill_reason = (
                    f"drawdown {drawdown:.1%} exceeded limit {cfg.max_drawdown_pct:.1%}"
                )
                log.error("KILL SWITCH: %s", self.state.kill_reason)
                return RiskVerdict(Decision.BLOCK, self.state.kill_reason, flatten=True)

        if self.state.consecutive_loss_days >= cfg.max_consecutive_loss_days:
            return RiskVerdict(
                Decision.BLOCK,
                f"{self.state.consecutive_loss_days} consecutive losing days "
                f"(limit {cfg.max_consecutive_loss_days}); review before resuming",
            )

        return RiskVerdict(Decision.ALLOW)

    # --------------------------------------------------------- daily gates

    def check_day(self, equity: float) -> RiskVerdict:
        """Daily target / loss limit gates."""
        cfg = self.cfg
        day: DayRecord = self.state.today(equity)
        start = day.starting_equity
        if start <= 0:
            return RiskVerdict(Decision.ALLOW)

        change = (equity - start) / start

        if change >= cfg.daily_target_pct:
            day.target_hit = True
            return RiskVerdict(
                Decision.BLOCK,
                f"daily target reached ({change:+.2%} vs "
                f"{cfg.daily_target_pct:+.2%}); banking gains",
                flatten=True,
            )

        if change <= -cfg.daily_loss_limit_pct:
            day.halted = True
            day.halt_reason = f"daily loss limit hit ({change:+.2%})"
            return RiskVerdict(Decision.BLOCK, day.halt_reason, flatten=True)

        if day.halted:
            return RiskVerdict(Decision.BLOCK, day.halt_reason or "day halted")

        return RiskVerdict(Decision.ALLOW)

    # ---------------------------------------------------- per-trade gates

    def check_entry(
        self,
        symbol: str,
        notional: float,
        equity: float,
        current_exposure: float,
        open_positions: int,
    ) -> RiskVerdict:
        """Gates that apply to one prospective new position."""
        cfg = self.cfg

        if symbol in self.state.positions:
            return RiskVerdict(Decision.BLOCK, f"already holding {symbol}")

        if open_positions >= cfg.max_open_positions:
            return RiskVerdict(
                Decision.BLOCK,
                f"at position limit ({open_positions}/{cfg.max_open_positions})",
            )

        if notional <= 0:
            return RiskVerdict(Decision.BLOCK, "zero notional")

        if equity > 0 and notional / equity > cfg.max_position_pct + 1e-9:
            return RiskVerdict(
                Decision.BLOCK,
                f"position {notional / equity:.1%} exceeds cap {cfg.max_position_pct:.1%}",
            )

        projected = current_exposure + notional
        if equity > 0 and projected / equity > cfg.max_total_exposure_pct + 1e-9:
            return RiskVerdict(
                Decision.BLOCK,
                f"exposure would reach {projected / equity:.1%}, "
                f"cap {cfg.max_total_exposure_pct:.1%}",
            )

        return RiskVerdict(Decision.ALLOW)

    # -------------------------------------------------------------- exits

    def check_exit(self, symbol: str, price: float) -> tuple[bool, str]:
        """Whether a held position has hit its stop or target."""
        pos = self.state.positions.get(symbol)
        if not pos or price <= 0:
            return False, ""
        if pos.stop_price > 0 and price <= pos.stop_price:
            return True, f"stop loss hit at {price:.2f} (stop {pos.stop_price:.2f})"
        if pos.take_profit_price > 0 and price >= pos.take_profit_price:
            return True, f"take profit hit at {price:.2f} (target {pos.take_profit_price:.2f})"
        return False, ""

    def update_trailing_stop(self, symbol: str, price: float) -> bool:
        """Ratchet a stop up behind a rising price. Never loosens a stop."""
        pos = self.state.positions.get(symbol)
        if not pos or price <= 0:
            return False
        if price <= pos.high_water_price:
            return False

        pos.high_water_price = price
        # Anchor to the original risk, not the current (already-trailed) stop.
        risk = pos.initial_risk or (pos.entry_price - pos.stop_price)
        if risk <= 0:
            return False
        # Once the trade is up 1R, trail the stop one R behind the high water
        # mark, so further gains keep ratcheting the floor upward.
        if price >= pos.entry_price + risk:
            new_stop = max(pos.stop_price, price - risk)
            if new_stop > pos.stop_price:
                pos.stop_price = round(new_stop, 4)
                return True
        return False

    def daily_summary(self, equity: float) -> str:
        day = self.state.today(equity)
        return (
            f"equity {equity:,.2f} | day {day.return_pct:+.2%} "
            f"(target {self.cfg.daily_target_pct:+.2%}, "
            f"stop {-self.cfg.daily_loss_limit_pct:+.2%}) | "
            f"positions {len(self.state.positions)} | "
            f"loss streak {self.state.consecutive_loss_days}"
        )
