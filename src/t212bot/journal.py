"""Persistent bot state and the trade journal.

State survives between runs so that daily limits, the kill switch and the
losing-streak counter still mean something when the bot is invoked once a day
from cron rather than run as a long-lived process.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STATE_FILE = "bot_state.json"
TRADES_FILE = "trades.jsonl"


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


@dataclass
class DayRecord:
    """One trading day's outcome."""

    date: str
    starting_equity: float
    ending_equity: float = 0.0
    realised_pnl: float = 0.0
    trades: int = 0
    target_hit: bool = False
    halted: bool = False
    halt_reason: str = ""

    @property
    def return_pct(self) -> float:
        if self.starting_equity <= 0:
            return 0.0
        return (self.ending_equity - self.starting_equity) / self.starting_equity


@dataclass
class OpenPosition:
    """Bot-side view of a position, holding the exit levels the broker lacks.

    Trading 212's API has no bracket/OCO order concept exposed, so protective
    stop and target levels are tracked here and enforced by the engine on each
    run.
    """

    symbol: str
    ticker: str
    quantity: float
    entry_price: float
    stop_price: float
    take_profit_price: float
    opened: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    high_water_price: float = 0.0
    # Distance from entry to the *original* stop - one "R". Trailing logic must
    # anchor to this, because the live stop moves and would otherwise collapse
    # the measured risk to zero after the first ratchet.
    initial_risk: float = 0.0
    #: Strategy that opened this position, used to route the exit decision.
    source: str = ""

    def __post_init__(self) -> None:
        if self.high_water_price <= 0:
            self.high_water_price = self.entry_price
        if self.initial_risk <= 0:
            self.initial_risk = max(self.entry_price - self.stop_price, 0.0)


@dataclass
class BotState:
    """Everything the bot needs to remember between invocations."""

    peak_equity: float = 0.0
    consecutive_loss_days: int = 0
    killed: bool = False
    kill_reason: str = ""
    days: dict[str, DayRecord] = field(default_factory=dict)
    positions: dict[str, OpenPosition] = field(default_factory=dict)
    last_run: str = ""

    # ------------------------------------------------------------ persistence

    @classmethod
    def load(cls, state_dir: str | Path) -> "BotState":
        path = Path(state_dir) / STATE_FILE
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log.error("could not read state (%s); starting fresh", exc)
            return cls()
        state = cls(
            peak_equity=float(raw.get("peak_equity", 0.0)),
            consecutive_loss_days=int(raw.get("consecutive_loss_days", 0)),
            killed=bool(raw.get("killed", False)),
            kill_reason=str(raw.get("kill_reason", "")),
            last_run=str(raw.get("last_run", "")),
        )
        state.days = {
            k: DayRecord(**v) for k, v in (raw.get("days") or {}).items()
        }
        state.positions = {
            k: OpenPosition(**v) for k, v in (raw.get("positions") or {}).items()
        }
        return state

    def save(self, state_dir: str | Path) -> None:
        path = Path(state_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.last_run = datetime.now(timezone.utc).isoformat()
        payload = {
            "peak_equity": self.peak_equity,
            "consecutive_loss_days": self.consecutive_loss_days,
            "killed": self.killed,
            "kill_reason": self.kill_reason,
            "last_run": self.last_run,
            "days": {k: asdict(v) for k, v in self.days.items()},
            "positions": {k: asdict(v) for k, v in self.positions.items()},
        }
        tmp = path / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path / STATE_FILE)  # atomic swap

    # ----------------------------------------------------------------- days

    def today(self, equity: float) -> DayRecord:
        """Get or create today's record, seeding it with the opening equity."""
        key = _today()
        if key not in self.days:
            self.days[key] = DayRecord(date=key, starting_equity=equity,
                                       ending_equity=equity)
        return self.days[key]

    def close_day(self, equity: float) -> DayRecord:
        """Finalise today's record and roll the losing-streak counter."""
        rec = self.today(equity)
        rec.ending_equity = equity
        if rec.return_pct < 0:
            self.consecutive_loss_days += 1
        elif rec.return_pct > 0:
            self.consecutive_loss_days = 0
        self.peak_equity = max(self.peak_equity, equity)
        return rec

    def recent_days(self, n: int = 30) -> list[DayRecord]:
        return [self.days[k] for k in sorted(self.days)[-n:]]

    def prune(self, keep_days: int = 365) -> None:
        """Bound the state file so it does not grow without limit."""
        for k in sorted(self.days)[:-keep_days]:
            self.days.pop(k, None)


def log_trade(state_dir: str | Path, record: dict[str, Any]) -> None:
    """Append a trade to the newline-delimited JSON journal."""
    path = Path(state_dir)
    path.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
    try:
        with (path / TRADES_FILE).open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError as exc:
        log.error("failed to write trade journal: %s", exc)


def read_trades(state_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(state_dir) / TRADES_FILE
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
