"""Combines several strategies into one ranked view of the universe.

Members vote on entries independently and their scores are blended by weight.
Two details matter:

* A member returning SELL is treated as *active opposition* that discounts the
  blended score, not as an absolute veto. Momentum and mean reversion
  structurally disagree - a breakout is almost always "overbought" - so a hard
  veto would cancel every trend trade the ensemble ever found.
* Exit opinions are handled separately in :meth:`should_exit`, where any member
  wanting out is enough to close a position.
"""

from __future__ import annotations

import pandas as pd

from ..config import StrategyConfig
from .base import Side, Signal, Strategy
from .meanrev import MeanReversionStrategy
from .momentum import MomentumStrategy

# How much a fully-opposed ensemble is discounted, and how much of the score
# is contingent on members agreeing with each other.
OPPOSITION_PENALTY = 0.30
CONSENSUS_WEIGHT = 0.30


class EnsembleStrategy(Strategy):
    name = "ensemble"

    def __init__(
        self,
        cfg: StrategyConfig | None = None,
        members: list[Strategy] | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.cfg = cfg or StrategyConfig()
        self.members = members or [
            MomentumStrategy(self.cfg),
            MeanReversionStrategy(self.cfg),
        ]
        self.weights = weights or {m.name: 1.0 / len(self.members) for m in self.members}

    def min_bars(self) -> int:
        return max(m.min_bars() for m in self.members)

    def _member_signals(
        self, symbol: str, df: pd.DataFrame
    ) -> list[tuple[Strategy, Signal]]:
        """Evaluate each member, keeping member and signal explicitly paired."""
        pairs: list[tuple[Strategy, Signal]] = []
        for m in self.members:
            if len(df) < m.min_bars():
                continue
            try:
                pairs.append((m, m.evaluate(symbol, df)))
            except (ValueError, KeyError, ZeroDivisionError):
                continue
        return pairs

    def generate(self, symbol: str, df: pd.DataFrame) -> Signal:
        pairs = self._member_signals(symbol, df)
        price = float(df["close"].iloc[-1])

        if not pairs:
            return Signal(symbol, Side.FLAT, 0.0, price, 0.0, ["no member output"])

        atr_now = max((s.atr for _, s in pairs), default=0.0)
        vol_now = max((s.volatility for _, s in pairs), default=0.0)

        total_w = sum(self.weights.get(m.name, 0.0) for m, _ in pairs)
        if total_w <= 0:
            return Signal(symbol, Side.FLAT, 0.0, price, atr_now, ["zero weights"], vol_now)

        buyers = [(m, s) for m, s in pairs if s.side is Side.BUY]
        sellers = [(m, s) for m, s in pairs if s.side is Side.SELL]

        # Nobody wants in. Propagate a SELL so open positions can be closed.
        if not buyers:
            if sellers:
                m, s = max(sellers, key=lambda p: p[1].strength)
                return Signal(
                    symbol, Side.SELL, s.strength, price, atr_now,
                    [f"{m.name}: {r}" for r in s.reasons[:2]], vol_now,
                )
            reasons = [f"{m.name}: {s.reasons[0]}" for m, s in pairs if s.reasons][:2]
            return Signal(symbol, Side.FLAT, 0.0, price, atr_now, reasons, vol_now)

        buy_w = sum(self.weights.get(m.name, 0.0) for m, _ in buyers)
        sell_w = sum(self.weights.get(m.name, 0.0) for m, _ in sellers)

        # Weighted average conviction across the members that actually want in.
        blended = sum(
            self.weights.get(m.name, 0.0) * s.strength for m, s in buyers
        ) / buy_w

        # Scale by how much of the ensemble agrees, then discount active
        # opposition. A unanimous ensemble keeps its full score.
        consensus = buy_w / total_w
        score = blended * ((1 - CONSENSUS_WEIGHT) + CONSENSUS_WEIGHT * consensus)
        score *= 1 - OPPOSITION_PENALTY * (sell_w / total_w)

        reasons: list[str] = []
        for m, s in buyers:
            reasons.extend(f"{m.name}: {r}" for r in s.reasons[:2])
        for m, s in sellers:
            reasons.append(f"opposed by {m.name} ({s.reasons[0] if s.reasons else 'n/a'})")

        # Attribute the entry to the member with the strongest conviction, so
        # the exit decision can later be routed back to that model.
        lead = max(buyers, key=lambda p: p[1].strength)[0]

        side = Side.BUY if score >= self.cfg.min_signal_strength else Side.FLAT
        return Signal(symbol, side, score, price, atr_now, reasons, vol_now,
                      source=lead.name)

    def should_exit(self, df: pd.DataFrame, source: str | None = None) -> tuple[bool, str]:
        """Delegate the exit to the member that opened the position.

        Letting *any* member force an exit does not work here: mean reversion
        calls a position overbought almost as soon as a momentum breakout
        starts working, which closed trend trades on the day they opened and
        turned the whole ensemble into a transaction-cost generator. A position
        is exited on the terms it was entered on.
        """
        if source:
            for m in self.members:
                if m.name == source and len(df) >= m.min_bars():
                    exit_now, why = m.should_exit(df, source)
                    return (True, f"{m.name}: {why}") if exit_now else (False, "")

        # No attribution available (legacy state): require agreement rather
        # than letting a single member force the exit.
        votes = [
            (m.name, m.should_exit(df, source))
            for m in self.members
            if len(df) >= m.min_bars()
        ]
        wanting_out = [(n, why) for n, (ex, why) in votes if ex]
        if votes and len(wanting_out) == len(votes):
            return True, "; ".join(f"{n}: {w}" for n, w in wanting_out)
        return False, ""


def build_strategy(cfg: StrategyConfig) -> Strategy:
    """Factory used by the engine and backtester."""
    name = (cfg.name or "ensemble").lower()
    if name == "momentum":
        return MomentumStrategy(cfg)
    if name in ("meanrev", "mean_reversion"):
        return MeanReversionStrategy(cfg)
    if name == "ensemble":
        return EnsembleStrategy(cfg)
    raise ValueError(f"unknown strategy '{cfg.name}'")
