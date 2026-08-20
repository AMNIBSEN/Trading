"""Trend-following / breakout strategy.

Buys instruments that are in an established uptrend and breaking out of their
recent range on above-average volume. Exits when the trend structure breaks.
"""

from __future__ import annotations

import pandas as pd

from ..config import StrategyConfig
from . import indicators as ind
from .base import Side, Signal, Strategy


class MomentumStrategy(Strategy):
    name = "momentum"

    def __init__(self, cfg: StrategyConfig | None = None) -> None:
        self.cfg = cfg or StrategyConfig()

    def min_bars(self) -> int:
        return max(self.cfg.slow_ma, self.cfg.breakout_window, self.cfg.atr_period) + 10

    def generate(self, symbol: str, df: pd.DataFrame) -> Signal:
        c = self.cfg
        close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]

        fast = ind.ema(close, c.fast_ma)
        slow = ind.ema(close, c.slow_ma)
        atr_s = ind.atr(high, low, close, c.atr_period)
        adx_s = ind.adx(high, low, close, c.atr_period)
        dc_low, dc_high = ind.donchian(high, low, c.breakout_window)
        vol_avg = vol.rolling(20, min_periods=20).mean()
        rvol = ind.realised_volatility(close, 20)

        price = float(close.iloc[-1])
        atr_now = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else 0.0
        vol_now = float(rvol.iloc[-1]) if pd.notna(rvol.iloc[-1]) else 0.0

        if atr_now <= 0:
            return Signal(symbol, Side.FLAT, 0.0, price, 0.0, ["no ATR"], vol_now)

        # Volatility gate: too quiet to reach the target, or too wild to control.
        if not (c.min_volatility <= vol_now <= c.max_volatility):
            return Signal(
                symbol, Side.FLAT, 0.0, price, atr_now,
                [f"volatility {vol_now:.0%} outside band"], vol_now,
                )

        reasons: list[str] = []
        score = 0.0

        # 1. Trend alignment (0.30)
        if pd.notna(fast.iloc[-1]) and pd.notna(slow.iloc[-1]):
            if fast.iloc[-1] > slow.iloc[-1]:
                gap = (fast.iloc[-1] - slow.iloc[-1]) / slow.iloc[-1]
                contribution = min(gap / 0.05, 1.0) * 0.30
                score += contribution
                reasons.append(f"EMA{c.fast_ma}>EMA{c.slow_ma} by {gap:.1%}")
            else:
                # Downtrend: nothing to do in a long-only account.
                return Signal(
                    symbol, Side.FLAT, 0.0, price, atr_now, ["downtrend"], vol_now
                )

        # 2. Breakout of the prior N-day high (0.30)
        if pd.notna(dc_high.iloc[-1]):
            if price > dc_high.iloc[-1]:
                score += 0.30
                reasons.append(f"{c.breakout_window}d breakout")
            else:
                # Near the highs still counts, scaled by proximity.
                proximity = price / float(dc_high.iloc[-1])
                if proximity > 0.97:
                    score += 0.30 * (proximity - 0.97) / 0.03
                    reasons.append(f"{proximity:.1%} of range high")

        # 3. Trend strength via ADX (0.20)
        if pd.notna(adx_s.iloc[-1]):
            adx_now = float(adx_s.iloc[-1])
            if adx_now > 20:
                score += min((adx_now - 20) / 20, 1.0) * 0.20
                reasons.append(f"ADX {adx_now:.0f}")

        # 4. Volume confirmation (0.20)
        if pd.notna(vol_avg.iloc[-1]) and vol_avg.iloc[-1] > 0:
            ratio = float(vol.iloc[-1] / vol_avg.iloc[-1])
            if ratio > 1.0:
                score += min((ratio - 1.0) / 1.0, 1.0) * 0.20
                reasons.append(f"volume {ratio:.1f}x avg")

        side = Side.BUY if score >= c.min_signal_strength else Side.FLAT
        return Signal(symbol, side, score, price, atr_now, reasons, vol_now)

    def should_exit(self, df: pd.DataFrame, source: str | None = None) -> tuple[bool, str]:
        """Trend-break exit check for an existing position."""
        c = self.cfg
        close, high, low = df["close"], df["high"], df["low"]
        fast = ind.ema(close, c.fast_ma)
        slow = ind.ema(close, c.slow_ma)
        dc_low, _ = ind.donchian(high, low, max(c.breakout_window // 2, 5))

        if pd.notna(fast.iloc[-1]) and pd.notna(slow.iloc[-1]):
            if fast.iloc[-1] < slow.iloc[-1]:
                return True, "trend flipped (fast EMA below slow)"
        if pd.notna(dc_low.iloc[-1]) and close.iloc[-1] < dc_low.iloc[-1]:
            return True, "broke below short-term channel"
        return False, ""
