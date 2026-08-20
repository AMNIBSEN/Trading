"""Mean-reversion strategy.

Buys short-term oversold dips *within* a longer-term uptrend. Restricting to
uptrends matters: buying oversold instruments in a downtrend is the classic way
to catch a falling knife.
"""

from __future__ import annotations

import pandas as pd

from ..config import StrategyConfig
from . import indicators as ind
from .base import Side, Signal, Strategy


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"

    def __init__(self, cfg: StrategyConfig | None = None) -> None:
        self.cfg = cfg or StrategyConfig()

    def min_bars(self) -> int:
        return max(self.cfg.slow_ma, self.cfg.bollinger_period, self.cfg.rsi_period) + 30

    def generate(self, symbol: str, df: pd.DataFrame) -> Signal:
        c = self.cfg
        close, high, low = df["close"], df["high"], df["low"]

        rsi_s = ind.rsi(close, c.rsi_period)
        pb = ind.percent_b(close, c.bollinger_period, c.bollinger_std)
        atr_s = ind.atr(high, low, close, c.atr_period)
        trend = ind.sma(close, 50)
        rvol = ind.realised_volatility(close, 20)

        price = float(close.iloc[-1])
        atr_now = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else 0.0
        vol_now = float(rvol.iloc[-1]) if pd.notna(rvol.iloc[-1]) else 0.0

        if atr_now <= 0 or pd.isna(trend.iloc[-1]):
            return Signal(symbol, Side.FLAT, 0.0, price, atr_now, ["insufficient data"], vol_now)

        if not (c.min_volatility <= vol_now <= c.max_volatility):
            return Signal(
                symbol, Side.FLAT, 0.0, price, atr_now,
                [f"volatility {vol_now:.0%} outside band"], vol_now,
                )

        # Only fade dips inside a broader uptrend.
        if price < float(trend.iloc[-1]):
            return Signal(
                symbol, Side.FLAT, 0.0, price, atr_now, ["below 50d trend"], vol_now
                )

        reasons: list[str] = []
        score = 0.0

        # 1. Oversold RSI (0.45)
        if pd.notna(rsi_s.iloc[-1]):
            r = float(rsi_s.iloc[-1])
            if r < c.rsi_oversold:
                score += min((c.rsi_oversold - r) / 15.0, 1.0) * 0.45
                reasons.append(f"RSI {r:.0f} oversold")
            elif r > c.rsi_overbought:
                # Stretched to the upside: signal an exit, not an entry.
                return Signal(
                    symbol, Side.SELL, min((r - c.rsi_overbought) / 15.0, 1.0),
                    price, atr_now, [f"RSI {r:.0f} overbought"], vol_now,
                )

        # 2. Position in the Bollinger band (0.35)
        if pd.notna(pb.iloc[-1]):
            b = float(pb.iloc[-1])
            if b < 0.2:
                score += min((0.2 - b) / 0.2, 1.0) * 0.35
                reasons.append(f"%B {b:.2f} at lower band")

        # 3. Distance below the short mean, in ATR units (0.20)
        mean20 = ind.sma(close, 20)
        if pd.notna(mean20.iloc[-1]):
            dist = (float(mean20.iloc[-1]) - price) / atr_now
            if dist > 0.5:
                score += min(dist / 2.0, 1.0) * 0.20
                reasons.append(f"{dist:.1f} ATR below 20d mean")

        side = Side.BUY if score >= c.min_signal_strength else Side.FLAT
        return Signal(symbol, side, score, price, atr_now, reasons, vol_now)

    def should_exit(self, df: pd.DataFrame, source: str | None = None) -> tuple[bool, str]:
        """Exit once price has reverted to (or beyond) the mean."""
        c = self.cfg
        close = df["close"]
        rsi_s = ind.rsi(close, c.rsi_period)
        pb = ind.percent_b(close, c.bollinger_period, c.bollinger_std)

        if pd.notna(rsi_s.iloc[-1]) and float(rsi_s.iloc[-1]) > c.rsi_overbought:
            return True, f"RSI {float(rsi_s.iloc[-1]):.0f} overbought"
        if pd.notna(pb.iloc[-1]) and float(pb.iloc[-1]) > 0.8:
            return True, "reached upper band"
        return False, ""
