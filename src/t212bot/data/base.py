"""Market data abstractions.

The Trading 212 API has no candle/quote endpoint, so every price series used
for signal generation comes from a provider defined here. Implementations must
return a DataFrame indexed by timestamp with columns
``open, high, low, close, volume``.
"""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataError(RuntimeError):
    """Raised when price data is missing, malformed, or too short to use."""


class MarketDataProvider(ABC):
    """Source of OHLCV bars for a set of symbols."""

    @abstractmethod
    def history(self, symbol: str, days: int, interval: str = "1d") -> pd.DataFrame:
        """Return OHLCV bars for one symbol, oldest first."""

    def batch_history(
        self, symbols: list[str], days: int, interval: str = "1d"
    ) -> dict[str, pd.DataFrame]:
        """Fetch several symbols. Providers may override for efficiency."""
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                df = self.history(sym, days, interval)
                if not df.empty:
                    out[sym] = df
            except DataError:
                continue
        return out

    def latest_price(self, symbol: str) -> float:
        """Most recent close. Providers with a quote feed should override."""
        df = self.history(symbol, days=5, interval="1d")
        if df.empty:
            raise DataError(f"no price data for {symbol}")
        return float(df["close"].iloc[-1])


def validate_frame(df: pd.DataFrame, symbol: str, min_rows: int = 2) -> pd.DataFrame:
    """Normalise and sanity-check an OHLCV frame."""
    if df is None or df.empty:
        raise DataError(f"empty price data for {symbol}")

    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"{symbol} missing columns: {missing}")

    df = df[REQUIRED_COLUMNS]
    df = df.apply(pd.to_numeric, errors="coerce")
    # Drop bars with no usable price; volume may legitimately be zero.
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]

    if len(df) < min_rows:
        raise DataError(f"{symbol}: only {len(df)} valid bars, need {min_rows}")

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df = df[df.index.notna()]

    return df.sort_index()


class SyntheticProvider(MarketDataProvider):
    """Deterministic random-walk data for tests and offline demos.

    Generates a geometric Brownian motion per symbol seeded from the symbol
    name, so runs are reproducible without network access.
    """

    def __init__(
        self,
        *,
        seed: int = 7,
        annual_drift: float = 0.08,
        annual_vol: float = 0.30,
        start_price: float = 100.0,
    ) -> None:
        self.seed = seed
        self.annual_drift = annual_drift
        self.annual_vol = annual_vol
        self.start_price = start_price

    def history(self, symbol: str, days: int, interval: str = "1d") -> pd.DataFrame:
        n = max(days, 3)
        # crc32 (not hash()) so seeding is stable across processes.
        rng = np.random.default_rng(self.seed + zlib.crc32(symbol.encode()) % 100_000)
        dt = 1 / 252
        mu, sigma = self.annual_drift, self.annual_vol
        shocks = rng.normal(
            (mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), size=n
        )
        close = self.start_price * np.exp(np.cumsum(shocks))

        # Build plausible OHLC around each close.
        intraday = np.abs(rng.normal(0, sigma * np.sqrt(dt) * 0.6, size=n))
        open_ = np.concatenate([[self.start_price], close[:-1]])
        high = np.maximum(open_, close) * (1 + intraday)
        low = np.minimum(open_, close) * (1 - intraday)
        volume = rng.integers(1_000_000, 10_000_000, size=n)

        idx = pd.bdate_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=n, tz="UTC")
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
