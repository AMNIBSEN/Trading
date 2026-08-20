"""Yahoo Finance market data provider, with an on-disk bar cache.

Yahoo is free and needs no key, which makes it a reasonable default, but it is
an unofficial source: it rate limits aggressively and occasionally returns
adjusted or back-filled bars. For anything beyond experimentation, swap in a
paid feed by implementing :class:`MarketDataProvider`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from .base import DataError, MarketDataProvider, validate_frame

log = logging.getLogger(__name__)

# yfinance interval -> approximate max lookback Yahoo will serve.
INTERVAL_MAX_DAYS = {
    "1m": 7, "2m": 59, "5m": 59, "15m": 59, "30m": 59,
    "60m": 729, "1h": 729, "1d": 10_000, "1wk": 10_000,
}


class YahooProvider(MarketDataProvider):
    """OHLCV bars from Yahoo Finance via ``yfinance``."""

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = "./state/cache",
        cache_ttl_seconds: float = 900.0,
        request_pause: float = 0.2,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl = cache_ttl_seconds
        self.request_pause = request_pause

    # ---------------------------------------------------------------- cache

    def _cache_file(self, symbol: str, interval: str) -> Path | None:
        if not self.cache_dir:
            return None
        safe = symbol.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe}__{interval}.csv"

    def _read_cache(self, symbol: str, interval: str) -> pd.DataFrame | None:
        f = self._cache_file(symbol, interval)
        if not f or not f.exists():
            return None
        if time.time() - f.stat().st_mtime > self.cache_ttl:
            return None
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            return df if not df.empty else None
        except (OSError, ValueError) as exc:
            log.debug("cache read failed for %s: %s", symbol, exc)
            return None

    def _write_cache(self, symbol: str, interval: str, df: pd.DataFrame) -> None:
        f = self._cache_file(symbol, interval)
        if not f:
            return
        try:
            df.to_csv(f)
        except OSError as exc:
            log.debug("cache write failed for %s: %s", symbol, exc)

    # --------------------------------------------------------------- fetch

    def history(self, symbol: str, days: int, interval: str = "1d") -> pd.DataFrame:
        cached = self._read_cache(symbol, interval)
        if cached is not None and len(cached) >= min(days, 20):
            return validate_frame(cached, symbol)

        capped = min(days, INTERVAL_MAX_DAYS.get(interval, 10_000))
        if capped < days:
            log.debug("%s: lookback capped to %sd for interval %s", symbol, capped, interval)

        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DataError("yfinance is not installed (pip install yfinance)") from exc

        try:
            raw = yf.Ticker(symbol).history(
                period=f"{max(capped, 5)}d",
                interval=interval,
                auto_adjust=True,
                actions=False,
            )
        except Exception as exc:  # yfinance raises assorted network errors
            raise DataError(f"failed to fetch {symbol}: {exc}") from exc
        finally:
            time.sleep(self.request_pause)

        if raw is None or raw.empty:
            raise DataError(f"no data returned for {symbol}")

        df = validate_frame(raw, symbol)
        self._write_cache(symbol, interval, df)
        return df

    def batch_history(
        self, symbols: list[str], days: int, interval: str = "1d"
    ) -> dict[str, pd.DataFrame]:
        """Fetch many symbols in one Yahoo call, falling back per-symbol."""
        fresh = {}
        to_fetch = []
        for sym in symbols:
            cached = self._read_cache(sym, interval)
            if cached is not None and len(cached) >= min(days, 20):
                try:
                    fresh[sym] = validate_frame(cached, sym)
                    continue
                except DataError:
                    pass
            to_fetch.append(sym)

        if not to_fetch:
            return fresh

        try:
            import yfinance as yf

            capped = min(days, INTERVAL_MAX_DAYS.get(interval, 10_000))
            raw = yf.download(
                tickers=to_fetch,
                period=f"{max(capped, 5)}d",
                interval=interval,
                auto_adjust=True,
                actions=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception as exc:
            log.warning("batch download failed (%s); falling back to per-symbol", exc)
            fresh.update(super().batch_history(to_fetch, days, interval))
            return fresh

        for sym in to_fetch:
            try:
                sub = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = validate_frame(sub.dropna(how="all"), sym)
                fresh[sym] = df
                self._write_cache(sym, interval, df)
            except (KeyError, DataError) as exc:
                log.debug("skipping %s: %s", sym, exc)
        return fresh
