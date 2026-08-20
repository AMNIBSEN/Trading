"""Mapping between Trading 212 tickers and market-data symbols.

Trading 212 uses composite tickers such as ``AAPL_US_EQ`` or ``VUSA_EQ`` while
data providers use plain exchange symbols (``AAPL``, ``VUSA.L``). Resolution is
done against the live instrument list where possible, with a static fallback so
the mapper still works offline.
"""

from __future__ import annotations

import logging
import re

from ..api.models import Instrument

log = logging.getLogger(__name__)

# Trading 212 market suffix -> Yahoo Finance exchange suffix.
MARKET_SUFFIX = {
    "US": "",       # NASDAQ / NYSE
    "GB": ".L",     # London
    "DE": ".DE",    # Xetra
    "FR": ".PA",    # Euronext Paris
    "NL": ".AS",    # Euronext Amsterdam
    "ES": ".MC",    # Madrid
    "IT": ".MI",    # Milan
    "BE": ".BR",    # Brussels
    "PT": ".LS",    # Lisbon
    "CH": ".SW",    # SIX Swiss
    "AT": ".VI",    # Vienna
    "FI": ".HE",    # Helsinki
    "SE": ".ST",    # Stockholm
    "NO": ".OL",    # Oslo
    "DK": ".CO",    # Copenhagen
    "PL": ".WA",    # Warsaw
    "IE": ".IR",    # Dublin
}

_T212_RE = re.compile(r"^(?P<base>[A-Za-z0-9.\-]+?)(?:_(?P<market>[A-Z]{2}))?_EQ$")


def t212_to_yahoo(ticker: str) -> str:
    """Best-effort conversion of a T212 ticker to a Yahoo symbol."""
    m = _T212_RE.match(ticker)
    if not m:
        return ticker
    base = m.group("base")
    market = m.group("market") or "US"
    # T212 encodes dots in class shares as 'l' (BRK.B -> BRKl); leave those
    # alone rather than guessing wrongly.
    return f"{base}{MARKET_SUFFIX.get(market, '')}"


class TickerMap:
    """Resolves data symbols to tradable Trading 212 tickers."""

    def __init__(self, instruments: dict[str, Instrument] | None = None) -> None:
        self._instruments = instruments or {}
        self._yahoo_to_t212: dict[str, str] = {}
        if instruments:
            self._build(instruments)

    def _build(self, instruments: dict[str, Instrument]) -> None:
        for ticker in instruments:
            y = t212_to_yahoo(ticker)
            # Prefer the shortest matching T212 ticker for a given symbol,
            # which avoids picking up odd secondary listings.
            existing = self._yahoo_to_t212.get(y)
            if existing is None or len(ticker) < len(existing):
                self._yahoo_to_t212[y] = ticker

    def to_t212(self, symbol: str) -> str | None:
        """Yahoo symbol -> tradable T212 ticker, or None if not tradable."""
        if symbol in self._yahoo_to_t212:
            return self._yahoo_to_t212[symbol]
        # Offline fallback: assume a US equity.
        if not self._instruments:
            return f"{symbol}_US_EQ"
        return None

    def to_symbol(self, t212_ticker: str) -> str:
        return t212_to_yahoo(t212_ticker)

    def tradable(self, symbols: list[str]) -> dict[str, str]:
        """Filter a candidate universe down to what the account can trade."""
        out = {}
        for s in symbols:
            t = self.to_t212(s)
            if t:
                out[s] = t
            else:
                log.info("%s is not in the Trading 212 instrument list; skipping", s)
        return out
