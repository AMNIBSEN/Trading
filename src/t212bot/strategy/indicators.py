"""Technical indicators, implemented on pandas Series.

All functions return a Series aligned to the input index, with leading NaNs
where there is insufficient history. Nothing here looks ahead: every value at
index *i* uses only data up to and including *i*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    # All-gain windows have zero average loss -> RSI 100.
    return out.where(avg_loss != 0, 100.0).where(avg_gain != 0, out.fillna(50.0))


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def bollinger(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (lower, middle, upper) bands."""
    mid = sma(series, period)
    sd = series.rolling(window=period, min_periods=period).std(ddof=0)
    return mid - num_std * sd, mid, mid + num_std * sd


def percent_b(series: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.Series:
    """Position within the Bollinger band: 0 at the lower band, 1 at the upper."""
    lower, _, upper = bollinger(series, period, num_std)
    width = (upper - lower).replace(0, np.nan)
    return ((series - lower) / width).clip(-1, 2)


def realised_volatility(close: pd.Series, period: int = 20) -> pd.Series:
    """Annualised volatility of daily log returns."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=period, min_periods=period).std(ddof=0) * np.sqrt(252)


def donchian(high: pd.Series, low: pd.Series, window: int = 20) -> tuple[pd.Series, pd.Series]:
    """Rolling channel of prior highs/lows, excluding the current bar."""
    upper = high.rolling(window=window, min_periods=window).max().shift(1)
    lower = low.rolling(window=window, min_periods=window).min().shift(1)
    return lower, upper


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average Directional Index - trend strength, 0-100."""
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)

    tr = true_range(high, low, close)
    atr_ = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    denom = atr_.replace(0, np.nan)

    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / denom
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / denom

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
