import numpy as np
import pandas as pd
import pytest

from t212bot.strategy import indicators as ind


@pytest.fixture
def bars(provider):
    return provider.history("TEST", 200)


def test_rsi_is_bounded(bars):
    r = ind.rsi(bars["close"]).dropna()
    assert len(r) > 100
    assert r.between(0, 100).all()


def test_rsi_of_monotonic_rise_is_extreme():
    s = pd.Series(np.arange(1, 60, dtype=float))
    assert ind.rsi(s).iloc[-1] > 95


def test_atr_is_positive(bars):
    a = ind.atr(bars["high"], bars["low"], bars["close"]).dropna()
    assert (a > 0).all()


def test_bollinger_bands_ordered(bars):
    lo, mid, up = ind.bollinger(bars["close"])
    valid = lo.notna()
    assert (lo[valid] <= mid[valid]).all()
    assert (mid[valid] <= up[valid]).all()


def test_donchian_excludes_current_bar(bars):
    """The channel must use only prior bars, or breakouts are unfalsifiable."""
    _, upper = ind.donchian(bars["high"], bars["low"], 20)
    i = 100
    expected = bars["high"].iloc[i - 20:i].max()
    assert np.isclose(upper.iloc[i], expected)


@pytest.mark.parametrize("fn", ["rsi", "atr", "adx"])
def test_no_lookahead(bars, fn):
    """An indicator at bar i must not change when future bars are removed."""
    cut = 120
    if fn == "rsi":
        full = ind.rsi(bars["close"])
        part = ind.rsi(bars["close"].iloc[:cut])
    else:
        f = getattr(ind, fn)
        full = f(bars["high"], bars["low"], bars["close"])
        part = f(bars["high"].iloc[:cut], bars["low"].iloc[:cut], bars["close"].iloc[:cut])
    assert np.isclose(full.iloc[cut - 1], part.iloc[-1], equal_nan=True)


def test_realised_volatility_scales_with_noise():
    idx = pd.bdate_range("2024-01-01", periods=120, tz="UTC")
    rng = np.random.default_rng(0)
    calm = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 120))), index=idx)
    wild = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 120))), index=idx)
    assert ind.realised_volatility(wild).iloc[-1] > ind.realised_volatility(calm).iloc[-1]
