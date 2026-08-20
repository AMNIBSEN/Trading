import pandas as pd
import pytest

from t212bot.config import StrategyConfig
from t212bot.data.base import SyntheticProvider
from t212bot.strategy.base import Side
from t212bot.strategy.ensemble import EnsembleStrategy, build_strategy
from t212bot.strategy.meanrev import MeanReversionStrategy
from t212bot.strategy.momentum import MomentumStrategy


def test_signal_strength_is_clamped():
    from t212bot.strategy.base import Signal

    assert Signal("A", Side.BUY, 5.0, 10, 1).strength == 1.0
    assert Signal("A", Side.BUY, -3.0, 10, 1).strength == 0.0


def test_momentum_never_buys_a_downtrend():
    """Long-only account: a falling instrument must not produce a BUY."""
    p = SyntheticProvider(annual_drift=-0.8, annual_vol=0.3, seed=5)
    st = MomentumStrategy()
    for sym in ["AAA", "BBB", "CCC", "DDD"]:
        sig = st.generate(sym, p.history(sym, 200))
        assert sig.side is not Side.BUY


def test_momentum_buys_a_strong_uptrend():
    p = SyntheticProvider(annual_drift=0.9, annual_vol=0.30, seed=2)
    st = MomentumStrategy()
    sigs = st.scan({s: p.history(s, 200) for s in ["AAA", "BBB", "CCC", "DDD", "EEE"]})
    assert any(s.side is Side.BUY for s in sigs)


def test_meanrev_refuses_below_long_trend():
    p = SyntheticProvider(annual_drift=-0.6, annual_vol=0.35, seed=9)
    st = MeanReversionStrategy()
    sig = st.generate("AAA", p.history("AAA", 200))
    assert sig.side is not Side.BUY


def test_signals_carry_source_attribution(data):
    st = build_strategy(StrategyConfig(name="ensemble"))
    for sym, df in data.items():
        sig = st.evaluate(sym, df)
        if sig.side is Side.BUY:
            assert sig.source in ("momentum", "mean_reversion")


def test_overbought_does_not_veto_a_breakout():
    """Regression: mean reversion calling a breakout overbought used to
    cancel every momentum entry the ensemble produced."""
    p = SyntheticProvider(annual_drift=0.9, annual_vol=0.30, seed=2)
    cfg = StrategyConfig()
    ens = EnsembleStrategy(cfg)
    found = False
    for sym in ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]:
        df = p.history(sym, 200)
        mo = MomentumStrategy(cfg).generate(sym, df)
        mr = MeanReversionStrategy(cfg).generate(sym, df)
        if mo.side is Side.BUY and mr.side is Side.SELL:
            found = True
            combined = ens.generate(sym, df)
            # Discounted for opposition, but not annihilated by it.
            assert combined.strength > 0
            assert combined.strength < mo.strength
    assert found, "fixture did not produce the conflicting case"


def test_exit_routed_to_originating_strategy():
    """A momentum position must not be closed by mean reversion's rule."""
    p = SyntheticProvider(annual_drift=0.9, annual_vol=0.30, seed=2)
    ens = EnsembleStrategy()
    for sym in ["AAA", "BBB", "CCC", "DDD", "EEE"]:
        df = p.history(sym, 200)
        mr_exit, _ = MeanReversionStrategy().should_exit(df)
        if mr_exit:
            mo_exit, _ = MomentumStrategy().should_exit(df)
            if not mo_exit:
                assert ens.should_exit(df, "momentum") == (False, "")
                assert ens.should_exit(df, "mean_reversion")[0] is True
                return
    pytest.skip("no divergent exit case in fixture")


def test_scan_is_sorted_by_strength(data):
    sigs = build_strategy(StrategyConfig(name="momentum")).scan(data)
    assert sigs == sorted(sigs, key=lambda s: s.strength, reverse=True)


def test_scan_skips_short_histories():
    st = MomentumStrategy()
    p = SyntheticProvider()
    assert st.scan({"AAA": p.history("AAA", 5)}) == []


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        build_strategy(StrategyConfig(name="nope"))
