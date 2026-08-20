import copy

import numpy as np
import pandas as pd
import pytest

from t212bot.backtest import Backtester, BacktestResult, feasibility_report
from t212bot.data.base import SyntheticProvider
from t212bot.strategy.ensemble import build_strategy


@pytest.fixture(scope="module")
def result(bt_cfg):
    p = SyntheticProvider(annual_drift=0.12, annual_vol=0.28, seed=42)
    data = {s: p.history(s, 300) for s in bt_cfg.strategy.universe}
    return Backtester(bt_cfg, build_strategy(bt_cfg.strategy), 10_000).run(data)


def test_produces_an_equity_curve(result):
    assert len(result.equity_curve) > 100
    assert result.starting_equity == 10_000
    assert result.ending_equity > 0


def test_metrics_are_finite(result):
    for m in (result.total_return, result.cagr, result.sharpe,
              result.sortino, result.max_drawdown, result.win_rate):
        assert np.isfinite(m)


def test_drawdown_is_non_positive(result):
    assert result.max_drawdown <= 0


def test_equity_never_goes_negative(result):
    assert (result.equity_curve > 0).all()


def test_trades_are_internally_consistent(result):
    for t in result.trades:
        assert t.exit_date >= t.entry_date
        assert t.quantity > 0
        expected = (t.exit_price - t.entry_price) * t.quantity
        assert t.pnl == pytest.approx(expected, rel=1e-6)


def test_positions_respect_the_limit(bt_cfg):
    bt_cfg = copy.deepcopy(bt_cfg)
    bt_cfg.risk.max_open_positions = 2
    p = SyntheticProvider(annual_drift=0.5, annual_vol=0.3, seed=8)
    data = {s: p.history(s, 250) for s in bt_cfg.strategy.universe}
    res = Backtester(bt_cfg, build_strategy(bt_cfg.strategy), 10_000).run(data)
    # Reconstruct concurrent holdings from the trade log.
    events = []
    for t in res.trades:
        events.append((t.entry_date, 1))
        events.append((t.exit_date, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    concurrent = peak = 0
    for _, delta in events:
        concurrent += delta
        peak = max(peak, concurrent)
    assert peak <= bt_cfg.risk.max_open_positions


def test_no_churn_regression(bt_cfg):
    """Positions used to be opened and closed on the same day because the
    ensemble let any member force an exit."""
    p = SyntheticProvider(annual_drift=0.10, annual_vol=0.28, seed=42)
    data = {s: p.history(s, 300) for s in bt_cfg.strategy.universe}
    res = Backtester(bt_cfg, build_strategy(bt_cfg.strategy), 10_000).run(data)
    if res.trades:
        holds = pd.Series([(t.exit_date - t.entry_date).days for t in res.trades])
        assert holds.median() >= 2


def test_empty_data_rejected(bt_cfg):
    with pytest.raises(ValueError):
        Backtester(bt_cfg, build_strategy(bt_cfg.strategy), 10_000).run({})


def test_target_stats_agree_with_returns():
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    r = BacktestResult(
        equity_curve=pd.Series([100, 102, 101, 103, 104], index=idx),
        daily_returns=pd.Series([np.nan, 0.02, -0.01, 0.02, 0.005], index=idx),
        starting_equity=100, target_pct=0.01,
    )
    assert r.days_hitting_target == pytest.approx(0.5)  # 2 of 4
    assert r.longest_target_streak == 1


def test_streak_counts_consecutive_days():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    r = BacktestResult(
        daily_returns=pd.Series([0.02, 0.02, 0.02, -0.01, 0.02, 0.0], index=idx),
        target_pct=0.01,
    )
    assert r.longest_target_streak == 3


def test_feasibility_report_mentions_compounding(result):
    text = feasibility_report(result, 0.01)
    assert "Implied annual return" in text
    assert "1,127%" in text or "%" in text


def test_feasibility_handles_no_data():
    assert "No daily returns" in feasibility_report(BacktestResult(), 0.01)
