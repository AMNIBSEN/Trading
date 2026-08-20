import pytest

from t212bot.config import Config, ExecutionConfig, RiskConfig, StrategyConfig
from t212bot.data.base import SyntheticProvider
from t212bot.data.tickers import TickerMap
from t212bot.engine import TradingEngine
from t212bot.execution.paper import PaperBroker
from t212bot.journal import BotState, OpenPosition, read_trades
from t212bot.strategy.ensemble import build_strategy


def make_engine(cfg, cash=10_000, drift=0.6, seed=3, state=None):
    broker = PaperBroker(cash, cfg.execution)
    provider = SyntheticProvider(annual_drift=drift, annual_vol=0.30, seed=seed)
    return TradingEngine(cfg, broker, provider, build_strategy(cfg.strategy),
                         state=state or BotState(), ticker_map=TickerMap())


@pytest.fixture
def trend_cfg(tmp_path, universe):
    c = Config(
        risk=RiskConfig(),
        strategy=StrategyConfig(universe=universe, lookback_days=300),
        execution=ExecutionConfig(),
        state_dir=str(tmp_path / "state"),
    )
    c.validate()
    return c


def test_run_opens_positions_in_a_trend(trend_cfg):
    eng = make_engine(trend_cfg)
    report = eng.run()
    assert len(report.entries) > 0
    assert eng.state.positions


def test_run_respects_max_positions(trend_cfg):
    trend_cfg.risk.max_open_positions = 2
    eng = make_engine(trend_cfg)
    eng.run()
    assert len(eng.state.positions) <= 2


def test_exposure_never_exceeds_cap(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    snap = eng.broker.snapshot()
    assert snap.invested <= snap.equity * trend_cfg.risk.max_total_exposure_pct + 1


def test_positions_get_stops_and_targets(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    for p in eng.state.positions.values():
        assert 0 < p.stop_price < p.entry_price < p.take_profit_price


def test_state_survives_restart(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    opened = set(eng.state.positions)
    assert BotState.load(trend_cfg.state_path).positions.keys() == opened


def test_trades_are_journalled(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    entries = read_trades(trend_cfg.state_path)
    assert len(entries) == len(eng.state.positions)
    assert all("symbol" in e and "price" in e for e in entries)


def test_kill_switch_blocks_and_flattens(trend_cfg):
    state = BotState()
    state.peak_equity = 100_000  # forces a huge drawdown vs 10k equity
    eng = make_engine(trend_cfg, state=state)
    report = eng.run()
    assert report.halted
    assert not report.entries
    assert eng.state.killed


def test_losing_streak_blocks_new_entries(trend_cfg):
    state = BotState()
    state.consecutive_loss_days = 5
    eng = make_engine(trend_cfg, state=state)
    report = eng.run()
    assert report.halted and not report.entries


def test_daily_target_blocks_entries(trend_cfg):
    """Once the day's gain is banked the bot must stop opening positions."""
    state = BotState()
    eng = make_engine(trend_cfg, state=state)
    # Pretend the day started far below current equity.
    day = eng.state.today(10_000)
    day.starting_equity = 9_000
    report = eng.run()
    assert not report.entries
    assert report.target_hit


def test_reconcile_drops_phantom_positions(trend_cfg):
    state = BotState()
    state.positions["GHOST"] = OpenPosition("GHOST", "GHOST_US_EQ", 5, 100, 95, 110)
    eng = make_engine(trend_cfg, state=state)
    eng.run()
    assert "GHOST" not in eng.state.positions


def test_repeated_runs_do_not_duplicate_positions(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    first = dict(eng.state.positions)
    eng.run()
    for sym in first:
        if sym in eng.state.positions:
            assert eng.state.positions[sym].quantity == first[sym].quantity


def test_no_data_is_handled(trend_cfg):
    trend_cfg.strategy.universe = ["AAA"]
    eng = make_engine(trend_cfg)
    eng.provider = type("Empty", (), {"batch_history": lambda *a, **k: {}})()
    report = eng.run()
    assert not report.entries and report.notes


def test_close_day_rolls_streak(trend_cfg):
    eng = make_engine(trend_cfg)
    eng.run()
    eng.state.today(0).starting_equity = 1_000_000  # force a losing day
    eng.close_day()
    assert eng.state.consecutive_loss_days == 1
