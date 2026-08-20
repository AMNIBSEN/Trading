import pytest

from t212bot.config import RiskConfig
from t212bot.journal import BotState, OpenPosition
from t212bot.risk.limits import RiskManager
from t212bot.risk.sizing import size_position, stop_distance
from t212bot.strategy.base import Side, Signal


@pytest.fixture
def rm():
    state = BotState()
    state.today(10_000)
    return RiskManager(RiskConfig(), state)


def sig(strength=0.8, price=100.0, atr=2.0):
    return Signal("AAA", Side.BUY, strength, price, atr)


# ------------------------------------------------------------------ sizing

def test_risk_per_trade_is_bounded():
    cfg = RiskConfig()
    o = size_position(sig(), 10_000, 10_000, 0, cfg)
    # Loss if stopped out must not exceed the configured risk budget.
    assert o.risk_amount <= 10_000 * cfg.risk_per_trade_pct + 0.01


def test_stronger_signals_get_more_size():
    cfg = RiskConfig()
    weak = size_position(sig(0.1), 10_000, 10_000, 0, cfg)
    strong = size_position(sig(1.0), 10_000, 10_000, 0, cfg)
    assert strong.quantity > weak.quantity


def test_stop_distance_is_clamped():
    cfg = RiskConfig()
    assert stop_distance(sig(atr=0.001), cfg) == pytest.approx(100 * cfg.min_stop_pct)
    assert stop_distance(sig(atr=50), cfg) == pytest.approx(100 * cfg.max_stop_pct)


def test_position_cap_respected():
    cfg = RiskConfig()
    o = size_position(sig(atr=0.01), 10_000, 10_000, 0, cfg)
    assert o.notional <= 10_000 * cfg.max_position_pct + 0.01


def test_cannot_exceed_available_cash():
    o = size_position(sig(), 10_000, 250, 0, RiskConfig())
    assert o.notional <= 250


def test_no_size_when_exposure_full():
    cfg = RiskConfig()
    o = size_position(sig(), 10_000, 10_000, 10_000 * cfg.max_total_exposure_pct, cfg)
    assert not o.valid


def test_zero_price_is_rejected():
    assert not size_position(sig(price=0), 10_000, 10_000, 0, RiskConfig()).valid


# ------------------------------------------------------------------- gates

def test_daily_target_stops_trading(rm):
    v = rm.check_day(10_100)
    assert not v.allowed and v.flatten
    assert "target" in v.reason


def test_daily_loss_limit_halts(rm):
    v = rm.check_day(9_900)
    assert not v.allowed and v.flatten


def test_within_band_allows_trading(rm):
    assert rm.check_day(10_050).allowed
    assert rm.check_day(9_960).allowed


def test_drawdown_trips_kill_switch(rm):
    rm.state.peak_equity = 12_000
    v = rm.check_account(10_000)
    assert not v.allowed
    assert rm.state.killed


def test_kill_switch_persists(rm, tmp_path):
    rm.state.peak_equity = 12_000
    rm.check_account(10_000)
    rm.state.save(tmp_path)
    assert BotState.load(tmp_path).killed


def test_losing_streak_blocks(rm):
    rm.state.consecutive_loss_days = 3
    assert not rm.check_account(10_000).allowed


def test_duplicate_position_blocked(rm):
    rm.state.positions["AAA"] = OpenPosition("AAA", "AAA_US_EQ", 1, 100, 95, 110)
    assert not rm.check_entry("AAA", 500, 10_000, 0, 1).allowed


def test_max_positions_enforced(rm):
    cfg = rm.cfg
    assert not rm.check_entry("ZZZ", 500, 10_000, 0, cfg.max_open_positions).allowed


def test_exposure_ceiling_enforced(rm):
    assert not rm.check_entry("ZZZ", 1_500, 10_000, 5_500, 1).allowed


# ------------------------------------------------------------------- exits

def test_stop_and_target_detected(rm):
    rm.state.positions["AAA"] = OpenPosition("AAA", "AAA_US_EQ", 10, 100, 97, 105)
    assert rm.check_exit("AAA", 96)[0]
    assert rm.check_exit("AAA", 106)[0]
    assert not rm.check_exit("AAA", 100)[0]


def test_trailing_stop_ratchets_and_never_loosens(rm):
    """Regression: the trail used to freeze after one step because risk was
    recomputed from the already-moved stop."""
    rm.state.positions["AAA"] = OpenPosition("AAA", "AAA_US_EQ", 10, 100, 97, 200)
    seen = []
    for px in (103, 104, 106, 110):
        rm.update_trailing_stop("AAA", px)
        seen.append(rm.state.positions["AAA"].stop_price)
    assert seen == sorted(seen) and seen[-1] > seen[0]
    before = rm.state.positions["AAA"].stop_price
    rm.update_trailing_stop("AAA", 105)  # pull back
    assert rm.state.positions["AAA"].stop_price == before
