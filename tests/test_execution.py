import pytest

from t212bot.api.client import AuthError, T212Client
from t212bot.api.ratelimit import Bucket, RateLimiter
from t212bot.config import ExecutionConfig
from t212bot.execution.paper import PaperBroker


@pytest.fixture
def broker():
    return PaperBroker(10_000, ExecutionConfig(slippage_pct=0.001))


def test_buy_reduces_cash_and_opens_position(broker):
    f = broker.buy("AAA", "AAA_US_EQ", 10, 100)
    assert f.ok
    assert broker.cash < 10_000
    assert broker.positions()["AAA_US_EQ"] == 10


def test_slippage_hurts_in_both_directions(broker):
    buy = broker.buy("AAA", "AAA_US_EQ", 10, 100)
    assert buy.price > 100  # pay up on entry
    sell = broker.sell("AAA", "AAA_US_EQ", 10, 100)
    assert sell.price < 100  # sell into the bid


def test_round_trip_at_flat_price_loses_costs(broker):
    broker.buy("AAA", "AAA_US_EQ", 10, 100)
    broker.mark("AAA_US_EQ", 100)
    broker.sell("AAA", "AAA_US_EQ", 10, 100)
    assert broker.snapshot().equity < 10_000


def test_profitable_round_trip_gains(broker):
    broker.buy("AAA", "AAA_US_EQ", 10, 100)
    broker.sell("AAA", "AAA_US_EQ", 10, 110)
    assert broker.snapshot().equity > 10_000


def test_cannot_overspend(broker):
    assert not broker.buy("AAA", "AAA_US_EQ", 10_000, 100).ok


def test_cannot_sell_what_is_not_held(broker):
    assert not broker.sell("AAA", "AAA_US_EQ", 5, 100).ok


def test_partial_sell_keeps_remainder(broker):
    broker.buy("AAA", "AAA_US_EQ", 10, 100)
    broker.sell("AAA", "AAA_US_EQ", 4, 100)
    assert broker.positions()["AAA_US_EQ"] == pytest.approx(6)


def test_sell_is_clamped_to_holding(broker):
    broker.buy("AAA", "AAA_US_EQ", 10, 100)
    f = broker.sell("AAA", "AAA_US_EQ", 999, 100)
    assert f.quantity == 10
    assert "AAA_US_EQ" not in broker.positions()


def test_equity_tracks_marks(broker):
    broker.buy("AAA", "AAA_US_EQ", 10, 100)
    broker.mark("AAA_US_EQ", 150)
    assert broker.snapshot().equity > 10_000


def test_state_persists(tmp_path):
    f = tmp_path / "paper.json"
    b1 = PaperBroker(10_000, ExecutionConfig(), state_file=f)
    b1.buy("AAA", "AAA_US_EQ", 5, 100)
    b2 = PaperBroker(10_000, ExecutionConfig(), state_file=f)
    assert b2.positions()["AAA_US_EQ"] == 5
    assert b2.cash == pytest.approx(b1.cash)


# ------------------------------------------------------------ live guards

def test_live_broker_requires_confirmation():
    from t212bot.execution.live import LiveBroker

    with pytest.raises(PermissionError):
        LiveBroker(T212Client("k", "demo"), ExecutionConfig(mode="live"))


def test_live_broker_rejects_paper_mode():
    from t212bot.execution.live import LiveBroker

    with pytest.raises(ValueError):
        LiveBroker(T212Client("k", "demo"), ExecutionConfig(mode="paper"))


def test_client_requires_api_key():
    with pytest.raises(AuthError):
        T212Client("")


def test_client_rejects_unknown_environment():
    with pytest.raises(ValueError):
        T212Client("k", "production")  # type: ignore[arg-type]


# ------------------------------------------------------------ rate limits

def test_bucket_blocks_when_exhausted():
    import time

    b = Bucket(limit=2, window=0.3)
    start = time.monotonic()
    for _ in range(3):
        b.acquire()
    assert time.monotonic() - start >= 0.25


def test_limiter_ignores_unknown_group():
    assert RateLimiter().acquire("not-a-group") == 0.0
