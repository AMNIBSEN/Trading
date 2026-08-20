import pytest

from t212bot.config import Config, ConfigError, ExecutionConfig, RiskConfig, StrategyConfig


def test_defaults_are_safe():
    """A bare config must never be able to trade real money."""
    c = Config()
    c.validate()
    assert c.execution.mode == "paper"
    assert c.execution.environment == "demo"
    assert c.execution.confirm_live_trading is False


def test_live_requires_explicit_confirmation():
    with pytest.raises(ConfigError, match="confirm_live_trading"):
        ExecutionConfig(mode="live").validate()


def test_live_with_confirmation_is_allowed():
    ExecutionConfig(mode="live", confirm_live_trading=True).validate()


@pytest.mark.parametrize("field,value", [
    ("daily_target_pct", 0),
    ("daily_target_pct", 1.5),
    ("risk_per_trade_pct", 0.5),
    ("max_open_positions", 0),
    ("stop_loss_atr_mult", -1),
])
def test_rejects_out_of_range_risk(field, value):
    with pytest.raises(ConfigError):
        RiskConfig(**{field: value}).validate()


def test_position_cap_cannot_exceed_total_exposure():
    with pytest.raises(ConfigError, match="max_position_pct"):
        RiskConfig(max_position_pct=0.9, max_total_exposure_pct=0.5).validate()


def test_rejects_empty_universe():
    with pytest.raises(ConfigError):
        StrategyConfig(universe=[]).validate()


def test_rejects_inverted_moving_averages():
    with pytest.raises(ConfigError):
        StrategyConfig(fast_ma=50, slow_ma=10).validate()


def test_secrets_never_serialised():
    c = Config()
    c.api_key = "super-secret"
    assert "api_key" not in c.to_dict()


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("T212_API_KEY", "abc123")
    monkeypatch.setenv("T212_ENVIRONMENT", "demo")
    c = Config.load(None)
    assert c.api_key == "abc123"
