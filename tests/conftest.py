import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t212bot.config import Config, ExecutionConfig, RiskConfig, StrategyConfig
from t212bot.data.base import SyntheticProvider


@pytest.fixture
def universe():
    return ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


@pytest.fixture
def cfg(tmp_path, universe):
    c = Config(
        risk=RiskConfig(),
        strategy=StrategyConfig(universe=universe, lookback_days=300),
        execution=ExecutionConfig(),
        state_dir=str(tmp_path / "state"),
    )
    c.validate()
    return c


@pytest.fixture
def provider():
    return SyntheticProvider(annual_drift=0.15, annual_vol=0.30, seed=11)


@pytest.fixture
def data(provider, universe):
    return {s: provider.history(s, 300) for s in universe}


@pytest.fixture(scope="module")
def bt_cfg(tmp_path_factory):
    """Module-scoped config so backtest fixtures are built once, not per test."""
    c = Config(
        risk=RiskConfig(),
        strategy=StrategyConfig(
            universe=["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], lookback_days=300
        ),
        execution=ExecutionConfig(),
        state_dir=str(tmp_path_factory.mktemp("bt_state")),
    )
    c.validate()
    return c
