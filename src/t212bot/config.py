"""Configuration loading and validation.

Safety-critical defaults live here. In particular ``mode`` defaults to
``paper`` and ``environment`` to ``demo`` so that a misconfigured run cannot
touch real money by accident.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal

import yaml

Mode = Literal["paper", "live"]


class ConfigError(ValueError):
    """Raised when configuration is missing or internally inconsistent."""


@dataclass
class RiskConfig:
    """Risk limits. These are hard stops, not suggestions."""

    # The headline goal: stop trading for the day once this is realised.
    daily_target_pct: float = 0.01
    # Halt trading for the day if equity drops this far from the day's open.
    daily_loss_limit_pct: float = 0.01
    # Fraction of equity risked on a single trade (distance to stop).
    risk_per_trade_pct: float = 0.005
    # Ceiling on any one position as a fraction of equity.
    max_position_pct: float = 0.20
    # Ceiling on total invested capital as a fraction of equity.
    max_total_exposure_pct: float = 0.60
    max_open_positions: int = 5
    # Per-trade protective exits, expressed as multiples of ATR.
    stop_loss_atr_mult: float = 1.5
    take_profit_atr_mult: float = 2.5
    # Absolute floor/ceiling on those exits as a fraction of entry price.
    min_stop_pct: float = 0.005
    max_stop_pct: float = 0.08
    # Consecutive losing days before the bot refuses to trade at all.
    max_consecutive_loss_days: int = 3
    # Cumulative drawdown from peak equity that trips the kill switch.
    max_drawdown_pct: float = 0.10

    def validate(self) -> None:
        if not 0 < self.daily_target_pct <= 1:
            raise ConfigError("daily_target_pct must be in (0, 1]")
        if not 0 < self.daily_loss_limit_pct <= 1:
            raise ConfigError("daily_loss_limit_pct must be in (0, 1]")
        if not 0 < self.risk_per_trade_pct <= 0.1:
            raise ConfigError("risk_per_trade_pct must be in (0, 0.1]")
        if not 0 < self.max_position_pct <= 1:
            raise ConfigError("max_position_pct must be in (0, 1]")
        if not 0 < self.max_total_exposure_pct <= 1:
            raise ConfigError("max_total_exposure_pct must be in (0, 1]")
        if self.max_position_pct > self.max_total_exposure_pct:
            raise ConfigError("max_position_pct cannot exceed max_total_exposure_pct")
        if self.max_open_positions < 1:
            raise ConfigError("max_open_positions must be >= 1")
        if self.stop_loss_atr_mult <= 0 or self.take_profit_atr_mult <= 0:
            raise ConfigError("ATR multiples must be positive")
        if self.min_stop_pct >= self.max_stop_pct:
            raise ConfigError("min_stop_pct must be below max_stop_pct")


@dataclass
class StrategyConfig:
    """Signal generation parameters."""

    name: str = "ensemble"
    # Instruments to consider, as Yahoo Finance symbols.
    universe: list[str] = field(
        default_factory=lambda: [
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META",
            "AMD", "TSLA", "AVGO", "NFLX", "JPM", "V",
        ]
    )
    lookback_days: int = 120
    bar_interval: str = "1d"
    # Momentum parameters.
    fast_ma: int = 10
    slow_ma: int = 30
    breakout_window: int = 20
    # Mean-reversion parameters.
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    atr_period: int = 14
    # Only act on signals at least this strong (0-1).
    min_signal_strength: float = 0.35
    # Skip instruments whose annualised vol is outside this band.
    min_volatility: float = 0.10
    max_volatility: float = 1.50

    def validate(self) -> None:
        if not self.universe:
            raise ConfigError("strategy.universe cannot be empty")
        if self.fast_ma >= self.slow_ma:
            raise ConfigError("fast_ma must be shorter than slow_ma")
        if self.lookback_days < self.slow_ma + self.atr_period:
            raise ConfigError("lookback_days too short for the configured indicators")
        if not 0 <= self.min_signal_strength <= 1:
            raise ConfigError("min_signal_strength must be in [0, 1]")


@dataclass
class ExecutionConfig:
    """How orders reach the market."""

    # 'paper' simulates fills locally; 'live' sends real orders.
    mode: Mode = "paper"
    environment: str = "demo"
    # Extra guard: live orders are refused unless this is explicitly true.
    confirm_live_trading: bool = False
    # Assumed round-trip cost per trade (spread + slippage), as a fraction.
    slippage_pct: float = 0.001
    commission_per_trade: float = 0.0
    # Refuse to trade if the instrument's spread exceeds this.
    max_spread_pct: float = 0.005
    order_type: str = "market"

    def validate(self) -> None:
        if self.mode not in ("paper", "live"):
            raise ConfigError("execution.mode must be 'paper' or 'live'")
        if self.environment not in ("demo", "live"):
            raise ConfigError("execution.environment must be 'demo' or 'live'")
        if self.mode == "live" and not self.confirm_live_trading:
            raise ConfigError(
                "Refusing live mode without execution.confirm_live_trading: true. "
                "This is a deliberate safety gate."
            )


@dataclass
class Config:
    """Top-level configuration object."""

    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    api_key: str = ""
    state_dir: str = "./state"
    log_level: str = "INFO"
    timezone: str = "America/New_York"

    def validate(self) -> None:
        self.risk.validate()
        self.strategy.validate()
        self.execution.validate()
        if self.execution.mode == "live" and not self.api_key:
            raise ConfigError("live mode requires an API key (set T212_API_KEY)")

    @property
    def state_path(self) -> Path:
        p = Path(self.state_dir).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("api_key", None)  # never serialise secrets
        return d

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Load config from YAML, overlaying environment variables."""
        raw: dict[str, Any] = {}
        if path:
            p = Path(path).expanduser()
            if not p.exists():
                raise ConfigError(f"config file not found: {p}")
            raw = yaml.safe_load(p.read_text()) or {}

        cfg = cls(
            risk=RiskConfig(**(raw.get("risk") or {})),
            strategy=StrategyConfig(**(raw.get("strategy") or {})),
            execution=ExecutionConfig(**(raw.get("execution") or {})),
            state_dir=raw.get("state_dir", "./state"),
            log_level=raw.get("log_level", "INFO"),
            timezone=raw.get("timezone", "America/New_York"),
        )

        # Secrets and overrides come from the environment.
        cfg.api_key = os.environ.get("T212_API_KEY", "")
        if env := os.environ.get("T212_ENVIRONMENT"):
            cfg.execution.environment = env
        if mode := os.environ.get("T212_MODE"):
            cfg.execution.mode = mode  # type: ignore[assignment]
        if os.environ.get("T212_CONFIRM_LIVE", "").lower() in ("1", "true", "yes"):
            cfg.execution.confirm_live_trading = True
        if lvl := os.environ.get("T212_LOG_LEVEL"):
            cfg.log_level = lvl

        cfg.validate()
        return cfg
