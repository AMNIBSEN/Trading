"""Event-driven backtester and daily-target feasibility analysis.

Design choices that keep results honest:

* Signals are computed from bars up to and including day *i*, but orders fill
  at day *i+1*'s open. Deciding and filling on the same close is the single
  most common way backtests invent returns that do not exist.
* Intrabar stop and target checks use the day's low and high. When both are
  touched in one bar the stop is assumed to fill first, which is the
  pessimistic assumption.
* Slippage and commission are charged on every fill.

The same strategy, sizing and risk-limit code paths used in live trading are
used here, so a change to a limit is reflected in both.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .risk.sizing import size_position
from .strategy.base import Side, Signal, Strategy

log = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class BTPosition:
    symbol: str
    quantity: float
    entry_price: float
    stop_price: float
    take_profit_price: float
    entry_date: pd.Timestamp
    initial_risk: float = 0.0
    high_water: float = 0.0
    source: str = ""

    def __post_init__(self) -> None:
        if self.initial_risk <= 0:
            self.initial_risk = max(self.entry_price - self.stop_price, 0.0)
        if self.high_water <= 0:
            self.high_water = self.entry_price


@dataclass
class Trade:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    return_pct: float
    reason: str


@dataclass
class BacktestResult:
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    trades: list[Trade] = field(default_factory=list)
    daily_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    starting_equity: float = 0.0
    target_pct: float = 0.01

    # ------------------------------------------------------------- metrics

    @property
    def ending_equity(self) -> float:
        return float(self.equity_curve.iloc[-1]) if len(self.equity_curve) else 0.0

    @property
    def total_return(self) -> float:
        if self.starting_equity <= 0:
            return 0.0
        return self.ending_equity / self.starting_equity - 1

    @property
    def days(self) -> int:
        return len(self.equity_curve)

    @property
    def cagr(self) -> float:
        if self.days < 2 or self.starting_equity <= 0 or self.ending_equity <= 0:
            return 0.0
        years = self.days / TRADING_DAYS
        return (self.ending_equity / self.starting_equity) ** (1 / years) - 1 if years else 0.0

    @property
    def sharpe(self) -> float:
        r = self.daily_returns.dropna()
        if len(r) < 2 or r.std(ddof=0) == 0:
            return 0.0
        return float(r.mean() / r.std(ddof=0) * np.sqrt(TRADING_DAYS))

    @property
    def sortino(self) -> float:
        r = self.daily_returns.dropna()
        downside = r[r < 0]
        if len(r) < 2 or len(downside) == 0 or downside.std(ddof=0) == 0:
            return 0.0
        return float(r.mean() / downside.std(ddof=0) * np.sqrt(TRADING_DAYS))

    @property
    def max_drawdown(self) -> float:
        if not len(self.equity_curve):
            return 0.0
        curve = self.equity_curve
        return float(((curve - curve.cummax()) / curve.cummax()).min())

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.pnl > 0) / len(self.trades)

    @property
    def profit_factor(self) -> float:
        gains = sum(t.pnl for t in self.trades if t.pnl > 0)
        losses = -sum(t.pnl for t in self.trades if t.pnl < 0)
        if losses == 0:
            return float("inf") if gains > 0 else 0.0
        return gains / losses

    # ------------------------------------------ the question that was asked

    @property
    def days_hitting_target(self) -> float:
        """Fraction of days whose return met or beat the daily target."""
        r = self.daily_returns.dropna()
        if not len(r):
            return 0.0
        return float((r >= self.target_pct).mean())

    @property
    def longest_target_streak(self) -> int:
        r = self.daily_returns.dropna()
        best = cur = 0
        for v in r >= self.target_pct:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best

    def summary(self) -> str:
        r = self.daily_returns.dropna()
        pos_days = float((r > 0).mean()) if len(r) else 0.0
        return "\n".join([
            f"  Period            : {self.days} trading days",
            f"  Starting equity   : {self.starting_equity:,.2f}",
            f"  Ending equity     : {self.ending_equity:,.2f}",
            f"  Total return      : {self.total_return:+.2%}",
            f"  CAGR              : {self.cagr:+.2%}",
            f"  Sharpe / Sortino  : {self.sharpe:.2f} / {self.sortino:.2f}",
            f"  Max drawdown      : {self.max_drawdown:.2%}",
            f"  Trades            : {len(self.trades)}",
            f"  Win rate          : {self.win_rate:.1%}",
            f"  Profit factor     : {self.profit_factor:.2f}",
            f"  Avg daily return  : {r.mean():+.3%}" if len(r) else "  Avg daily return  : n/a",
            f"  Daily volatility  : {r.std(ddof=0):.3%}" if len(r) else "",
            "",
            f"  Days hitting +{self.target_pct:.1%} : {self.days_hitting_target:.1%} "
            f"({int(self.days_hitting_target * len(r))} of {len(r)})",
            f"  Positive days     : {pos_days:.1%}",
            f"  Longest streak of target days : {self.longest_target_streak}",
        ])


class Backtester:
    """Walks a price history forward, trading the configured strategy."""

    def __init__(self, cfg: Config, strategy: Strategy, starting_equity: float = 10_000.0):
        self.cfg = cfg
        self.strategy = strategy
        self.starting_equity = starting_equity

    def run(self, data: dict[str, pd.DataFrame]) -> BacktestResult:
        if not data:
            raise ValueError("no data supplied to backtester")

        cfg = self.cfg
        exec_cfg, risk_cfg = cfg.execution, cfg.risk

        # Common calendar across all instruments.
        index = sorted(set().union(*[set(df.index) for df in data.values()]))
        index = pd.DatetimeIndex(index)
        min_bars = self.strategy.min_bars()
        # Indicators are recomputed each bar, so feeding the whole history back
        # in makes the walk O(n^2). A bounded warmup window keeps it linear;
        # the window is generous enough that EMA-style recursive indicators
        # have fully converged, so values match the unbounded computation.
        warmup = max(min_bars * 3, 250)

        cash = self.starting_equity
        positions: dict[str, BTPosition] = {}
        trades: list[Trade] = []
        equity_points: list[tuple[pd.Timestamp, float]] = []
        pending: list[tuple[str, Signal]] = []

        day_start_equity = self.starting_equity
        current_day = None
        halted_today = False

        for i, ts in enumerate(index):
            # ---------------------------------------------- new day bookkeeping
            day = ts.date()
            if day != current_day:
                current_day = day
                day_start_equity = cash + _mark_value(positions, data, ts, "open")
                halted_today = False

            # ------------------------------------------------- fill pending orders
            for symbol, sig in pending:
                df = data.get(symbol)
                if df is None or ts not in df.index:
                    continue
                fill_px = float(df.loc[ts, "open"]) * (1 + exec_cfg.slippage_pct)
                if fill_px <= 0:
                    continue
                equity = cash + _mark_value(positions, data, ts, "open")
                exposure = _mark_value(positions, data, ts, "open")

                sized = size_position(
                    Signal(sig.symbol, sig.side, sig.strength, fill_px, sig.atr,
                           source=sig.source),
                    equity, cash, exposure, risk_cfg,
                )
                if not sized.valid or len(positions) >= risk_cfg.max_open_positions:
                    continue
                cost = sized.quantity * fill_px + exec_cfg.commission_per_trade
                if cost > cash:
                    continue
                cash -= cost
                positions[symbol] = BTPosition(
                    symbol, sized.quantity, fill_px,
                    sized.stop_price, sized.take_profit_price, ts,
                    source=sig.source,
                )
            pending = []

            # --------------------------------------------------- intrabar exits
            for symbol, pos in list(positions.items()):
                df = data.get(symbol)
                if df is None or ts not in df.index:
                    continue
                bar = df.loc[ts]
                low, high, close = float(bar["low"]), float(bar["high"]), float(bar["close"])

                exit_px, reason = None, ""
                # Pessimistic: if both levels are touched, assume the stop fills.
                if pos.stop_price > 0 and low <= pos.stop_price:
                    exit_px, reason = pos.stop_price, "stop loss"
                elif pos.take_profit_price > 0 and high >= pos.take_profit_price:
                    exit_px, reason = pos.take_profit_price, "take profit"
                else:
                    hist = df.loc[:ts].tail(warmup)
                    checker = getattr(self.strategy, "should_exit", None)
                    if checker and len(hist) >= min_bars:
                        should, why = checker(hist, pos.source)
                        if should:
                            exit_px, reason = close, why

                if exit_px is None:
                    # Trail the stop behind the high water mark.
                    if close > pos.high_water:
                        pos.high_water = close
                        if pos.initial_risk > 0 and close >= pos.entry_price + pos.initial_risk:
                            pos.stop_price = max(pos.stop_price, close - pos.initial_risk)
                    continue

                fill_px = exit_px * (1 - exec_cfg.slippage_pct)
                proceeds = pos.quantity * fill_px - exec_cfg.commission_per_trade
                cash += proceeds
                pnl = (fill_px - pos.entry_price) * pos.quantity
                trades.append(Trade(
                    symbol, pos.entry_date, ts, pos.entry_price, fill_px,
                    pos.quantity, pnl,
                    (fill_px / pos.entry_price - 1) if pos.entry_price else 0.0,
                    reason,
                ))
                positions.pop(symbol, None)

            # ------------------------------------------------------- mark to market
            equity = cash + _mark_value(positions, data, ts, "close")
            equity_points.append((ts, equity))

            # --------------------------------------------------- daily risk gates
            day_change = (equity / day_start_equity - 1) if day_start_equity > 0 else 0.0
            if day_change >= risk_cfg.daily_target_pct or day_change <= -risk_cfg.daily_loss_limit_pct:
                halted_today = True
                # Bank the day: close everything at the close.
                for symbol, pos in list(positions.items()):
                    df = data.get(symbol)
                    if df is None or ts not in df.index:
                        continue
                    fill_px = float(df.loc[ts, "close"]) * (1 - exec_cfg.slippage_pct)
                    cash += pos.quantity * fill_px - exec_cfg.commission_per_trade
                    pnl = (fill_px - pos.entry_price) * pos.quantity
                    trades.append(Trade(
                        symbol, pos.entry_date, ts, pos.entry_price, fill_px,
                        pos.quantity, pnl,
                        (fill_px / pos.entry_price - 1) if pos.entry_price else 0.0,
                        "daily target" if day_change > 0 else "daily loss limit",
                    ))
                    positions.pop(symbol, None)
                equity_points[-1] = (ts, cash)

            # ------------------------------------------------- generate tomorrow's orders
            if halted_today or i + 1 >= len(index):
                continue
            if len(positions) >= risk_cfg.max_open_positions:
                continue

            window = {}
            for symbol, df in data.items():
                if symbol in positions or ts not in df.index:
                    continue
                hist = df.loc[:ts].tail(warmup)
                if len(hist) >= min_bars:
                    window[symbol] = hist
            if not window:
                continue

            for sig in self.strategy.scan(window):
                if sig.side is Side.BUY and len(pending) + len(positions) < risk_cfg.max_open_positions:
                    pending.append((sig.symbol, sig))

        curve = pd.Series(dict(equity_points)).sort_index()
        # Collapse to one equity point per calendar day for daily-return stats.
        daily = curve.groupby(curve.index.date).last()
        daily.index = pd.to_datetime(daily.index)
        returns = daily.pct_change()

        return BacktestResult(
            equity_curve=daily,
            trades=trades,
            daily_returns=returns,
            starting_equity=self.starting_equity,
            target_pct=risk_cfg.daily_target_pct,
        )


def _mark_value(
    positions: dict[str, BTPosition],
    data: dict[str, pd.DataFrame],
    ts: pd.Timestamp,
    field_name: str,
) -> float:
    """Current market value of open positions at ``ts``."""
    total = 0.0
    for symbol, pos in positions.items():
        df = data.get(symbol)
        if df is None:
            continue
        if ts in df.index:
            total += pos.quantity * float(df.loc[ts, field_name])
        else:
            prior = df.loc[:ts]
            if len(prior):
                total += pos.quantity * float(prior["close"].iloc[-1])
    return total


def feasibility_report(result: BacktestResult, target: float = 0.01) -> str:
    """Assess how realistic a fixed daily-gain target is, given the results."""
    r = result.daily_returns.dropna()
    if not len(r):
        return "No daily returns to analyse."

    hit = float((r >= target).mean())
    mean, sd = float(r.mean()), float(r.std(ddof=0))
    # Compounding a fixed daily gain over a year.
    compounded = (1 + target) ** TRADING_DAYS - 1

    lines = [
        "Daily target feasibility",
        "=" * 60,
        f"  Target                        : {target:+.2%} per day",
        f"  Implied annual return         : {compounded:,.0%} (compounded over {TRADING_DAYS} days)",
        "",
        f"  Observed mean daily return    : {mean:+.3%}",
        f"  Observed daily volatility     : {sd:.3%}",
        f"  Days that met the target      : {hit:.1%}",
        f"  Longest consecutive streak    : {result.longest_target_streak} days",
    ]

    if sd > 0:
        # Probability of an individual day clearing the target, assuming
        # returns are roughly normal. Real return distributions have fatter
        # tails, so treat this as an optimistic bound.
        from math import erf, sqrt

        z = (target - mean) / sd
        p = 0.5 * (1 - erf(z / sqrt(2)))
        lines.append(f"  Modelled P(day >= target)     : {p:.1%}")
        if p > 0:
            lines.append(
                f"  Expected consecutive streak   : ~{1 / (1 - p) if p < 1 else float('inf'):.1f} days"
            )

    lines += [
        "",
        "  Reading this: a fixed daily gain requires the target to be met on",
        "  essentially every trading day. A strategy hitting it on a minority",
        "  of days does not compound to the implied annual figure - the losing",
        "  days subtract, and drawdowns compound against you.",
    ]
    return "\n".join(lines)
