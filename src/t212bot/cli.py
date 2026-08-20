"""Command-line interface.

    t212bot validate      check config and credentials
    t212bot status        account and bot state
    t212bot run           execute one trading cycle
    t212bot backtest      historical simulation
    t212bot feasibility   how realistic is the daily target?
    t212bot close-day     finalise the day's record
    t212bot reset         clear stored state
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Config, ConfigError
from .data.base import MarketDataProvider, SyntheticProvider
from .data.tickers import TickerMap
from .execution.broker import Broker
from .execution.paper import PaperBroker
from .journal import BotState, read_trades
from .strategy.ensemble import build_strategy

log = logging.getLogger("t212bot")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _make_provider(cfg: Config, synthetic: bool) -> MarketDataProvider:
    if synthetic:
        log.warning("using SYNTHETIC market data - results are not real")
        return SyntheticProvider()
    from .data.yahoo import YahooProvider

    return YahooProvider(cache_dir=cfg.state_path / "cache")


def _make_broker(cfg: Config, starting_cash: float) -> tuple[Broker, TickerMap]:
    """Build the broker for the configured mode, plus a ticker map."""
    if cfg.execution.mode == "live":
        from .api.client import T212Client
        from .execution.live import LiveBroker

        client = T212Client(cfg.api_key, cfg.execution.environment)  # type: ignore[arg-type]
        broker = LiveBroker(client, cfg.execution)
        try:
            tmap = TickerMap(client.instruments())
        except Exception as exc:  # instrument list is a nice-to-have
            log.warning("could not load instrument list (%s); using fallback mapping", exc)
            tmap = TickerMap()
        return broker, tmap

    broker = PaperBroker(
        starting_cash, cfg.execution, state_file=cfg.state_path / "paper_broker.json"
    )
    return broker, TickerMap()


def _engine(cfg: Config, args: argparse.Namespace):
    from .engine import TradingEngine

    broker, tmap = _make_broker(cfg, args.cash)
    provider = _make_provider(cfg, args.synthetic)
    strategy = build_strategy(cfg.strategy)
    return TradingEngine(cfg, broker, provider, strategy, ticker_map=tmap)


# --------------------------------------------------------------- commands


def cmd_validate(cfg: Config, args: argparse.Namespace) -> int:
    print("Configuration")
    print(f"  mode              : {cfg.execution.mode}")
    print(f"  environment       : {cfg.execution.environment}")
    print(f"  strategy          : {cfg.strategy.name}")
    print(f"  universe          : {len(cfg.strategy.universe)} instruments")
    print(f"  daily target      : {cfg.risk.daily_target_pct:+.2%}")
    print(f"  daily loss limit  : {-cfg.risk.daily_loss_limit_pct:+.2%}")
    print(f"  risk per trade    : {cfg.risk.risk_per_trade_pct:.2%}")
    print(f"  max positions     : {cfg.risk.max_open_positions}")
    print(f"  state directory   : {cfg.state_path}")
    print("  config valid      : yes")

    if not cfg.api_key:
        print("\n  No T212_API_KEY set - live mode unavailable, paper mode fine.")
        return 0

    from .api.client import T212Client

    client = T212Client(cfg.api_key, cfg.execution.environment)  # type: ignore[arg-type]
    print(f"\n  Checking credentials against {client.base_url} ...")
    if client.ping():
        info = client.account_info()
        cash = client.cash()
        print(f"  connected: account {info.id} ({info.currency})")
        print(f"  equity {cash.total:,.2f} | free {cash.free:,.2f} | invested {cash.invested:,.2f}")
        return 0
    print("  could not authenticate - check the key matches the environment")
    return 1


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    state = BotState.load(cfg.state_path)
    broker, _ = _make_broker(cfg, args.cash)
    snap = broker.snapshot()

    print(f"Account ({broker.name}, {cfg.execution.environment})")
    print(f"  equity      : {snap.equity:,.2f} {snap.currency}")
    print(f"  free cash   : {snap.free_cash:,.2f}")
    print(f"  invested    : {snap.invested:,.2f}")

    day = state.today(snap.equity)
    print("\nToday")
    print(f"  start equity: {day.starting_equity:,.2f}")
    print(f"  return      : {day.return_pct:+.2%} (target {cfg.risk.daily_target_pct:+.2%})")
    print(f"  target hit  : {day.target_hit}")
    print(f"  halted      : {day.halted} {day.halt_reason}")

    print("\nBot state")
    print(f"  peak equity : {state.peak_equity:,.2f}")
    print(f"  loss streak : {state.consecutive_loss_days}")
    print(f"  kill switch : {'ACTIVE - ' + state.kill_reason if state.killed else 'off'}")
    print(f"  positions   : {len(state.positions)}")
    for sym, p in state.positions.items():
        print(f"    {sym:8} x{p.quantity:<10.4f} entry {p.entry_price:8.2f} "
              f"stop {p.stop_price:8.2f} target {p.take_profit_price:8.2f} [{p.source}]")

    recent = state.recent_days(10)
    if recent:
        print("\nRecent days")
        for r in recent:
            flag = " target" if r.target_hit else (" halted" if r.halted else "")
            print(f"  {r.date}  {r.return_pct:+7.2%}  trades {r.trades}{flag}")

    trades = read_trades(cfg.state_path)
    print(f"\n  journal entries: {len(trades)}")
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    if args.dry_run and cfg.execution.mode == "live":
        print("--dry-run forces paper mode")
        cfg.execution.mode = "paper"

    engine = _engine(cfg, args)
    if engine.broker.is_live:
        print("!! LIVE TRADING against a real Trading 212 account !!")

    report = engine.run()
    print(report.summary())
    return 0


def cmd_close_day(cfg: Config, args: argparse.Namespace) -> int:
    engine = _engine(cfg, args)
    engine.close_day()
    state = engine.state
    rec = state.recent_days(1)
    if rec:
        r = rec[0]
        print(f"{r.date}: {r.return_pct:+.2%} on {r.trades} trades "
              f"(streak {state.consecutive_loss_days})")
    return 0


def _load_backtest_data(cfg: Config, args: argparse.Namespace):
    provider = _make_provider(cfg, args.synthetic)
    days = args.days
    print(f"Loading {len(cfg.strategy.universe)} instruments, {days} days ...")
    data = provider.batch_history(list(cfg.strategy.universe), days, cfg.strategy.bar_interval)
    if not data:
        print("No market data could be loaded.", file=sys.stderr)
        print("If you have no network access, retry with --synthetic.", file=sys.stderr)
        return None
    print(f"Loaded {len(data)} instruments.\n")
    return data


def cmd_backtest(cfg: Config, args: argparse.Namespace) -> int:
    from .backtest import Backtester, feasibility_report

    data = _load_backtest_data(cfg, args)
    if data is None:
        return 1

    result = Backtester(cfg, build_strategy(cfg.strategy), args.cash).run(data)
    print(f"Backtest: {cfg.strategy.name}")
    print(result.summary())
    print()
    print(feasibility_report(result, cfg.risk.daily_target_pct))

    if args.trades:
        print("\nTrades")
        for t in result.trades[-args.trades:]:
            print(f"  {str(t.entry_date)[:10]} -> {str(t.exit_date)[:10]} {t.symbol:8} "
                  f"{t.return_pct:+7.2%} {t.pnl:+9.2f}  {t.reason}")
    return 0


def cmd_feasibility(cfg: Config, args: argparse.Namespace) -> int:
    from .backtest import Backtester, feasibility_report

    data = _load_backtest_data(cfg, args)
    if data is None:
        return 1
    result = Backtester(cfg, build_strategy(cfg.strategy), args.cash).run(data)
    print(feasibility_report(result, cfg.risk.daily_target_pct))
    return 0


def cmd_reset(cfg: Config, args: argparse.Namespace) -> int:
    if not args.yes:
        print("This deletes stored bot state. Re-run with --yes to confirm.")
        return 1
    removed = []
    for name in ("bot_state.json", "paper_broker.json", "trades.jsonl"):
        f = Path(cfg.state_path) / name
        if f.exists():
            f.unlink()
            removed.append(name)
    print("removed:", ", ".join(removed) if removed else "nothing")
    return 0


# ------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="t212bot",
        description="Automated Trading 212 trading bot with a daily return target.",
    )
    p.add_argument("-c", "--config", help="path to YAML config")
    p.add_argument("--cash", type=float, default=10_000.0,
                   help="starting cash for paper mode / backtests")
    p.add_argument("--synthetic", action="store_true",
                   help="use generated data instead of a live feed (offline testing)")
    p.add_argument("--log-level", default=None)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="check config and credentials").set_defaults(fn=cmd_validate)
    sub.add_parser("status", help="show account and bot state").set_defaults(fn=cmd_status)

    run = sub.add_parser("run", help="execute one trading cycle")
    run.add_argument("--dry-run", action="store_true", help="force paper mode")
    run.set_defaults(fn=cmd_run)

    sub.add_parser("close-day", help="finalise today's record").set_defaults(fn=cmd_close_day)

    bt = sub.add_parser("backtest", help="run a historical simulation")
    bt.add_argument("--days", type=int, default=730)
    bt.add_argument("--trades", type=int, default=0, help="show the last N trades")
    bt.set_defaults(fn=cmd_backtest)

    fe = sub.add_parser("feasibility", help="assess the daily target")
    fe.add_argument("--days", type=int, default=730)
    fe.set_defaults(fn=cmd_feasibility)

    rs = sub.add_parser("reset", help="clear stored state")
    rs.add_argument("--yes", action="store_true")
    rs.set_defaults(fn=cmd_reset)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = Config.load(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _setup_logging(args.log_level or cfg.log_level)

    try:
        return int(args.fn(cfg, args))
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except Exception as exc:  # surface a clean message, log the detail
        log.debug("command failed", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
