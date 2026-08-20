# Trading 212 Automated Trading Bot

An automated trading system for Trading 212 that **targets** a configurable
daily return (default 1%), with hard risk limits, a backtester, and paper
trading by default.

---

## Read this before anything else

You asked for at least 1% every day. That specific goal is not achievable, and
it is worth being precise about why rather than burying it.

**1% a day compounds to 1,127% a year.** £1,000 becomes £12,274 after one year
and £1.85 million after three. No fund, trader, or algorithm sustains that.
Renaissance Technologies' Medallion fund — the best track record in the
industry — returned roughly 66% a year gross.

**The daily probability doesn't work either.** For a typical large-cap stock
with 30% annualised volatility, the chance of any single day closing at least
1% up is about 30%. Getting that on 252 consecutive days has probability
around 10⁻¹³¹. Raising volatility makes single days easier and ruin more
likely, not less:

| Annual volatility | Daily σ | P(day ≥ +1%) | P(252 days in a row) |
|---|---|---|---|
| 20% | 1.26% | 22.1% | 4×10⁻¹⁶⁶ |
| 30% | 1.89% | 30.4% | 4×10⁻¹³¹ |
| 50% | 3.15% | 37.9% | 7×10⁻¹⁰⁷ |

**Costs are a real drag.** At 0.1% slippage per side, a round trip costs 0.2%
of notional — 20% of a 1% target before the strategy does anything.

**Guaranteeing a daily gain requires the one thing markets never offer:** a
positive return on demand. On a day when everything you can trade falls, the
only way to be up is to not trade. That is why this bot's daily target is
implemented as a *stopping rule*, not a promise.

### What this bot actually does

It treats 1% as a **target and a stop**, which is a real, defensible trading
discipline:

- **Bank the day when the target is hit.** Once equity is up 1%, it closes
  positions and stops opening new ones. Continuing to trade after hitting
  target is how a good day becomes a bad one.
- **Cut the day when the loss limit is hit.** Down 1%, it flattens and stops.
  Symmetric limits mean one bad day never erases a week.
- **Refuse to trade when conditions are wrong.** No signal, too little
  volatility, a losing streak, or a drawdown breach — it sits out.

Expect it to hit the target on *some* days, miss on many, and lose on others.
Judge it on risk-adjusted return over months, not on any single day.

**Use the demo environment and paper mode until you have evidence.** The
defaults enforce this; live trading requires several deliberate opt-ins.

---

## How it works

```
Market data (Yahoo)            Trading 212 API
       |                              |
       v                              v
  Strategies  --> Signals --> Risk gates --> Sizing --> Broker
  momentum                    daily target   ATR-based  paper / live
  mean reversion              loss limit     risk per
  ensemble                    exposure caps  trade
                              kill switch
                                    |
                                    v
                        Persistent state + trade journal
```

Two constraints from the Trading 212 API shape the design:

1. **There is no price-history endpoint.** The API returns your positions and
   orders, not candles. Signals therefore come from a separate market data
   provider (Yahoo Finance by default, pluggable).
2. **Invest and ISA accounts are long-only.** The API supports no short
   selling, so the bot only buys and sells what it holds. On a falling market
   its correct move is to hold cash.

## Install

```bash
git clone <this repo> && cd Trading
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Configure

```bash
cp config.example.yaml config.yaml
cp .env.example .env      # then edit .env
```

Generate an API key in the Trading 212 app under **Settings → API (Beta)**.
A key belongs to exactly one environment — a demo key will not work against
live, and vice versa.

```bash
export T212_API_KEY=your_key
export T212_ENVIRONMENT=demo
```

## Use

```bash
# Check config and credentials
t212bot -c config.yaml validate

# How realistic is the daily target on your universe?
t212bot -c config.yaml feasibility --days 730

# Backtest before risking anything
t212bot -c config.yaml backtest --days 730 --trades 20

# One trading cycle (paper mode by default)
t212bot -c config.yaml run

# Account and bot state
t212bot -c config.yaml status

# Finalise the day after the close
t212bot -c config.yaml close-day
```

No network access? Every command accepts `--synthetic` to run against
generated data.

## Risk controls

All configured in `config.yaml` under `risk:`.

| Control | Default | Effect |
|---|---|---|
| `daily_target_pct` | 1% | Bank gains and stop trading for the day |
| `daily_loss_limit_pct` | 1% | Flatten and halt for the day |
| `risk_per_trade_pct` | 0.5% | Equity lost if a single trade stops out |
| `max_position_pct` | 20% | Cap on any one position |
| `max_total_exposure_pct` | 60% | Cap on total invested capital |
| `max_open_positions` | 5 | Concurrent position limit |
| `max_consecutive_loss_days` | 3 | Stop and require review |
| `max_drawdown_pct` | 10% | Kill switch, persists across restarts |

Position size is derived from risk, not capital: quantity is set so that
hitting the stop costs `risk_per_trade_pct` of equity, then clamped by the
position, exposure and cash limits.

Stops trail upward once a trade is 1R in profit and never loosen.

## Going live

Live trading is gated behind four separate opt-ins, deliberately:

1. `execution.mode: live` in config
2. `execution.confirm_live_trading: true` in config
3. `T212_ENVIRONMENT=live`
4. An API key generated on the live account

Before any of that: run the backtest, run `feasibility`, then run in demo for
several weeks and compare results against what the backtest predicted. If they
disagree, trust the demo.

## Scheduling

`scripts/crontab.example` runs it on your own machine — the recommended
approach. `.github/workflows/trade.yml` runs it on GitHub Actions and is
disabled by default; note that GitHub's scheduler is best-effort and can be
delayed by several minutes, making it unsuitable for timing-sensitive entries.

## Development

```bash
pytest -q            # 101 tests
pytest --cov=t212bot
```

Project layout:

```
src/t212bot/
  api/          Trading 212 REST client, models, rate limiting
  data/         Market data providers, caching, ticker mapping
  strategy/     Indicators, momentum, mean reversion, ensemble
  risk/         Limits, gates, position sizing
  execution/    Paper and live brokers
  engine.py     The daily trading loop
  backtest.py   Simulation and target feasibility analysis
  journal.py    Persistent state and trade journal
  cli.py        Command-line interface
```

## Design notes

**Backtests are built to be pessimistic.** Signals are computed from bars up to
day *i* but fill at day *i+1*'s open — deciding and filling on the same close
is the most common way a backtest invents returns. When a bar touches both the
stop and the target, the stop is assumed to fill. Slippage and commission are
charged on every fill. Indicators are verified by tests to contain no
lookahead.

**On synthetic random-walk data the strategy is roughly flat minus costs**,
which is the correct result — there are no real patterns in a random walk, so
anything strongly profitable there would indicate a bug.

**Positions are attributed to the strategy that opened them.** An earlier
version let any ensemble member force an exit, so mean reversion called every
momentum breakout "overbought" and closed it the same day. That produced a
median holding period of zero days and turned the system into a
transaction-cost generator. Exits are now routed back to the model that
entered.

## Disclaimer

This is educational software, not financial advice. Automated trading can lose
money faster than manual trading. Trading 212's API is in beta and may change.
Test in demo. Never deploy capital you cannot afford to lose.

## Licence

MIT
