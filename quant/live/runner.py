"""Run one after-close paper session. Schedule the CLI once per trading day.

Two signal sources share the same session flow (sync pending orders → signals → paper orders):

- `run_session`: one strategy over a list of symbols (equal split of the strategy's position).
- `run_portfolio_session`: a portfolio YAML (`quant.portfolio_config`). Target weights are the last row of the
  same `run_portfolio` targets the backtest uses, computed from completed bars up to the signal session, and
  the orders fill at the next session's open — the backtest's execution="next_open".

`as_of` (dry runs only) evaluates a past closed session instead of today. Target weights become share
quantities from account equity at the signal close; `fractional` keeps fractional shares (long targets only).
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from math import isfinite
from pathlib import Path

import pandas as pd

from quant.data import closes_panel, fetch_yfinance
from quant.portfolio_config import PortfolioSpec, leverage_cap, target_weights
from quant.strategies import Strategy

from .broker import AlpacaPaperBroker, BrokerError
from .dividends import dividend_events
from .journal import Journal
from .reference import reference_open

MARKET_TZ = "America/New_York"
SHARE_STEP = Decimal("0.000001")         # fractional share precision
MIN_FRACTIONAL_NOTIONAL = Decimal("1")   # Alpaca rejects fractional orders below $1 notional
DIVIDEND_LOOKBACK_DAYS = 14              # ex-dates re-checked on each run (covers missed runs)


def _completed_frames(symbols, day, warmup):
    frames = {}
    for symbol in symbols:
        frame = fetch_yfinance(symbol)
        # yfinance daily bars are normalized from date labels to UTC midnight.
        dates = frame.index.date
        frame = frame.loc[dates <= day]
        if len(frame) <= warmup or frame.index[-1].date() != day:
            raise ValueError(f"{symbol}: missing completed bar for {day} or insufficient warmup history")
        frames[symbol] = frame
    return frames


def _validated(weights, prices, cap):
    if any(not isfinite(price) or price <= 0 for price in prices.values()):
        raise ValueError("A signal close is invalid")
    if any(not isfinite(weight) for weight in weights.values()):
        raise ValueError("A target weight is invalid")
    if sum(abs(weight) for weight in weights.values()) > cap + 1e-9:
        raise ValueError("Target weights exceed strategy leverage")
    return weights, prices


def _signals(strategy, symbols, day):
    frames = _completed_frames(symbols, day, strategy.warmup_bars)
    if strategy.multi_asset:
        panel = closes_panel(frames)
        weights = strategy.generate(panel).iloc[-1].loc[symbols].to_dict()
    else:
        weights = {symbol: float(strategy.generate(frame).iloc[-1]) / len(symbols)
                   for symbol, frame in frames.items()}
    prices = {symbol: float(frame["close"].iloc[-1]) for symbol, frame in frames.items()}
    return _validated(weights, prices, strategy.max_leverage)


def _portfolio_signals(spec: PortfolioSpec, day):
    """Last-row targets of the backtest computation on bars up to `day` (see quant.portfolio_config)."""
    frames = _completed_frames(spec.symbols, day, 0)
    targets = target_weights(spec, frames)
    if len(targets) <= spec.warmup_bars:
        raise ValueError(f"{spec.name}: insufficient warmup history for {day} ({len(targets)} bars)")
    if targets.index[-1].date() != day:
        raise ValueError(f"{spec.name}: missing completed bar for {day}")
    row = targets.iloc[-1]
    weights = {symbol: float(row[symbol]) for symbol in spec.symbols}
    prices = {symbol: float(frames[symbol]["close"].iloc[-1]) for symbol in spec.symbols}
    return _validated(weights, prices, leverage_cap(spec))


def target_quantity(equity: Decimal, weight: float, price: float, fractional: bool) -> Decimal:
    """Shares for `weight` of `equity` at `price`, truncated toward zero.

    Whole shares unless `fractional`; fractional shares apply to long targets only (Alpaca does not short
    fractional quantities).
    """
    raw = equity * Decimal(str(weight)) / Decimal(str(price))
    if fractional and raw > 0:
        return raw.quantize(SHARE_STEP, rounding=ROUND_DOWN)
    return Decimal(int(raw))


def order_delta(target: Decimal, current: Decimal, price: float) -> Decimal:
    """Order quantity; fractional deltas below Alpaca's $1 minimum notional are skipped."""
    delta = target - current
    if delta != delta.to_integral_value() and abs(delta) * Decimal(str(price)) < MIN_FRACTIONAL_NOTIONAL:
        return Decimal(0)
    return delta


def _sync_order(journal, broker, order, remote):
    journal.reconcile(order, remote, [])
    if Decimal(remote["filled_qty"]) > 0:
        fills = [(fill, pd.Timestamp(fill["transaction_time"]).tz_convert(MARKET_TZ).date().isoformat())
                 for fill in broker.get_fills(remote["id"])]
        journal.reconcile(order, remote, fills)


def _fill_reference_opens(journal, account_id) -> int:
    """Fill reference_open (and the gap / execution split) for fills that still lack it.

    Returns how many fills are still missing it; those stay NULL and are retried on the next run.
    """
    opens = {}
    missing = 0
    for fill in journal.fills_missing_reference(account_id):
        key = (fill["symbol"], fill["session"])
        if key not in opens:
            opens[key] = reference_open(fill["symbol"], date.fromisoformat(fill["session"]))
        if opens[key] is None:
            missing += 1
        else:
            journal.record_reference_open(fill["id"], opens[key])
    return missing


def _sync_pending(journal, broker, account_id, day) -> int:
    for order in journal.pending(account_id):
        remote = broker.get_order(order["client_order_id"])
        if remote is not None:
            _sync_order(journal, broker, order, remote)
        elif order["broker_order_id"] is not None:
            raise BrokerError(f"Previously acknowledged paper order is missing: {order['client_order_id']}")
        elif order["session"] < day:
            journal.expire_intent(order["client_order_id"])
    return _fill_reference_opens(journal, account_id)


def _trade(journal, broker, account, day, weights, prices, signal_ids, fractional=False):
    account_id = account["id"]
    equity = Decimal(account["equity"])
    if not equity.is_finite() or equity <= 0:
        raise BrokerError("Paper account equity must be positive and finite")

    # Read open orders before positions so a fill between snapshots cannot trigger a second order.
    blocked = {item["symbol"] for item in broker.get_open_orders(list(weights))}
    positions = {item["symbol"]: item for item in broker.get_positions()}
    journal.record_positions(account_id, day, {**{symbol: "0" for symbol in weights},
                                               **{symbol: item["qty"] for symbol, item in positions.items()}})
    deltas = {}
    for symbol, weight in weights.items():
        target = target_quantity(equity, weight, prices[symbol], fractional)
        current = Decimal(positions.get(symbol, {}).get("qty", "0"))
        deltas[symbol] = order_delta(target, current, prices[symbol])

    errors = []
    for symbol, delta in sorted(deltas.items(), key=lambda item: item[1]):
        if symbol in blocked:
            continue
        order = journal.order_for_session(account_id, day, symbol)
        if order is None and delta:
            order = journal.reserve_order(account_id, day, symbol, signal_ids[symbol], delta)
        if order is None or order["status"] != "intent":
            continue
        client_id = order["client_order_id"]
        try:
            remote = broker.get_order(client_id)
            if remote is None:
                remote = broker.submit_order(symbol, order["side"], Decimal(order["qty"]), client_id)
        except BrokerError as exc:
            journal.record_error(client_id, exc)
            errors.append(str(exc))
            continue
        _sync_order(journal, broker, order, remote)

    return {
        "skipped_open_orders": sorted(blocked),
        "positions": {symbol: item["qty"] for symbol, item in positions.items()},
        "cash": account["cash"], "equity": account["equity"],
        "daily_pnl": str(equity - Decimal(account["last_equity"])),
        "errors": errors,
    }


def _record_dividends(journal, account_id, day, symbols, recorded_at):
    """Record expected dividends for ex-dates in the lookback window (idempotent per account/symbol/ex-date)."""
    start = day - timedelta(days=DIVIDEND_LOOKBACK_DAYS)
    candidates = sorted(journal.held_since(account_id, start.isoformat()) | set(symbols))
    recorded, undetermined = [], 0
    for symbol in candidates:
        for ex_date, amount in sorted(dividend_events(symbol, start, day).items()):
            ex = ex_date.isoformat()
            if journal.has_expected_dividend(account_id, symbol, ex):
                continue
            entitled = journal.entitled_qty(account_id, symbol, ex)
            if entitled is None:
                undetermined += 1
                continue
            qty, snapshot = entitled
            if qty == 0:
                continue
            row = journal.record_expected_dividend(account_id, symbol, ex, amount, qty, snapshot, recorded_at)
            if row is not None:
                recorded.append(row)
    return {"expected_dividends": recorded, "expected_dividends_undetermined": undetermined,
            "expected_dividends_total": journal.expected_dividends_total(account_id)}


def _resolve_day(broker, timestamp, as_of, dry_run):
    """Signal session date, or None when today's session has not closed (no as_of)."""
    if as_of is None:
        day = timestamp.date()
        session = broker.get_session(day)
        if session is None or timestamp.time() < time.fromisoformat(session["close"]):
            print(f"{day} ET: no closed US equity session today")
            return None
        return day
    if not dry_run:
        raise ValueError("--as-of is only allowed with --dry-run")
    if as_of > timestamp.date():
        raise ValueError(f"--as-of {as_of} is in the future")
    session = broker.get_session(as_of)
    if session is None:
        raise ValueError(f"--as-of {as_of} is not a US equity session")
    if as_of == timestamp.date() and timestamp.time() < time.fromisoformat(session["close"]):
        raise ValueError(f"--as-of {as_of}: the session has not closed yet")
    return as_of


def _run(name, signal_fn, broker, *, dry_run, db_path, log_dir, now, as_of, fractional, track_dividends):
    timestamp = pd.Timestamp(now if now is not None else datetime.now(UTC)).tz_convert(MARKET_TZ)
    day = _resolve_day(broker, timestamp, as_of, dry_run)
    if day is None:
        return
    session_date = day.isoformat()

    summary = {"session": session_date, "timestamp": timestamp.isoformat(), "strategy": name,
               "dry_run": dry_run, "as_of": as_of is not None, "signals": {},
               "orders": [], "fills": [], "positions": None, "daily_pnl": None}
    log_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db:
        journal = Journal(db)
        account = None
        try:
            if not dry_run:
                account = broker.get_account()
                summary["reference_open_missing"] = _sync_pending(journal, broker, account["id"], session_date)
            weights, prices = signal_fn(day)
            ids = journal.record_signals(timestamp.isoformat(), session_date, name, dry_run, weights, prices)
            summary["signals"] = {symbol: {"target_weight": weight, "expected_price": prices[symbol]}
                                  for symbol, weight in weights.items()}
            if account is not None:
                summary.update(_trade(journal, broker, account, session_date, weights, prices, ids, fractional))
                if track_dividends:
                    summary.update(_record_dividends(journal, account["id"], day, list(weights),
                                                     timestamp.isoformat()))
                    summary["equity_with_dividends"] = str(
                        Decimal(account["equity"]) + Decimal(str(summary["expected_dividends_total"])))
        except (RuntimeError, ValueError) as exc:
            summary["errors"] = [str(exc)]
            raise
        finally:
            if account is not None:
                summary["orders"], summary["fills"] = journal.daily_activity(account["id"], session_date)
            line = json.dumps(summary, ensure_ascii=False)
            print(line)
            with (log_dir / f"{day}.log").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
    if summary.get("errors"):
        raise BrokerError("One or more paper orders failed. See the daily summary.")


def run_session(
    strategy: Strategy,
    symbols: list[str],
    broker: AlpacaPaperBroker,
    *,
    dry_run: bool = False,
    db_path: Path = Path("live.db"),
    log_dir: Path = Path("logs/live"),
    now: datetime | None = None,
    as_of: date | None = None,
    fractional: bool = False,
) -> None:
    """Evaluate today's session once it closes, then record and optionally place paper orders."""
    symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
    if not symbols or any(not re.fullmatch(r"[A-Z][A-Z0-9.-]*", symbol) for symbol in symbols):
        raise ValueError("Provide comma-separated US stock or ETF symbols")
    if "stock" not in strategy.markets:
        raise ValueError(f"{strategy.name} does not support US equities")
    _run(strategy.name, lambda day: _signals(strategy, symbols, day), broker, dry_run=dry_run, db_path=db_path,
         log_dir=log_dir, now=now, as_of=as_of, fractional=fractional, track_dividends=False)


def run_portfolio_session(
    spec: PortfolioSpec,
    broker: AlpacaPaperBroker,
    *,
    dry_run: bool = False,
    db_path: Path = Path("live.db"),
    log_dir: Path = Path("logs/live"),
    now: datetime | None = None,
    as_of: date | None = None,
    fractional: bool | None = None,
) -> None:
    """Paper session for a portfolio YAML: backtest targets for the closed session, filled at the next open.

    `fractional=None` uses the YAML's `live.fractional`. Expected dividends are recorded for paper sessions.
    """
    if spec.market != "stock" or any(s.markets and "stock" not in s.markets for s in spec.build_strategies()):
        raise ValueError(f"{spec.name}: live trading supports US equity portfolios only")
    if spec.execution != "next_open":
        raise ValueError(f"{spec.name}: live orders fill at the next session open; set execution: next_open "
                         "so the backtest uses the same fills")
    _run(spec.name, lambda day: _portfolio_signals(spec, day), broker, dry_run=dry_run, db_path=db_path,
         log_dir=log_dir, now=now, as_of=as_of,
         fractional=spec.fractional if fractional is None else fractional, track_dividends=True)
