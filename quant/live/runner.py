"""Run one after-close paper session. Schedule the CLI once per trading day."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime, time
from decimal import Decimal
from math import isfinite
from pathlib import Path

import pandas as pd

from quant.data import closes_panel, fetch_yfinance
from quant.strategies import Strategy

from .broker import AlpacaPaperBroker, BrokerError
from .journal import Journal
from .reference import reference_open

MARKET_TZ = "America/New_York"


def _signals(strategy, symbols, day):
    frames = {}
    for symbol in symbols:
        frame = fetch_yfinance(symbol)
        # yfinance daily bars are normalized from date labels to UTC midnight.
        dates = frame.index.date
        frame = frame.loc[dates <= day]
        if len(frame) <= strategy.warmup_bars or frame.index[-1].date() != day:
            raise ValueError(f"{symbol}: missing completed bar for {day} or insufficient warmup history")
        frames[symbol] = frame

    if strategy.multi_asset:
        panel = closes_panel(frames)
        weights = strategy.generate(panel).iloc[-1].loc[symbols].to_dict()
    else:
        weights = {symbol: float(strategy.generate(frame).iloc[-1]) / len(symbols)
                   for symbol, frame in frames.items()}
    prices = {symbol: float(frame["close"].iloc[-1]) for symbol, frame in frames.items()}
    if any(not isfinite(price) or price <= 0 for price in prices.values()):
        raise ValueError("A signal close is invalid")
    if any(not isfinite(weight) for weight in weights.values()):
        raise ValueError("A target weight is invalid")
    if sum(abs(weight) for weight in weights.values()) > strategy.max_leverage + 1e-9:
        raise ValueError("Target weights exceed strategy leverage")
    return weights, prices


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


def _trade(journal, broker, account, day, weights, prices, signal_ids):
    account_id = account["id"]
    equity = Decimal(account["equity"])
    if not equity.is_finite() or equity <= 0:
        raise BrokerError("Paper account equity must be positive and finite")

    # Read open orders before positions so a fill between snapshots cannot trigger a second order.
    blocked = {item["symbol"] for item in broker.get_open_orders(list(weights))}
    positions = {item["symbol"]: item for item in broker.get_positions()}
    deltas = {}
    for symbol, weight in weights.items():
        target = int(equity * Decimal(str(weight)) / Decimal(str(prices[symbol])))
        current = Decimal(positions.get(symbol, {}).get("qty", "0"))
        deltas[symbol] = Decimal(target) - current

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


def run_session(
    strategy: Strategy,
    symbols: list[str],
    broker: AlpacaPaperBroker,
    *,
    dry_run: bool = False,
    db_path: Path = Path("live.db"),
    log_dir: Path = Path("logs/live"),
    now: datetime | None = None,
) -> None:
    """Evaluate today's session once it closes, then record and optionally place paper orders."""
    symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
    if not symbols or any(not re.fullmatch(r"[A-Z][A-Z0-9.-]*", symbol) for symbol in symbols):
        raise ValueError("Provide comma-separated US stock or ETF symbols")
    if "stock" not in strategy.markets:
        raise ValueError(f"{strategy.name} does not support US equities")
    timestamp = pd.Timestamp(now if now is not None else datetime.now(UTC)).tz_convert(MARKET_TZ)
    day = timestamp.date()
    session_date = day.isoformat()
    session = broker.get_session(day)
    if session is None or timestamp.time() < time.fromisoformat(session["close"]):
        print(f"{day} ET: no closed US equity session today")
        return

    summary = {"session": session_date, "timestamp": timestamp.isoformat(), "strategy": strategy.name,
               "dry_run": dry_run, "signals": {},
               "orders": [], "fills": [], "positions": None, "daily_pnl": None}
    log_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db:
        journal = Journal(db)
        account = None
        try:
            if not dry_run:
                account = broker.get_account()
                summary["reference_open_missing"] = _sync_pending(journal, broker, account["id"], session_date)
            weights, prices = _signals(strategy, symbols, day)
            ids = journal.record_signals(timestamp.isoformat(), session_date, strategy.name, dry_run, weights, prices)
            summary["signals"] = {symbol: {"target_weight": weight, "expected_price": prices[symbol]}
                                  for symbol, weight in weights.items()}
            if account is not None:
                summary.update(_trade(journal, broker, account, session_date, weights, prices, ids))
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
