"""SQLite journal for signals, durable order intents, and individual fills."""

from __future__ import annotations

import hashlib
import sqlite3
from decimal import Decimal

TERMINAL = {"filled", "canceled", "expired", "rejected", "replaced"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY, generated_at TEXT NOT NULL, session TEXT NOT NULL,
    strategy TEXT NOT NULL, symbol TEXT NOT NULL, dry_run INTEGER NOT NULL,
    target_weight REAL NOT NULL, expected_price REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, signal_id INTEGER NOT NULL REFERENCES signals(id),
    session TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, qty TEXT NOT NULL,
    broker_order_id TEXT, status TEXT NOT NULL DEFAULT 'intent', error TEXT,
    reconciled INTEGER NOT NULL DEFAULT 0,
    UNIQUE(account_id, session, symbol)
);
CREATE TABLE IF NOT EXISTS fills (
    id TEXT PRIMARY KEY, client_order_id TEXT NOT NULL REFERENCES orders(client_order_id),
    filled_at TEXT NOT NULL, session TEXT NOT NULL, qty TEXT NOT NULL, price REAL NOT NULL,
    expected_price REAL NOT NULL, slippage REAL NOT NULL, slippage_bps REAL NOT NULL
);
"""


class Journal:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)

    def record_signals(self, timestamp, session, strategy, dry_run, weights, prices) -> dict[str, int]:
        with self.db:
            return {
                symbol: self.db.execute(
                    "INSERT INTO signals"
                    " (generated_at, session, strategy, symbol, dry_run, target_weight, expected_price)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (timestamp, session, strategy, symbol, dry_run, weight, prices[symbol]),
                ).lastrowid
                for symbol, weight in weights.items()
            }

    def reserve_order(self, account_id, session, symbol, signal_id, delta) -> sqlite3.Row:
        identity = f"{account_id}:{session}:{symbol}"
        client_id = "quant-paper-" + hashlib.sha256(identity.encode()).hexdigest()
        side = "buy" if delta > 0 else "sell"
        with self.db:
            self.db.execute(
                "INSERT INTO orders (client_order_id, account_id, session, symbol, signal_id, side, qty)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(account_id, session, symbol) DO NOTHING",
                (client_id, account_id, session, symbol, signal_id, side, str(abs(delta))),
            )
        return self.order_for_session(account_id, session, symbol)

    def order_for_session(self, account_id, session, symbol) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM orders WHERE account_id = ? AND session = ? AND symbol = ?", (account_id, session, symbol),
        ).fetchone()

    def pending(self, account_id) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM orders WHERE account_id = ? AND reconciled = 0", (account_id,),
        ).fetchall()

    def record_error(self, client_id, error) -> None:
        with self.db:
            self.db.execute("UPDATE orders SET error = ? WHERE client_order_id = ? AND status = 'intent'",
                            (str(error), client_id))

    def expire_intent(self, client_id) -> None:
        with self.db:
            self.db.execute(
                "UPDATE orders SET status = 'unconfirmed', reconciled = 1"
                " WHERE client_order_id = ? AND status = 'intent'", (client_id,),
            )

    def reconcile(self, order, remote, fills) -> None:
        client_id = order["client_order_id"]
        expected = self.db.execute(
            "SELECT expected_price FROM signals WHERE id = ?", (order["signal_id"],),
        ).fetchone()[0]
        status = remote["status"]
        with self.db:
            for fill, session in fills:
                price = float(fill["price"])
                slippage = (price - expected) * (1 if order["side"] == "buy" else -1)
                self.db.execute(
                    "INSERT INTO fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                    (fill["id"], client_id, fill["transaction_time"], session, fill["qty"], price,
                     expected, slippage, 10_000 * slippage / expected),
                )
            quantities = self.db.execute("SELECT qty FROM fills WHERE client_order_id = ?", (client_id,))
            recorded = sum(Decimal(row["qty"]) for row in quantities)
            complete = status in TERMINAL and recorded >= Decimal(remote["filled_qty"])
            self.db.execute(
                "UPDATE orders SET broker_order_id = ?, status = ?, error = NULL, reconciled = ?"
                " WHERE client_order_id = ? AND reconciled = 0", (remote["id"], status, complete, client_id),
            )

    def daily_activity(self, account_id, session) -> tuple[list[dict], list[dict]]:
        orders = self.db.execute(
            "SELECT client_order_id, symbol, side, qty, status, error FROM orders"
            " WHERE account_id = ? AND session = ? ORDER BY rowid", (account_id, session),
        )
        fills = self.db.execute(
            "SELECT o.symbol, o.side, f.filled_at, f.qty, f.price, f.expected_price, f.slippage_bps"
            " FROM fills AS f JOIN orders AS o USING (client_order_id)"
            " WHERE o.account_id = ? AND f.session = ? ORDER BY f.filled_at", (account_id, session),
        )
        return [dict(row) for row in orders], [dict(row) for row in fills]
