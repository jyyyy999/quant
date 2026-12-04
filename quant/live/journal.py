"""SQLite journal for signals, durable order intents, and individual fills.

Fill cost columns (side sign s = +1 for buys, -1 for sells; positive is always unfavourable):

- expected_price         signal session close (the price the backtest assumes with execution="close")
- slippage               s * (price - expected_price): total deviation from the signal close, in price units.
                         Orders are placed after the close and fill at the next session's open, so this
                         includes the overnight gap; it is not the execution cost on its own.
- slippage_bps           10_000 * slippage / expected_price (total deviation from the signal close)
- reference_open         actual (unadjusted) open of the fill session. NULL until a later run looks it up.
- gap_bps                10_000 * s * (reference_open - expected_price) / expected_price: signal close -> open
- execution_slippage_bps 10_000 * s * (price - reference_open) / expected_price: fill price vs session open

All bps columns share the signal close as denominator, so slippage_bps = gap_bps + execution_slippage_bps
exactly. gap_bps and execution_slippage_bps stay NULL while reference_open is NULL.
With execution="next_open" (portfolio sessions) the backtest fills at reference_open, so execution_slippage_bps
is the cost to compare with the backtest's slippage assumption.

Dividends (paper accounts are not credited, the backtest's adjusted closes include them):

- position_snapshots  account positions after each session's run (held symbols and signal symbols, 0 if flat)
- expected_dividends  per ex-date: qty entitled = snapshot of the latest earlier session plus fills between that
                      session and the ex-date (fills on the ex-date itself are not entitled);
                      expected_amount = qty * amount_per_share (negative for shorts).
"""

from __future__ import annotations

import hashlib
import sqlite3
from decimal import Decimal
from math import isfinite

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
    expected_price REAL NOT NULL, slippage REAL NOT NULL, slippage_bps REAL NOT NULL,
    reference_open REAL, gap_bps REAL, execution_slippage_bps REAL
);
CREATE TABLE IF NOT EXISTS position_snapshots (
    account_id TEXT NOT NULL, session TEXT NOT NULL, symbol TEXT NOT NULL, qty TEXT NOT NULL,
    PRIMARY KEY (account_id, session, symbol)
);
CREATE TABLE IF NOT EXISTS expected_dividends (
    account_id TEXT NOT NULL, symbol TEXT NOT NULL, ex_date TEXT NOT NULL, amount_per_share REAL NOT NULL,
    qty TEXT NOT NULL, expected_amount REAL NOT NULL, snapshot_session TEXT NOT NULL, recorded_at TEXT NOT NULL,
    PRIMARY KEY (account_id, symbol, ex_date)
);
"""

# Columns added after the first deployment. Older live.db files get them via ALTER TABLE (rows are kept).
FILL_MIGRATIONS = (("reference_open", "REAL"), ("gap_bps", "REAL"), ("execution_slippage_bps", "REAL"))


def side_sign(side: str) -> int:
    return 1 if side == "buy" else -1


def split_slippage(side: str, expected_price: float, reference_open: float, price: float) -> tuple[float, float]:
    """Return (gap_bps, execution_slippage_bps) whose sum is slippage_bps (see the module docstring)."""
    sign = side_sign(side)
    gap = 10_000 * sign * (reference_open - expected_price) / expected_price
    execution = 10_000 * sign * (price - reference_open) / expected_price
    return gap, execution


class Journal:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(fills)")}
        with self.db:
            for name, kind in FILL_MIGRATIONS:
                if name not in columns:
                    self.db.execute(f"ALTER TABLE fills ADD COLUMN {name} {kind}")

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
                slippage = (price - expected) * side_sign(order["side"])
                self.db.execute(
                    "INSERT INTO fills (id, client_order_id, filled_at, session, qty, price, expected_price,"
                    " slippage, slippage_bps) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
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

    def fills_missing_reference(self, account_id) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT f.id, f.session, o.symbol FROM fills AS f JOIN orders AS o USING (client_order_id)"
            " WHERE o.account_id = ? AND f.reference_open IS NULL ORDER BY f.session, f.id", (account_id,),
        ).fetchall()

    def record_reference_open(self, fill_id, reference_open) -> None:
        reference_open = float(reference_open)
        if not isfinite(reference_open) or reference_open <= 0:
            raise ValueError(f"Invalid reference open for fill {fill_id}: {reference_open}")
        row = self.db.execute(
            "SELECT f.price, f.expected_price, o.side FROM fills AS f JOIN orders AS o USING (client_order_id)"
            " WHERE f.id = ?", (fill_id,),
        ).fetchone()
        gap, execution = split_slippage(row["side"], row["expected_price"], reference_open, row["price"])
        with self.db:
            self.db.execute(
                "UPDATE fills SET reference_open = ?, gap_bps = ?, execution_slippage_bps = ?"
                " WHERE id = ? AND reference_open IS NULL", (reference_open, gap, execution, fill_id),
            )

    def daily_activity(self, account_id, session) -> tuple[list[dict], list[dict]]:
        orders = self.db.execute(
            "SELECT client_order_id, symbol, side, qty, status, error FROM orders"
            " WHERE account_id = ? AND session = ? ORDER BY rowid", (account_id, session),
        )
        fills = self.db.execute(
            "SELECT o.symbol, o.side, f.filled_at, f.qty, f.price, f.expected_price, f.slippage_bps,"
            " f.reference_open, f.gap_bps, f.execution_slippage_bps"
            " FROM fills AS f JOIN orders AS o USING (client_order_id)"
            " WHERE o.account_id = ? AND f.session = ? ORDER BY f.filled_at", (account_id, session),
        )
        return [dict(row) for row in orders], [dict(row) for row in fills]

    def record_positions(self, account_id, session, positions) -> None:
        """Replace the end-of-session position snapshot ({symbol: qty}) for this session."""
        with self.db:
            self.db.execute("DELETE FROM position_snapshots WHERE account_id = ? AND session = ?",
                            (account_id, session))
            self.db.executemany(
                "INSERT INTO position_snapshots (account_id, session, symbol, qty) VALUES (?, ?, ?, ?)",
                [(account_id, session, symbol, str(Decimal(str(qty)))) for symbol, qty in positions.items()],
            )

    def held_since(self, account_id, since) -> set[str]:
        """Symbols with a non-zero snapshot quantity on or after session `since`."""
        rows = self.db.execute(
            "SELECT symbol, qty FROM position_snapshots WHERE account_id = ? AND session >= ?", (account_id, since),
        )
        return {row["symbol"] for row in rows if Decimal(row["qty"]) != 0}

    def entitled_qty(self, account_id, symbol, ex_date) -> tuple[Decimal, str] | None:
        """(quantity held at the ex-date open, snapshot session), or None while it cannot be determined yet.

        Undeterminable: no snapshot before the ex-date, or an order placed between that snapshot and the
        ex-date is not fully reconciled (its fills may still be missing).
        """
        row = self.db.execute(
            "SELECT MAX(session) FROM position_snapshots WHERE account_id = ? AND session < ?", (account_id, ex_date),
        ).fetchone()
        snapshot = row[0]
        if snapshot is None:
            return None
        pending = self.db.execute(
            "SELECT COUNT(*) FROM orders WHERE account_id = ? AND symbol = ? AND session >= ? AND session < ?"
            " AND reconciled = 0", (account_id, symbol, snapshot, ex_date),
        ).fetchone()[0]
        if pending:
            return None
        held = self.db.execute(
            "SELECT qty FROM position_snapshots WHERE account_id = ? AND session = ? AND symbol = ?",
            (account_id, snapshot, symbol),
        ).fetchone()
        qty = Decimal(held["qty"]) if held else Decimal(0)
        fills = self.db.execute(
            "SELECT o.side, f.qty FROM fills AS f JOIN orders AS o USING (client_order_id)"
            " WHERE o.account_id = ? AND o.symbol = ? AND f.session > ? AND f.session < ?",
            (account_id, symbol, snapshot, ex_date),
        )
        qty += sum((side_sign(fill["side"]) * Decimal(fill["qty"]) for fill in fills), Decimal(0))
        return qty, snapshot

    def has_expected_dividend(self, account_id, symbol, ex_date) -> bool:
        return self.db.execute(
            "SELECT 1 FROM expected_dividends WHERE account_id = ? AND symbol = ? AND ex_date = ?",
            (account_id, symbol, ex_date),
        ).fetchone() is not None

    def record_expected_dividend(self, account_id, symbol, ex_date, amount_per_share, qty, snapshot_session,
                                 recorded_at) -> dict | None:
        """Insert one expected dividend (first record wins). Returns the row when it was inserted."""
        amount_per_share = float(amount_per_share)
        if not isfinite(amount_per_share) or amount_per_share <= 0:
            raise ValueError(f"Invalid dividend for {symbol} {ex_date}: {amount_per_share}")
        row = {"symbol": symbol, "ex_date": ex_date, "amount_per_share": amount_per_share, "qty": str(qty),
               "expected_amount": float(Decimal(str(amount_per_share)) * Decimal(qty)),
               "snapshot_session": snapshot_session}
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO expected_dividends (account_id, symbol, ex_date, amount_per_share, qty,"
                " expected_amount, snapshot_session, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(account_id, symbol, ex_date) DO NOTHING",
                (account_id, symbol, ex_date, amount_per_share, row["qty"], row["expected_amount"],
                 snapshot_session, recorded_at),
            ).rowcount
        return row if inserted else None

    def expected_dividends_total(self, account_id) -> float:
        return float(self.db.execute(
            "SELECT COALESCE(SUM(expected_amount), 0) FROM expected_dividends WHERE account_id = ?", (account_id,),
        ).fetchone()[0])
