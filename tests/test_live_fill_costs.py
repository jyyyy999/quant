"""라이브 저널의 체결 비용 분리 (신호 종가 → 체결일 시가 갭 / 체결가 vs 시가) 와 live.db 마이그레이션."""

from __future__ import annotations

import io
import json
import math
import sqlite3
import sys
import types
from contextlib import closing
from datetime import UTC, date, datetime
from unittest.mock import create_autospec

import pandas as pd
import pytest

from quant.live import reference, runner
from quant.live.broker import AlpacaPaperBroker
from quant.live.journal import Journal, split_slippage
from quant.strategies import get_strategy

FRIDAY = datetime(2024, 11, 29, 19, tzinfo=UTC)  # 14:00 ET, after the 13:00 early close
MONDAY = datetime(2024, 12, 2, 22, tzinfo=UTC)
TUESDAY = datetime(2024, 12, 3, 22, tzinfo=UTC)

# 컬럼 추가 전(첫 배포) fills 스키마
OLD_SCHEMA = """
CREATE TABLE signals (
    id INTEGER PRIMARY KEY, generated_at TEXT NOT NULL, session TEXT NOT NULL,
    strategy TEXT NOT NULL, symbol TEXT NOT NULL, dry_run INTEGER NOT NULL,
    target_weight REAL NOT NULL, expected_price REAL NOT NULL
);
CREATE TABLE orders (
    client_order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, signal_id INTEGER NOT NULL REFERENCES signals(id),
    session TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, qty TEXT NOT NULL,
    broker_order_id TEXT, status TEXT NOT NULL DEFAULT 'intent', error TEXT,
    reconciled INTEGER NOT NULL DEFAULT 0,
    UNIQUE(account_id, session, symbol)
);
CREATE TABLE fills (
    id TEXT PRIMARY KEY, client_order_id TEXT NOT NULL REFERENCES orders(client_order_id),
    filled_at TEXT NOT NULL, session TEXT NOT NULL, qty TEXT NOT NULL, price REAL NOT NULL,
    expected_price REAL NOT NULL, slippage REAL NOT NULL, slippage_bps REAL NOT NULL
);
INSERT INTO signals VALUES (1, '2024-11-29T14:00:00-05:00', '2024-11-29', 'sma_cross', 'SPY', 0, 1.0, 100.0);
INSERT INTO orders VALUES ('cid', 'paper', 1, '2024-11-29', 'SPY', 'buy', '7', 'broker-id', 'filled', NULL, 1);
INSERT INTO fills VALUES ('old-fill', 'cid', '2024-12-02T14:31:00Z', '2024-12-02', '7', 102.0, 100.0, 2.0, 200.0);
"""


def columns(db, table="fills"):
    return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]


# ---------------------------------------------------------------------------
# 마이그레이션
# ---------------------------------------------------------------------------
def test_migration_adds_columns_and_keeps_existing_rows(tmp_path):
    path = tmp_path / "live.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(OLD_SCHEMA)
        assert "reference_open" not in columns(db)

    for _ in range(2):  # 두 번 열어도 (이미 컬럼이 있으면) 다시 추가하지 않는다
        with closing(sqlite3.connect(path)) as db:
            Journal(db)
            assert columns(db)[-3:] == ["reference_open", "gap_bps", "execution_slippage_bps"]
            assert columns(db).count("reference_open") == 1

    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM fills").fetchall() == [
            ("old-fill", "cid", "2024-12-02T14:31:00Z", "2024-12-02", "7", 102.0, 100.0, 2.0, 200.0,
             None, None, None)]
        assert db.execute("SELECT COUNT(*) FROM orders").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM signals").fetchone() == (1,)


def test_migrated_old_fill_gets_reference_open(tmp_path):
    path = tmp_path / "live.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(OLD_SCHEMA)
    with closing(sqlite3.connect(path)) as db:
        journal = Journal(db)
        assert [row["id"] for row in journal.fills_missing_reference("paper")] == ["old-fill"]
        journal.record_reference_open("old-fill", 101.0)
        row = db.execute("SELECT reference_open, gap_bps, execution_slippage_bps, slippage_bps FROM fills").fetchone()
        assert tuple(row)[:1] == (101.0,)
        assert row["gap_bps"] == pytest.approx(100.0)
        assert row["execution_slippage_bps"] == pytest.approx(100.0)
        assert journal.fills_missing_reference("paper") == []


def test_new_database_has_cost_columns(tmp_path):
    with closing(sqlite3.connect(tmp_path / "new.db")) as db:
        Journal(db)
        assert columns(db)[-3:] == ["reference_open", "gap_bps", "execution_slippage_bps"]


# ---------------------------------------------------------------------------
# 부호와 분해
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("side", "expected", "open_", "price", "gap", "execution"), [
    ("buy", 100.0, 101.0, 102.0, 100.0, 100.0),    # 시가 갭 상승(불리) + 시가보다 비싸게 매수(불리)
    ("buy", 100.0, 99.0, 98.5, -100.0, -50.0),     # 갭 하락(유리) + 시가보다 싸게 매수(유리)
    ("sell", 100.0, 98.0, 99.0, 200.0, -100.0),    # 갭 하락(매도에 불리) + 시가보다 비싸게 매도(유리)
    ("sell", 100.0, 103.0, 102.0, -300.0, 100.0),  # 갭 상승(매도에 유리) + 시가보다 싸게 매도(불리)
])
def test_split_signs_and_sum(side, expected, open_, price, gap, execution):
    g, e = split_slippage(side, expected, open_, price)
    assert g == pytest.approx(gap)
    assert e == pytest.approx(execution)
    sign = 1 if side == "buy" else -1
    total_bps = 10_000 * (price - expected) * sign / expected  # journal.reconcile의 slippage_bps 정의
    assert g + e == pytest.approx(total_bps, abs=1e-9)


# ---------------------------------------------------------------------------
# 러너: 다음 실행의 _sync_pending에서 채우고, 못 구하면 NULL로 두고 재시도
# ---------------------------------------------------------------------------
@pytest.fixture
def broker():
    mock = create_autospec(AlpacaPaperBroker, instance=True)
    mock.get_session.return_value = {"close": "13:00"}
    mock.get_account.return_value = {"id": "paper", "equity": "1000", "last_equity": "990", "cash": "700"}
    mock.get_positions.return_value = [{"symbol": "SPY", "qty": "3"}]
    mock.get_open_orders.return_value = []
    mock.get_order.return_value = None
    mock.submit_order.return_value = {"id": "broker-id", "status": "accepted", "filled_qty": "0"}
    return mock


@pytest.fixture
def paths(tmp_path, monkeypatch):
    dates = pd.to_datetime(["2024-11-27", "2024-11-29", "2024-12-02", "2024-12-03"], utc=True)
    frame = pd.DataFrame({"close": [90, 100, 102, 103]}, index=dates)
    monkeypatch.setattr(runner, "fetch_yfinance", lambda symbol: frame)
    return {"db_path": tmp_path / "live.db", "log_dir": tmp_path / "logs" / "live"}


def execute(broker, paths, now):
    runner.run_session(get_strategy("sma_cross", fast=1, slow=2), ["SPY"], broker, now=now, **paths)


def fill_rows(paths):
    with closing(sqlite3.connect(paths["db_path"])) as db:
        return db.execute("SELECT id, price, expected_price, slippage_bps, reference_open, gap_bps,"
                          " execution_slippage_bps FROM fills ORDER BY id").fetchall()


def test_runner_fills_reference_open_and_retries_when_missing(broker, paths, monkeypatch):
    calls = []
    opens = {"value": None}

    def source(symbol, day):
        calls.append((symbol, day))
        return opens["value"]

    monkeypatch.setattr(runner, "reference_open", source)
    execute(broker, paths, FRIDAY)  # 매수 7주 주문 (신호 종가 100)
    assert calls == []

    broker.get_order.return_value = {"id": "broker-id", "status": "filled", "filled_qty": "7"}
    broker.get_fills.return_value = [
        {"id": "fill-a", "qty": "3", "price": "102", "transaction_time": "2024-12-02T14:31:00Z"},
        {"id": "fill-b", "qty": "4", "price": "100.5", "transaction_time": "2024-12-02T14:31:01Z"},
    ]
    broker.get_positions.return_value = [{"symbol": "SPY", "qty": "10"}]
    execute(broker, paths, MONDAY)  # 체결 기록, 시가를 아직 못 구함 → NULL
    assert calls == [("SPY", date(2024, 12, 2))]  # (종목, 세션)당 한 번만 조회
    assert [row[4:] for row in fill_rows(paths)] == [(None, None, None), (None, None, None)]
    summary = json.loads((paths["log_dir"] / "2024-12-02.log").read_text(encoding="utf-8").splitlines()[-1])
    assert summary["reference_open_missing"] == 2

    opens["value"] = 101.0
    execute(broker, paths, TUESDAY)  # 다음 실행에서 재시도해 채운다
    assert calls[-1] == ("SPY", date(2024, 12, 2))
    rows = fill_rows(paths)
    assert [row[0] for row in rows] == ["fill-a", "fill-b"]
    for _, price, expected, total, ref, gap, execution in rows:
        assert (expected, ref) == (100, 101.0)
        assert gap == pytest.approx(100.0)
        assert execution == pytest.approx(10_000 * (price - 101.0) / 100)
        assert gap + execution == pytest.approx(total)
    assert rows[1][6] == pytest.approx(-50.0)  # 시가보다 싸게 산 체결은 음수(유리)

    n = len(calls)
    execute(broker, paths, TUESDAY)  # 이미 채운 체결은 다시 조회하지 않는다
    assert len(calls) == n


def test_runner_sell_fill_split(broker, paths, monkeypatch):
    monkeypatch.setattr(runner, "reference_open", lambda symbol, day: 98.0)
    broker.get_positions.return_value = [{"symbol": "SPY", "qty": "12"}]
    execute(broker, paths, FRIDAY)  # 매도 2주 (신호 종가 100)
    broker.get_order.return_value = {"id": "broker-id", "status": "filled", "filled_qty": "2"}
    broker.get_fills.return_value = [
        {"id": "sell-fill", "qty": "2", "price": "99", "transaction_time": "2024-12-02T14:31:00Z"},
    ]
    execute(broker, paths, MONDAY)
    (_, _, _, total, ref, gap, execution), = fill_rows(paths)
    assert (total, ref) == (100, 98.0)
    assert gap == pytest.approx(200.0)        # 매도 전 밤사이 하락: 불리(+)
    assert execution == pytest.approx(-100.0)  # 시가보다 비싸게 매도: 유리(-)
    summary = json.loads((paths["log_dir"] / "2024-12-02.log").read_text(encoding="utf-8").splitlines()[-1])
    assert summary["fills"][0]["gap_bps"] == pytest.approx(200.0)
    assert summary["reference_open_missing"] == 0


# ---------------------------------------------------------------------------
# 시가 소스: Alpaca 비수정 일봉 우선, yfinance(auto_adjust=False) 대체
# ---------------------------------------------------------------------------
def test_reference_open_falls_back_and_validates():
    def broken(symbol, day):
        raise OSError("down")

    day = date(2024, 12, 2)
    assert reference.reference_open("SPY", day, [broken, lambda s, d: 101.5]) == 101.5
    assert reference.reference_open("SPY", day, [lambda s, d: 0.0, lambda s, d: math.nan, lambda s, d: 99.0]) == 99.0
    assert reference.reference_open("SPY", day, [broken, lambda s, d: None]) is None
    assert reference.DEFAULT_SOURCES == (reference.alpaca_session_open, reference.yfinance_session_open)


def test_alpaca_daily_bars_request_raw_open(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    client = reference.AlpacaDailyBars()
    seen = {}

    def capture(request, timeout):
        seen["url"] = request.full_url
        seen["key"] = request.get_header("Apca-api-key-id")
        assert request.get_method() == "GET"
        return io.BytesIO(json.dumps({"bars": [{"t": "2024-12-02T05:00:00Z", "o": 602.97, "c": 603.63}],
                                      "symbol": "SPY", "next_page_token": None}).encode())

    monkeypatch.setattr(client._opener, "open", capture)
    assert client.session_open("SPY", date(2024, 12, 2)) == 602.97
    assert seen["url"].startswith(reference.DATA_URL + "/v2/stocks/SPY/bars?")
    assert "adjustment=raw" in seen["url"] and "timeframe=1Day" in seen["url"]
    assert seen["key"] == "test-key"
    assert client.session_open("SPY", date(2024, 12, 3)) is None  # 다른 세션의 봉은 쓰지 않는다


def test_yfinance_open_is_unadjusted(monkeypatch):
    seen = {}

    def download(symbol, **kwargs):
        seen.update(kwargs)
        idx = pd.DatetimeIndex(["2024-12-02"])
        return pd.DataFrame({("Open", "SPY"): [602.97], ("Close", "SPY"): [603.63]}, index=idx)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    assert reference.yfinance_session_open("SPY", date(2024, 12, 2)) == 602.97
    assert seen["auto_adjust"] is False
    assert (seen["start"], seen["end"]) == ("2024-12-02", "2024-12-03")
