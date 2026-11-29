from __future__ import annotations

import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import create_autospec

import pandas as pd
import pytest

import run
from quant.live import runner
from quant.live.broker import PAPER_URL, AlpacaPaperBroker, BrokerError
from quant.strategies import get_strategy

FRIDAY = datetime(2024, 11, 29, 19, tzinfo=UTC)  # 14:00 ET, after the 13:00 early close
MONDAY = datetime(2024, 12, 2, 22, tzinfo=UTC)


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
    frame = pd.DataFrame({"close": [90, 100, 102, 1]}, index=dates)
    monkeypatch.setattr(runner, "fetch_yfinance", lambda symbol: frame)
    monkeypatch.setattr(runner, "reference_open", lambda symbol, day: None)  # no network in unit tests
    return {"db_path": tmp_path / "live.db", "log_dir": tmp_path / "logs" / "live"}


def execute(broker, paths, now=FRIDAY, **kwargs):
    runner.run_session(get_strategy("sma_cross", fast=1, slow=2), ["SPY"], broker, now=now, **paths, **kwargs)


def rows(paths, query):
    with closing(sqlite3.connect(paths["db_path"])) as db:
        return db.execute(query).fetchall()


def test_dry_run_records_only_signals_and_logs(broker, paths, capsys):
    execute(broker, paths, dry_run=True)
    assert rows(paths, "SELECT symbol, target_weight, expected_price FROM signals") == [("SPY", 1, 100)]
    assert rows(paths, "SELECT * FROM orders") == []
    assert rows(paths, "SELECT * FROM fills") == []
    broker.submit_order.assert_not_called()
    broker.get_account.assert_not_called()
    log = (paths["log_dir"] / "2024-11-29.log").read_text(encoding="utf-8")
    assert log == capsys.readouterr().out
    assert json.loads(log)["dry_run"] is True


@pytest.mark.parametrize("session", [None, {"close": "16:00"}])
def test_closed_session_required(broker, paths, session):
    broker.get_session.return_value = session
    execute(broker, paths)
    assert not paths["db_path"].exists()
    broker.submit_order.assert_not_called()


def test_missing_current_bar_never_leads_to_order(broker, paths):
    with pytest.raises(ValueError, match="missing completed bar"):
        execute(broker, paths, datetime(2024, 12, 4, 22, tzinfo=UTC))
    broker.submit_order.assert_not_called()


def test_records_position_delta_and_reconciles_individual_fills(broker, paths):
    execute(broker, paths)
    client_id = rows(paths, "SELECT client_order_id FROM orders")[0][0]
    broker.submit_order.assert_called_once_with("SPY", "buy", Decimal("7"), client_id)

    first = {"id": "fill-a", "qty": "3", "price": "102", "transaction_time": "2024-12-02T14:31:00Z"}
    remote = {"id": "broker-id", "status": "partially_filled", "filled_qty": "3"}
    broker.get_order.return_value = remote
    broker.get_fills.return_value = [first]
    broker.get_positions.return_value = [{"symbol": "SPY", "qty": "6"}]
    broker.get_open_orders.return_value = [{"symbol": "SPY"}]
    execute(broker, paths, MONDAY)

    second = {**first, "id": "fill-b", "qty": "4", "price": "101"}
    broker.get_positions.return_value = [{"symbol": "SPY", "qty": "9"}]
    broker.get_open_orders.return_value = []
    broker.get_order.return_value = {**remote, "status": "filled", "filled_qty": "7"}
    broker.get_fills.return_value = [first, second]
    execute(broker, paths, MONDAY)
    assert rows(paths, "SELECT id, qty, expected_price, slippage, slippage_bps FROM fills ORDER BY id") == [
        ("fill-a", "3", 100, 2, 200), ("fill-b", "4", 100, 1, 100),
    ]
    assert rows(paths, "SELECT status, reconciled FROM orders") == [("filled", 1)]
    broker.submit_order.assert_called_once()
    log = (paths["log_dir"] / "2024-12-02.log").read_text(encoding="utf-8").splitlines()
    summary = json.loads(log[-1])
    assert len(summary["fills"]) == 2
    assert summary["positions"] == {"SPY": "9"}
    assert summary["daily_pnl"] == "10"


def test_recovers_lost_acknowledgement_without_duplicate_submit(broker, paths):
    broker.submit_order.side_effect = BrokerError("request failed")
    with pytest.raises(BrokerError, match="daily summary"):
        execute(broker, paths)
    assert rows(paths, "SELECT status, error FROM orders") == [("intent", "request failed")]

    broker.get_order.return_value = {"id": "broker-id", "status": "accepted", "filled_qty": "0"}
    execute(broker, paths)
    assert rows(paths, "SELECT status, error FROM orders") == [("accepted", None)]
    broker.submit_order.assert_called_once()


def test_reconciles_sell_fill_before_checking_current_bar(broker, paths):
    broker.get_positions.return_value = [{"symbol": "SPY", "qty": "12"}]
    execute(broker, paths)
    client_id = rows(paths, "SELECT client_order_id FROM orders")[0][0]
    broker.submit_order.assert_called_once_with("SPY", "sell", Decimal("2"), client_id)

    broker.get_order.return_value = {"id": "broker-id", "status": "filled", "filled_qty": "2"}
    broker.get_fills.return_value = [
        {"id": "sell-fill", "qty": "2", "price": "99", "transaction_time": "2024-12-02T14:31:00Z"},
    ]
    with pytest.raises(ValueError, match="missing completed bar"):
        execute(broker, paths, datetime(2024, 12, 4, 22, tzinfo=UTC))
    assert rows(paths, "SELECT session, expected_price, slippage_bps FROM fills") == [("2024-12-02", 100, 100)]
    broker.submit_order.assert_called_once()


def test_cli_dispatches_to_paper_runner(monkeypatch, broker):
    from quant.live import broker as adapter

    monkeypatch.setattr(adapter, "AlpacaPaperBroker", lambda: broker)
    calls = []
    monkeypatch.setattr(runner, "run_session", lambda *args, **kwargs: calls.append((args, kwargs)))
    run.main(["live", "--strategy", "sma_cross", "--symbols", "SPY", "--dry-run"])
    args, kwargs = calls[0]
    assert args[0].name == "sma_cross"
    assert args[1:] == (["SPY"], broker)
    assert kwargs == {"dry_run": True}


@pytest.mark.parametrize("url", ["https://api.alpaca.markets", PAPER_URL + ".example.com"])
def test_paper_adapter_rejects_nonpaper_urls(monkeypatch, url):
    with pytest.raises(ValueError, match="base URL"):
        AlpacaPaperBroker(url)
    monkeypatch.setenv("APCA_API_BASE_URL", url)
    with pytest.raises(ValueError, match="base URL"):
        AlpacaPaperBroker(PAPER_URL)


def test_paper_adapter_sends_regular_hours_order(monkeypatch):
    monkeypatch.delenv("APCA_API_BASE_URL", raising=False)
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    adapter = AlpacaPaperBroker()

    def capture(request, timeout):
        assert request.full_url == PAPER_URL + "/v2/orders"
        assert request.get_header("Apca-api-key-id") == "test-key"
        assert request.get_method() == "POST"
        assert json.loads(request.data) == {
            "symbol": "SPY", "side": "buy", "qty": "3", "client_order_id": "test-order",
            "type": "market", "time_in_force": "day", "extended_hours": False,
        }
        return io.BytesIO(b'{"status": "accepted"}')

    monkeypatch.setattr(adapter._opener, "open", capture)
    assert adapter.submit_order("SPY", "buy", Decimal("3"), "test-order") == {"status": "accepted"}


@pytest.mark.network
def test_paper_account_api_read_only():
    if not all(os.environ.get(key) for key in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")):
        pytest.skip("Alpaca paper credentials are required")
    assert "equity" in AlpacaPaperBroker().get_account()
