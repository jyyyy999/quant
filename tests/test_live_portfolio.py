"""포트폴리오 YAML 라이브 러너: 백테스트와 같은 목표 비중, --as-of, 소수점 주식, 배당 예상분 기록, CLI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import create_autospec

import numpy as np
import pandas as pd
import pytest
import yaml

import run
from quant.data import generate_synthetic_universe
from quant.engine import BacktestConfig
from quant.live import runner
from quant.live.broker import AlpacaPaperBroker
from quant.live.journal import Journal
from quant.portfolio import rebalance_flags, run_portfolio
from quant.portfolio_config import load_portfolio_spec, run_spec, target_weights
from quant.strategies import get_strategy

ROOT = Path(__file__).resolve().parents[1]
H1_YAML = ROOT / "research" / "hypotheses" / "h1_etf_trend.yaml"
LATER = datetime(2030, 1, 2, 22, tzinfo=UTC)  # 모든 합성 데이터 이후 시점

SMALL = {
    "name": "small", "market": "stock", "interval": "1d", "universe": ["AAA", "BBB", "CCC"],
    "strategies": [{"name": "ts_momentum",
                    "params": {"lookback": 20, "target_vol": 0.10, "max_leverage": 1.0, "vol_window": 10}}],
    "allocation": "inv_vol", "rebalance": "monthly", "vol_window": 20, "execution": "next_open",
    "max_leverage": 1.0,
    "costs": {"fee_bps": 1.0, "slippage_bps": 2.0, "holding_cost_annual": 0.01, "holding_cost_side": "short"},
}


def write_spec(tmp_path, **changes):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({**SMALL, **changes}), encoding="utf-8")
    return path


def at_close(day: pd.Timestamp) -> datetime:
    return datetime(day.year, day.month, day.day, 22, tzinfo=UTC)  # 17:00/18:00 ET, 장 마감 후


@pytest.fixture
def broker():
    mock = create_autospec(AlpacaPaperBroker, instance=True)
    mock.get_session.return_value = {"close": "16:00"}
    mock.get_account.return_value = {"id": "paper", "equity": "10000", "last_equity": "10000", "cash": "10000"}
    mock.get_positions.return_value = []
    mock.get_open_orders.return_value = []
    mock.get_order.return_value = None
    mock.submit_order.return_value = {"id": "broker-id", "status": "accepted", "filled_qty": "0"}
    return mock


@pytest.fixture
def no_network(monkeypatch):
    monkeypatch.setattr(runner, "reference_open", lambda symbol, day: None)
    dividends = {}
    monkeypatch.setattr(runner, "dividend_events",
                        lambda symbol, start, end: {d: a for d, a in dividends.get(symbol, {}).items()
                                                    if start <= d <= end})
    return dividends


def serve(monkeypatch, frames):
    """fetch_yfinance가 *전체* 기간(신호일 이후 미래 바 포함)을 돌려주게 한다 → 러너의 절단이 검증된다."""
    monkeypatch.setattr(runner, "fetch_yfinance", lambda symbol: frames[symbol])


def signals(db_path, session):
    with closing(sqlite3.connect(db_path)) as db:
        return dict(db.execute("SELECT symbol, target_weight FROM signals WHERE session = ?", (session,)))


def h1_frames(symbols, n_bars=520):
    frames = generate_synthetic_universe(list(symbols), n_bars=n_bars, seed=11)
    for late, skip in (("XLRE", 150), ("XLC", 260)):  # 늦게 상장한 종목 (상장 전 NaN)
        frames[late] = frames[late].iloc[skip:]
    return frames


# ---------------------------------------------------------------------------
# YAML = h1_etf_trend.md §3
# ---------------------------------------------------------------------------
def test_h1_yaml_matches_preregistered_settings():
    spec = load_portfolio_spec(H1_YAML)
    universe = yaml.safe_load((ROOT / "research" / "universes" / "us_etf.yaml").read_text(encoding="utf-8"))
    assert spec.symbols == tuple(universe["symbols"]) and len(spec.symbols) == 21
    assert spec.strategies == (("ts_momentum", {"lookback": 252, "target_vol": 0.10, "max_leverage": 1.0,
                                                "vol_window": 30, "allow_short": False}),)
    assert (spec.allocation, spec.rebalance, spec.vol_window) == ("inv_vol", "monthly", 60)
    assert spec.execution == "next_open" and spec.fractional is False
    assert spec.backtest_config() == BacktestConfig(
        fee_bps=1.0, slippage_bps=2.0, holding_cost_annual=0.01, holding_cost_side="short", max_leverage=1.0,
        periods_per_year=252.0, market="stock", execution="next_open")


@pytest.mark.parametrize("changes, match", [
    ({"extra": 1}, "알 수 없는 키"),
    ({"allocation": "magic"}, "allocation"),
    ({"universe": ["AAA", "AAA"]}, "중복"),
    ({"universe": ["aa a"]}, "잘못된 티커"),
    ({"costs": {"fee_bps": 1.0}}, "costs"),
    ({"live": {"fractional": "yes"}}, "fractional"),
    ({"strategies": [{"name": "ts_momentum", "params": {"nope": 1}}]}, "알 수 없는 파라미터"),
])
def test_spec_validation(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_portfolio_spec(write_spec(tmp_path, **changes))


# ---------------------------------------------------------------------------
# 같은 날짜: 백테스트 목표 비중 == live 목표 비중
# ---------------------------------------------------------------------------
def test_live_targets_match_backtest_on_same_date(tmp_path, monkeypatch, broker, no_network):
    spec = load_portfolio_spec(H1_YAML)
    frames = h1_frames(spec.symbols)

    # 백테스트: h1_etf_trend.md §5 스크립트와 같은 호출을 직접 구성 (체결만 next_open, 시가 패널 전달)
    closes = pd.DataFrame({s: frames[s]["close"] for s in spec.symbols}).sort_index()
    opens = pd.DataFrame({s: frames[s]["open"] for s in spec.symbols}).reindex(closes.index)
    closes.attrs.update(market="stock", periods_per_year=252.0)
    cfg = BacktestConfig(fee_bps=1.0, slippage_bps=2.0, holding_cost_annual=0.01, holding_cost_side="short",
                         max_leverage=1.0, periods_per_year=252.0, market="stock", execution="next_open")
    strat = get_strategy("ts_momentum", lookback=252, target_vol=0.10, max_leverage=1.0, vol_window=30,
                         allow_short=False)
    backtest = run_portfolio(closes, [strat], cfg, allocation="inv_vol", rebalance="monthly", vol_window=60,
                             opens=opens).result.targets
    # 같은 YAML을 읽은 백테스트 경로(run.py portfolio --portfolio)도 같은 비중
    pd.testing.assert_frame_equal(target_weights(spec, frames), backtest)

    flags = rebalance_flags(closes.index, "monthly")
    late = closes.index[closes.index.get_loc(closes.index[spec.warmup_bars]) + 30:]
    rebalance_day = late[flags.loc[late].to_numpy()][0]
    drift_day = late[~flags.loc[late].to_numpy()][3]
    serve(monkeypatch, frames)
    db_path = tmp_path / "live.db"
    for day in (rebalance_day, drift_day, closes.index[-1]):
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=day.date(), now=LATER, db_path=db_path,
                                     log_dir=tmp_path / "logs")
        live = signals(db_path, day.date().isoformat())
        expected = backtest.loc[day]
        assert expected.abs().sum() > 0.1  # 의미 있는 비중이 있는 날
        assert list(live) == list(spec.symbols)
        np.testing.assert_allclose([live[s] for s in spec.symbols], expected.to_numpy(), rtol=0, atol=1e-12)
    broker.submit_order.assert_not_called()


def test_backtest_with_spec_uses_next_open_and_costs(tmp_path):
    spec = load_portfolio_spec(write_spec(tmp_path))
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=200, seed=5)
    pr = run_spec(spec, frames)
    assert pr.result.config.execution == "next_open"
    assert pr.result.trading_costs.sum() > 0  # 비용 반영


# ---------------------------------------------------------------------------
# --as-of
# ---------------------------------------------------------------------------
def test_as_of_rules(tmp_path, monkeypatch, broker, no_network):
    spec = load_portfolio_spec(write_spec(tmp_path))
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=120, seed=5)
    serve(monkeypatch, frames)
    paths = {"db_path": tmp_path / "live.db", "log_dir": tmp_path / "logs"}
    day = frames["AAA"].index[-10].date()

    with pytest.raises(ValueError, match="only allowed with --dry-run"):
        runner.run_portfolio_session(spec, broker, as_of=day, now=LATER, **paths)
    with pytest.raises(ValueError, match="future"):
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=date(2030, 1, 3), now=LATER, **paths)
    broker.get_session.return_value = None
    with pytest.raises(ValueError, match="not a US equity session"):
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=day, now=LATER, **paths)
    broker.get_session.return_value = {"close": "16:00"}
    with pytest.raises(ValueError, match="not closed"):
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=day,
                                     now=datetime(day.year, day.month, day.day, 15, tzinfo=UTC), **paths)
    broker.get_account.assert_not_called()

    runner.run_portfolio_session(spec, broker, dry_run=True, as_of=day, now=LATER, **paths)
    assert set(signals(paths["db_path"], day.isoformat())) == {"AAA", "BBB", "CCC"}
    summary = json.loads((paths["log_dir"] / f"{day}.log").read_text(encoding="utf-8"))
    assert summary["as_of"] is True and summary["dry_run"] is True and summary["strategy"] == "small"


def test_live_requires_next_open_execution(tmp_path, broker):
    spec = load_portfolio_spec(write_spec(tmp_path, execution="close"))
    with pytest.raises(ValueError, match="next_open"):
        runner.run_portfolio_session(spec, broker, dry_run=True, now=LATER, db_path=tmp_path / "live.db")


def test_insufficient_history_is_rejected(tmp_path, monkeypatch, broker, no_network):
    spec = load_portfolio_spec(write_spec(tmp_path))
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=30, seed=5)
    serve(monkeypatch, frames)
    with pytest.raises(ValueError, match="insufficient warmup"):
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=frames["AAA"].index[-1].date(), now=LATER,
                                     db_path=tmp_path / "live.db", log_dir=tmp_path / "logs")


# ---------------------------------------------------------------------------
# 소수점 주식
# ---------------------------------------------------------------------------
def test_target_quantity_whole_and_fractional():
    equity = Decimal("1000")
    assert runner.target_quantity(equity, 0.3, 70.0, False) == Decimal(4)
    assert runner.target_quantity(equity, 0.3, 70.0, True) == Decimal("4.285714")
    assert runner.target_quantity(equity, -0.3, 70.0, True) == Decimal(-4)  # 숏은 정수 주식
    assert runner.order_delta(Decimal("4.285714"), Decimal("4.28"), 70.0) == 0  # $1 미만 소수점 주문 생략
    assert runner.order_delta(Decimal("4.285714"), Decimal("4"), 70.0) == Decimal("0.285714")
    assert runner.order_delta(Decimal(4), Decimal("4.01"), 70.0) == 0
    assert runner.order_delta(Decimal(5), Decimal(4), 70.0) == 1


@pytest.mark.parametrize("fractional, yaml_fractional", [(None, True), (True, False), (False, True)])
def test_fractional_orders_follow_option(tmp_path, monkeypatch, broker, no_network, fractional, yaml_fractional):
    spec = load_portfolio_spec(write_spec(tmp_path, live={"fractional": yaml_fractional}))
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=120, seed=5)
    serve(monkeypatch, frames)
    last = frames["AAA"].index[-1]
    runner.run_portfolio_session(spec, broker, fractional=fractional, now=at_close(last),
                                 db_path=tmp_path / "live.db", log_dir=tmp_path / "logs")
    weights = signals(tmp_path / "live.db", last.date().isoformat())
    use_fractional = yaml_fractional if fractional is None else fractional
    submitted = {call.args[0]: call.args[2] for call in broker.submit_order.call_args_list}
    assert submitted
    for symbol, qty in submitted.items():
        expected = runner.target_quantity(Decimal("10000"), weights[symbol], frames[symbol]["close"].iloc[-1],
                                          use_fractional)
        assert qty == expected
        assert (qty != qty.to_integral_value()) == use_fractional


# ---------------------------------------------------------------------------
# 배당 예상분
# ---------------------------------------------------------------------------
def test_expected_dividends_recorded_once_from_prior_snapshot(tmp_path, monkeypatch, broker, no_network):
    spec = load_portfolio_spec(write_spec(tmp_path))
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=120, seed=5)
    serve(monkeypatch, frames)
    paths = {"db_path": tmp_path / "live.db", "log_dir": tmp_path / "logs"}
    d1, d2 = frames["AAA"].index[-2], frames["AAA"].index[-1]
    broker.get_positions.return_value = [{"symbol": "AAA", "qty": "10"}, {"symbol": "ZZZ", "qty": "-2"}]
    runner.run_portfolio_session(spec, broker, dry_run=True, as_of=d1.date(), now=LATER, **paths)
    assert rows(paths, "SELECT * FROM position_snapshots") == []  # dry-run은 계좌를 읽지 않는다

    runner.run_portfolio_session(spec, broker, now=at_close(d1), **paths)
    # d2가 배당락일: d1 장 마감 후 보유분(스냅샷)이 받는다. 보유 중인 유니버스 밖 종목(ZZZ 숏)도 포함
    no_network.update({"AAA": {d2.date(): 0.5}, "ZZZ": {d2.date(): 1.0}, "BBB": {d2.date(): 9.0}})
    broker.get_positions.return_value = [{"symbol": "AAA", "qty": "12"}]  # d2 시가 체결분은 배당 대상 아님
    broker.get_order.return_value = {"id": "broker-id", "status": "canceled", "filled_qty": "0"}
    for _ in range(2):  # 재실행해도 중복 기록 없음
        runner.run_portfolio_session(spec, broker, now=at_close(d2), **paths)
    assert rows(paths, "SELECT symbol, ex_date, amount_per_share, qty, expected_amount, snapshot_session"
                       " FROM expected_dividends ORDER BY symbol") == [
        ("AAA", d2.date().isoformat(), 0.5, "10", 5.0, d1.date().isoformat()),
        ("ZZZ", d2.date().isoformat(), 1.0, "-2", -2.0, d1.date().isoformat()),
    ]
    summary = json.loads((paths["log_dir"] / f"{d2.date()}.log").read_text(encoding="utf-8").splitlines()[-1])
    assert summary["expected_dividends"] == []  # 두 번째 실행에서는 새로 기록한 것 없음
    assert summary["expected_dividends_total"] == 3.0
    assert summary["equity_with_dividends"] == "10003.0"


def rows(paths, query):
    with closing(sqlite3.connect(paths["db_path"])) as db:
        return db.execute(query).fetchall()


def test_entitled_qty_adds_fills_between_snapshot_and_ex_date(tmp_path):
    with closing(sqlite3.connect(tmp_path / "live.db")) as db:
        journal = Journal(db)
        assert journal.entitled_qty("paper", "AAA", "2024-12-04") is None  # 스냅샷 없음 → 미정
        journal.record_positions("paper", "2024-12-02", {"AAA": "10"})
        ids = journal.record_signals("t", "2024-12-02", "small", False, {"AAA": 1.0}, {"AAA": 100.0})
        order = journal.reserve_order("paper", "2024-12-02", "AAA", ids["AAA"], Decimal(-4))
        assert journal.entitled_qty("paper", "AAA", "2024-12-04") is None  # 미확정 주문 → 미정
        remote = {"id": "b", "status": "filled", "filled_qty": "4"}
        fill = {"id": "f", "qty": "4", "price": "101", "transaction_time": "2024-12-03T14:31:00Z"}
        journal.reconcile(order, remote, [(fill, "2024-12-03")])
        assert journal.entitled_qty("paper", "AAA", "2024-12-04") == (Decimal(6), "2024-12-02")
        assert journal.entitled_qty("paper", "AAA", "2024-12-03") == (Decimal(10), "2024-12-02")  # 당일 체결 제외
        assert journal.entitled_qty("paper", "BBB", "2024-12-04") == (Decimal(0), "2024-12-02")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_live_portfolio_dispatch(monkeypatch, broker):
    from quant.live import broker as adapter

    monkeypatch.setattr(adapter, "AlpacaPaperBroker", lambda: broker)
    calls = []
    monkeypatch.setattr(runner, "run_portfolio_session", lambda *args, **kwargs: calls.append((args, kwargs)))
    run.main(["live", "--portfolio", str(H1_YAML), "--dry-run", "--as-of", "2026-11-27", "--fractional"])
    (spec, passed), kwargs = calls[0]
    assert spec.name == "h1_etf_trend" and passed is broker
    assert kwargs == {"dry_run": True, "as_of": date(2026, 11, 27), "fractional": True}


@pytest.mark.parametrize("argv", [
    ["live", "--portfolio", str(H1_YAML), "--as-of", "2026-11-27"],             # as-of는 dry-run 전용
    ["live", "--portfolio", str(H1_YAML), "--strategy", "sma_cross", "--dry-run"],
    ["live", "--portfolio", str(H1_YAML), "--symbols", "SPY", "--dry-run"],
    ["live", "--strategy", "sma_cross", "--dry-run"],                            # --symbols 필요
    ["live", "--dry-run"],
    ["live", "--portfolio", str(H1_YAML), "--dry-run", "--as-of", "2026-13-01"],
])
def test_cli_live_rejects_invalid_combinations(monkeypatch, argv):
    monkeypatch.setattr(runner, "run_portfolio_session", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(runner, "run_session", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit):
        run.main(argv)


def test_cli_portfolio_backtest_reads_same_yaml(tmp_path, monkeypatch):
    seen = {}
    real = run.run_spec

    def spy(spec, frames, closes=None, opens=None):
        seen.update(spec=spec, opens=opens)
        return real(spec, frames, closes=closes, opens=opens)

    monkeypatch.setattr(run, "run_spec", spy)
    out = tmp_path / "h1.html"
    run.main(["portfolio", "--source", "synthetic", "--bars", "400", "--portfolio", str(H1_YAML),
              "--out", str(out)])
    assert out.exists()
    assert seen["spec"] == load_portfolio_spec(H1_YAML)
    assert seen["opens"] is not None and list(seen["opens"].columns) == list(seen["spec"].symbols)


@pytest.mark.parametrize("extra", [["--allocation", "risk_parity"], ["--fee-bps", "5"], ["--strategies", "macd"],
                                   ["--symbols", "SPY"], ["--execution", "close"]])
def test_cli_portfolio_rejects_overrides_of_yaml(tmp_path, extra):
    with pytest.raises(SystemExit, match="함께 쓸 수 없습니다"):
        run.main(["portfolio", "--source", "synthetic", "--portfolio", str(H1_YAML), *extra,
                  "--out", str(tmp_path / "x.html")])


def test_yfinance_dividends_uses_new_york_ex_dates(monkeypatch):
    import sys
    import types

    from quant.live import dividends

    index = pd.DatetimeIndex(["2024-12-01 23:30", "2024-12-20 05:00", "2025-01-10 05:00"], tz="UTC")
    series = pd.Series([0.4, 1.5, 2.0], index=index)
    fake = types.SimpleNamespace(Ticker=lambda symbol: types.SimpleNamespace(dividends=series))
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    # 2024-12-01 23:30 UTC = 2024-12-01 18:30 ET, 2024-12-20 05:00 UTC = 2024-12-20 00:00 ET
    assert dividends.dividend_events("SPY", date(2024, 12, 1), date(2024, 12, 31)) == {
        date(2024, 12, 1): 0.4, date(2024, 12, 20): 1.5}

    def broken(symbol):
        raise ConnectionError("offline")

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=broken))
    assert dividends.dividend_events("SPY", date(2024, 12, 1), date(2024, 12, 31)) == {}
