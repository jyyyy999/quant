"""회귀: 포트폴리오 YAML의 목표 비중 규칙은 execution과 무관하게 h1_etf_trend.md §5(종가 체결 기준 배분)와 같다.

버그(2026-12-03 서버): main의 run_portfolio는 `execution: next_open`이면 inv_vol 배분용 sleeve 수익률도 시가
체결 기준으로 계산했다 (이 PR에서 run_portfolio 자체를 수정). 최근 청산한 sleeve는 60바 창 안에 밤사이 갭
수익률 몇 개만 남아 σ≈0 → 1/σ 배분이 신호 0인 sleeve로 쏠려(IEF 83%) live 총노출이 4.9%로 떨어졌다
(같은 날 §5 규칙 29.95%). 이전 일치 테스트는 기준값도 next_open run_portfolio로 만들어 두 경로가 같은 잘못된
규칙을 공유했기 때문에 통과했다.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import create_autospec

import numpy as np
import pandas as pd
import pytest
import yaml

from quant.data import generate_synthetic_universe
from quant.engine import BacktestConfig, run_backtest
from quant.live import runner
from quant.live.broker import AlpacaPaperBroker
from quant.portfolio import run_portfolio
from quant.portfolio_config import load_portfolio_spec, panels, run_spec, target_weights
from quant.strategies import get_strategy

ROOT = Path(__file__).resolve().parents[1]
H1_YAML = ROOT / "research" / "hypotheses" / "h1_etf_trend.yaml"
COSTS = dict(fee_bps=1.0, slippage_bps=2.0, holding_cost_annual=0.01, holding_cost_side="short")


def h1_strategy():
    return get_strategy("ts_momentum", lookback=252, target_vol=0.10, max_leverage=1.0, vol_window=30,
                        allow_short=False)


def section5_targets(closes):
    """h1_etf_trend.md §5 스크립트의 목표 비중 (종가 체결)."""
    cfg = BacktestConfig(**COSTS, max_leverage=1.0, periods_per_year=252.0, market="stock")
    return run_portfolio(closes, [h1_strategy()], cfg, allocation="inv_vol", rebalance="monthly",
                         vol_window=60).result.targets


@pytest.fixture(scope="module")
def h1():
    spec = load_portfolio_spec(H1_YAML)
    frames = generate_synthetic_universe(list(spec.symbols), n_bars=700, seed=23)
    closes, opens = panels(spec, frames)
    return spec, frames, closes, opens


def test_targets_follow_section5_rule_not_next_open_allocation(h1):
    spec, frames, closes, opens = h1
    expected = section5_targets(closes)
    pd.testing.assert_frame_equal(target_weights(spec, frames), expected)

    # 직접 run_portfolio(next_open) 경로(CLI --strategies ... --execution next_open)도 같은 목표 비중이다.
    # main에서는 이 데이터에서 다른 값을 냈다 (tests/test_portfolio_next_open_allocation.py 참고).
    next_cfg = BacktestConfig(**COSTS, max_leverage=1.0, periods_per_year=252.0, market="stock",
                              execution="next_open")
    direct = run_portfolio(closes, [h1_strategy()], next_cfg, allocation="inv_vol", rebalance="monthly",
                           vol_window=60, opens=opens).result.targets
    pd.testing.assert_frame_equal(direct, expected)


def test_next_open_only_changes_fill_timing(h1):
    spec, frames, closes, opens = h1
    res = run_spec(spec, frames).result
    expected = section5_targets(closes)
    pd.testing.assert_frame_equal(res.targets, expected)
    assert res.config.execution == "next_open"
    # 바 t 목표 비중이 바 t+1 시가에 체결된 포지션이 된다
    np.testing.assert_allclose(res.positions.iloc[1:].to_numpy(), expected.iloc[:-1].to_numpy(), atol=1e-12)
    cfg = BacktestConfig(**COSTS, max_leverage=1.0, periods_per_year=252.0, market="stock", execution="next_open")
    pd.testing.assert_series_equal(res.returns, run_backtest(closes, expected, cfg, opens=opens).returns)
    assert res.trading_costs.sum() > 0


def test_live_gross_exposure_matches_section5_on_same_date(h1, tmp_path, monkeypatch):
    spec, frames, closes, _ = h1
    expected = section5_targets(closes)
    monkeypatch.setattr(runner, "fetch_yfinance", lambda symbol: frames[symbol])
    broker = create_autospec(AlpacaPaperBroker, instance=True)
    broker.get_session.return_value = {"close": "16:00"}
    import sqlite3
    from contextlib import closing

    for day in closes.index[[-120, -60, -1]]:
        runner.run_portfolio_session(spec, broker, dry_run=True, as_of=day.date(),
                                     now=datetime(2030, 1, 2, 22, tzinfo=UTC), db_path=tmp_path / "live.db",
                                     log_dir=tmp_path / "logs")
        with closing(sqlite3.connect(tmp_path / "live.db")) as db:
            live = dict(db.execute("SELECT symbol, target_weight FROM signals WHERE session = ?",
                                   (day.date().isoformat(),)))
        assert sum(abs(w) for w in live.values()) == pytest.approx(expected.loc[day].abs().sum(), abs=1e-12)
        np.testing.assert_allclose([live[s] for s in spec.symbols], expected.loc[day].to_numpy(), atol=1e-12)


@pytest.mark.network
def test_real_data_live_matches_section5_latest_session():
    """실데이터: 최근 마감 세션에서 live 목표 비중 = §5 경로 목표 비중."""
    from quant import data as qd

    spec = load_portfolio_spec(H1_YAML)
    universe = yaml.safe_load((ROOT / "research" / "universes" / "us_etf.yaml").read_text(encoding="utf-8"))
    frames = {s: qd.fetch_yfinance(s) for s in universe["symbols"]}
    closes = qd.closes_panel(frames)
    closes.attrs.update(market="stock", periods_per_year=252.0)
    expected = section5_targets(closes).iloc[-1]
    live = target_weights(spec, frames).iloc[-1]
    np.testing.assert_allclose(live.to_numpy(), expected.loc[live.index].to_numpy(), atol=1e-12)
