"""실제 데이터 검증 (네트워크 필요 → CI에서는 `-m "not network"`로 제외).

data/ 캐시가 있으면 캐시를 쓰고, 없으면 다운로드한다. 다운로드 실패 시 skip.
"""

import pandas as pd
import pytest

from quant.data import load_binance, load_yfinance
from quant.engine import BacktestConfig, run_backtest
from quant.strategies import get_strategy

pytestmark = pytest.mark.network

SOURCES = {
    "BTCUSDT-1d-binance-futures": (lambda: load_binance("BTCUSDT", "1d", "futures"), "crypto", 365),
    "SPY-1d-yfinance": (lambda: load_yfinance("SPY", "1d"), "stock", 252),
}


@pytest.fixture(scope="module", params=list(SOURCES))
def real(request):
    loader, market, ppy = SOURCES[request.param]
    try:
        df = loader()
    except Exception as e:  # 네트워크/API 불가
        pytest.skip(f"{request.param} 데이터 로드 실패: {e}")
    return request.param, df, market, ppy


def test_data_sanity(real):
    _, df, _, _ = real
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert str(df.index.tz) == "UTC"
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert not df[["open", "high", "low", "close"]].isna().any().any()
    assert (df["close"] > 0).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9).all()
    assert len(df) > 1000


def test_always_long_equals_last_over_first(real):
    _, df, market, ppy = real
    res = run_backtest(df, pd.Series(1.0, index=df.index), BacktestConfig(market=market))
    c = df["close"]
    assert res.equity.iloc[-1] - 1 == pytest.approx(c.iloc[-1] / c.iloc[0] - 1, rel=1e-12)
    assert res.periods_per_year == ppy


def test_sma_fee_difference_matches_trades_times_round_trip(real):
    _, df, market, _ = real
    target = get_strategy("sma_cross", fast=20, slow=100).generate(df)
    r0 = run_backtest(df, target, BacktestConfig(market=market))
    r1 = run_backtest(df, target, BacktestConfig(fee_bps=10, market=market))
    c = 10 / 1e4
    closed = int((~r1.trades["open"]).sum())
    still_open = int(r1.trades["open"].sum())
    assert closed > 5
    # 가격 손익은 동일, 차이는 오직 비용
    pd.testing.assert_series_equal(r0.gross_returns, r1.gross_returns)
    # Σ비용 = 청산된 거래 수 × 왕복비용(2c) + 미청산 거래 × 편도비용(c)  — 정확히 일치
    expected = closed * 2 * c + still_open * c
    assert r1.trading_costs.sum() == pytest.approx(expected, rel=1e-12)
    assert (r0.returns - r1.returns).sum() == pytest.approx(expected, rel=1e-9)
    # 복리 자산곡선 비율은 (1-c)^회전율 과 2차 항 수준으로만 다르다
    ratio = r1.equity.iloc[-1] / r0.equity.iloc[-1]
    assert ratio == pytest.approx((1 - c) ** r1.turnover.sum(), rel=2e-3)
