"""비용 테스트."""

import numpy as np
import pandas as pd
import pytest

from quant.engine import BacktestConfig, run_backtest


def flat_prices(n: int = 8) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    return pd.Series(100.0, index=idx, name="close")


@pytest.mark.parametrize("fee,slip", [(4, 1), (10, 0), (0, 5), (2.5, 2.5)])
def test_round_trip_costs_exactly_two_times_fee_plus_slippage(fee, slip):
    close = flat_prices()
    target = pd.Series([0, 0, 1, 1, 0, 0, 0, 0], index=close.index, dtype=float)
    res = run_backtest(close, target, BacktestConfig(fee_bps=fee, slippage_bps=slip, periods_per_year=365))
    c = (fee + slip) / 1e4
    # 0→1→0 왕복: 회전율 합 2, 비용 합 = 정확히 2×(fee+slippage)
    assert res.turnover.sum() == pytest.approx(2.0)
    assert res.trading_costs.sum() == pytest.approx(2 * c, abs=1e-15)
    # 가격이 평평하므로 손익은 비용뿐
    assert res.returns.sum() == pytest.approx(-2 * c, abs=1e-15)
    assert res.equity.iloc[-1] == pytest.approx((1 - c) ** 2)
    # 비용은 진입 체결 다음 바와 청산 체결 다음 바에 차감
    assert list(np.flatnonzero(res.trading_costs.to_numpy())) == [3, 5]
    # 거래 목록: 1건, 수익률 = 왕복 비용
    assert len(res.trades) == 1
    assert res.trades.loc[0, "return"] == pytest.approx((1 - c) ** 2 - 1)


def test_flip_long_to_short_costs_turnover_two():
    close = flat_prices()
    target = pd.Series([1, 1, -1, -1, 0, 0, 0, 0], index=close.index, dtype=float)
    res = run_backtest(close, target, BacktestConfig(fee_bps=5, periods_per_year=365))
    # 0→1 (1) + 1→-1 (2) + -1→0 (1) = 4
    assert res.turnover.sum() == pytest.approx(4.0)
    assert res.trading_costs.sum() == pytest.approx(4 * 5e-4)
    assert len(res.trades) == 2


def test_holding_cost_charged_on_abs_position():
    close = flat_prices()
    target = pd.Series([0.5, 0.5, -2, -2, 0, 0, 0, 0], index=close.index, dtype=float)
    cfg = BacktestConfig(holding_cost_annual=0.365, periods_per_year=365, max_leverage=2)
    res = run_backtest(close, target, cfg)
    # 보유 포지션 = [0, .5, .5, -2, -2, 0, 0, 0] → 바당 0.001 × |pos|
    expected = np.array([0, 0.5, 0.5, 2, 2, 0, 0, 0]) * 0.001
    np.testing.assert_allclose(res.holding_costs.to_numpy(), expected)


def test_short_only_holding_cost():
    close = flat_prices()
    target = pd.Series([1, 1, -1, -1, 0, 0, 0, 0], index=close.index, dtype=float)
    cfg = BacktestConfig(holding_cost_annual=0.365, holding_cost_side="short", periods_per_year=365)
    res = run_backtest(close, target, cfg)
    np.testing.assert_allclose(res.holding_costs.to_numpy(), np.array([0, 0, 0, 1, 1, 0, 0, 0]) * 0.001)


def test_leverage_cap():
    close = flat_prices()
    target = pd.Series(3.0, index=close.index)
    res = run_backtest(close, target, BacktestConfig(max_leverage=1.5, periods_per_year=365))
    assert res.positions.iloc[1:, 0].max() == pytest.approx(1.5)
