"""엔진 수준 룩어헤드 테스트.

전략별 룩어헤드 검사(랜덤 미래 가격 변경 / 절단)는 tests/test_strategies_contract.py 에서
레지스트리의 모든 전략에 자동 적용된다.
"""

import numpy as np
import pandas as pd

from quant.engine import BacktestConfig, run_backtest

CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, max_leverage=2.0)


def test_engine_shift_target_at_t_affects_only_t_plus_1(crypto_df):
    """target[t]를 바꾸면 수익률은 t+1부터만 바뀐다."""
    close = crypto_df["close"]
    tgt = pd.Series(0.0, index=close.index)
    tgt.iloc[::7] = 1.0
    t = 500
    tgt2 = tgt.copy()
    tgt2.iloc[t] = -1.0
    a = run_backtest(close, tgt, CFG)
    b = run_backtest(close, tgt2, CFG)
    pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
    assert a.returns.iloc[t + 1] != b.returns.iloc[t + 1]
    assert a.positions.iloc[t + 1, 0] == tgt.iloc[t]
    assert b.positions.iloc[t + 1, 0] == -1.0


def test_engine_future_prices_do_not_change_past_returns(crypto_df):
    """고정된 target에서 t 이후 가격만 바꾸면 t까지 수익률/자산곡선은 같다."""
    rng = np.random.default_rng(0)
    close = crypto_df["close"]
    tgt = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(close)), index=close.index)
    for t in (100, 400, 900):
        close2 = close.copy()
        close2.iloc[t + 1:] *= np.exp(np.cumsum(rng.normal(0, 0.1, len(close) - t - 1)))
        a, b = run_backtest(close, tgt, CFG), run_backtest(close2, tgt, CFG)
        pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
        pd.testing.assert_series_equal(a.equity.iloc[: t + 1], b.equity.iloc[: t + 1])


def test_perfect_foresight_target_is_not_rewarded(crypto_df):
    """'오늘 수익률 부호'를 target으로 줘도 엔진은 다음 바에 적용하므로 완벽한 수익이 나오지 않는다."""
    close = crypto_df["close"]
    today_sign = np.sign(close.pct_change().fillna(0.0))
    res = run_backtest(close, today_sign, BacktestConfig())
    cheat = today_sign * close.pct_change().fillna(0.0)  # shift 없는 가상의 결과
    assert (cheat >= 0).all()
    assert (res.returns < 0).any()
