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


# ---------------------------------------------------------------------------
# execution="next_open": 바 t 종가 신호 → 바 t+1 시가 체결
# ---------------------------------------------------------------------------
NEXT_OPEN = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, max_leverage=2.0,
                           execution="next_open")


def test_next_open_target_at_t_affects_only_t_plus_1(crypto_df):
    """target[t]를 바꾸면 수익률은 t+1(시가 체결 바)부터만 바뀐다."""
    tgt = pd.Series(0.0, index=crypto_df.index)
    tgt.iloc[::7] = 1.0
    t = 500
    tgt2 = tgt.copy()
    tgt2.iloc[t] = -1.0
    a = run_backtest(crypto_df, tgt, NEXT_OPEN)
    b = run_backtest(crypto_df, tgt2, NEXT_OPEN)
    pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
    assert a.returns.iloc[t + 1] != b.returns.iloc[t + 1]
    assert b.positions.iloc[t + 1, 0] == -1.0


def test_next_open_future_prices_do_not_change_past_returns(crypto_df):
    """t 이후 시가·종가를 바꿔도 t까지 수익률/자산곡선은 같다 (open[t+1]은 바 t+1에만 쓰인다)."""
    rng = np.random.default_rng(1)
    tgt = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(crypto_df)), index=crypto_df.index)
    for t in (100, 400, 900):
        df2 = crypto_df.copy()
        df2.iloc[t + 1, df2.columns.get_loc("open")] *= 1.3  # 다음 바 시가만 교란
        a, b = run_backtest(crypto_df, tgt, NEXT_OPEN), run_backtest(df2, tgt, NEXT_OPEN)
        pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
        pd.testing.assert_series_equal(a.equity.iloc[: t + 1], b.equity.iloc[: t + 1])
        assert a.returns.iloc[t + 1] != b.returns.iloc[t + 1]
        df3 = crypto_df.copy()
        df3.iloc[t + 1:, :4] *= np.exp(np.cumsum(rng.normal(0, 0.1, len(df3) - t - 1)))[:, None]
        c = run_backtest(df3, tgt, NEXT_OPEN)
        pd.testing.assert_series_equal(a.returns.iloc[: t + 1], c.returns.iloc[: t + 1])


def test_next_open_signals_never_see_next_open(crypto_df):
    """전략 신호(target[t])는 open[t+1]과 무관하다: 다음 바 시가를 바꿔도 t까지 목표·포지션이 같다."""
    from quant.research import run_strategy
    from quant.strategies import get_strategy

    strat = get_strategy("donchian")
    t = 700
    df2 = crypto_df.copy()
    df2.iloc[t + 1:, df2.columns.get_loc("open")] *= 1.5
    a, b = run_strategy(crypto_df, strat, NEXT_OPEN), run_strategy(df2, strat, NEXT_OPEN)
    pd.testing.assert_frame_equal(a.targets.iloc[: t + 1], b.targets.iloc[: t + 1])
    pd.testing.assert_frame_equal(a.positions.iloc[: t + 2], b.positions.iloc[: t + 2])
    pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
    # 체결 시점만 다를 뿐 보유 포지션(= target.shift(1))은 close 체결과 같다
    close = run_strategy(crypto_df, strat, BacktestConfig(fee_bps=4, slippage_bps=1, max_leverage=2.0))
    pd.testing.assert_frame_equal(a.positions, close.positions)


def test_next_open_perfect_foresight_of_intraday_is_not_rewarded(crypto_df):
    """'오늘 장중 수익률 부호'를 target으로 줘도 다음 바 시가에 체결되므로 완벽한 수익이 나오지 않는다."""
    intraday = crypto_df["close"] / crypto_df["open"] - 1
    res = run_backtest(crypto_df, np.sign(intraday), BacktestConfig(execution="next_open"))
    assert (res.returns < 0).any()
