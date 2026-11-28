"""공유 지표(quant/indicators.py) 테스트."""

import numpy as np
import pandas as pd

from quant.indicators import hold_state, rsi


def _series(values) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC"),
                     dtype=float)


def test_rsi_flat_prices_is_neutral_50():
    """회귀 테스트: 가격 정체 구간에서 RSI가 100(과매수)으로 나오던 버그."""
    r = rsi(_series([100.0] * 40), 14)
    assert r.iloc[:14].isna().all()
    assert (r.iloc[14:] == 50.0).all()


def test_rsi_only_gains_is_100_and_only_losses_is_0():
    assert (rsi(_series(np.arange(1, 41)), 14).iloc[14:] == 100.0).all()
    np.testing.assert_allclose(rsi(_series(np.arange(40, 0, -1)), 14).iloc[14:], 0.0, atol=1e-12)


def test_rsi_bounds_on_random_walk(crypto_df):
    r = rsi(crypto_df["close"], 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_hold_state_enter_exit_and_flip():
    enter_l = np.array([0, 1, 0, 0, 0, 0, 0], dtype=bool)
    exit_l = np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool)
    enter_s = np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool)  # 청산 바에서 바로 숏 진입 가능
    exit_s = np.array([0, 0, 0, 0, 0, 1, 0], dtype=bool)
    out = hold_state(enter_l, exit_l, enter_s, exit_s)
    assert out.tolist() == [0, 1, 1, -1, -1, 0, 0]
