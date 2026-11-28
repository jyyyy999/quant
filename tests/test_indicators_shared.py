"""전략 파일에서 quant/indicators.py로 옮긴 ADX/ATR/스토캐스틱 헬퍼 테스트.

이동 전 전략 파일에 있던 구현을 기준(reference)으로 그대로 박아두고, 새 공유 함수가
비트 단위로 같은 값을 내는지(동작 보존) 검사한다. 룩어헤드는 계약 테스트가 전략 단위로 검사한다.
"""

import numpy as np
import pandas as pd
import pytest

from quant.indicators import adx, atr, stochastic, true_range


def _ref_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """이동 전 keltner._wilder_atr."""
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _ref_adx(df: pd.DataFrame, period: int) -> pd.Series:
    """이동 전 adx_sma._wilder_adx."""
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    alpha = 1.0 / period
    a = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / a
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / a
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()


def _ref_stochastic_d(df: pd.DataFrame, k_n: int, d_n: int) -> pd.Series:
    """이동 전 stochastic.generate 안의 %D 계산."""
    high, low, close = df["high"], df["low"], df["close"]
    lowest = low.rolling(k_n).min()
    highest = high.rolling(k_n).max()
    raw_k = 100.0 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    return raw_k.rolling(d_n).mean()


@pytest.mark.parametrize("period", [5, 14, 21])
def test_atr_matches_reference(crypto_df, stock_df, period):
    for df in (crypto_df, stock_df):
        pd.testing.assert_series_equal(atr(df, period), _ref_atr(df, period), check_exact=True)


@pytest.mark.parametrize("period", [7, 14, 21])
def test_adx_matches_reference(crypto_df, stock_df, period):
    for df in (crypto_df, stock_df):
        pd.testing.assert_series_equal(adx(df, period), _ref_adx(df, period), check_exact=True)


@pytest.mark.parametrize("k_n,d_n", [(7, 3), (14, 3), (21, 5)])
def test_stochastic_matches_reference(crypto_df, stock_df, k_n, d_n):
    for df in (crypto_df, stock_df):
        _, d = stochastic(df, k_n, d_n)
        pd.testing.assert_series_equal(d, _ref_stochastic_d(df, k_n, d_n), check_exact=True)


def test_stochastic_k_range_and_warmup(crypto_df):
    k, d = stochastic(crypto_df, 14, 3)
    assert k.iloc[:13].isna().all() and k.iloc[13:].notna().all()
    assert d.iloc[:15].isna().all() and d.iloc[15:].notna().all()
    assert ((k.dropna() >= 0) & (k.dropna() <= 100)).all()


def test_stochastic_flat_range_is_nan():
    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    df = pd.DataFrame({"high": 10.0, "low": 10.0, "close": 10.0}, index=idx)
    k, d = stochastic(df, 3, 2)
    assert k.isna().all() and d.isna().all()


def test_atr_warmup_and_true_range_first_bar(crypto_df):
    a = atr(crypto_df, 10)
    assert a.iloc[:9].isna().all() and a.iloc[9:].notna().all()
    tr = true_range(crypto_df)
    assert tr.iloc[0] == crypto_df["high"].iloc[0] - crypto_df["low"].iloc[0]
    assert (tr >= crypto_df["high"] - crypto_df["low"]).all()


def test_adx_warmup_and_bounds(crypto_df):
    a = adx(crypto_df, 14)
    assert a.iloc[: 2 * 14 - 2].isna().all()
    assert a.iloc[2 * 14 - 2:].notna().all()
    assert ((a.dropna() >= 0) & (a.dropna() <= 100)).all()
