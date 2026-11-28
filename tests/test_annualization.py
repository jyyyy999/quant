"""연율화 계수(periods_per_year) 테스트."""

import pandas as pd
import pytest

from quant.data import generate_synthetic, interval_to_timedelta
from quant.engine import BacktestConfig, infer_periods_per_year, run_backtest


@pytest.mark.parametrize("interval,expected", [("1h", 8760), ("4h", 2190), ("1d", 365), ("15m", 35040)])
def test_crypto_intraday_and_daily(interval, expected):
    idx = pd.date_range("2024-01-01", periods=500, freq=interval_to_timedelta(interval), tz="UTC")
    assert infer_periods_per_year(idx, "crypto") == pytest.approx(expected)
    assert infer_periods_per_year(idx, "crypto", interval=interval) == pytest.approx(expected)


def test_stock_daily_with_weekends_and_holidays():
    idx = pd.bdate_range("2020-01-01", "2023-12-31", tz="UTC")
    idx = idx.delete([5, 50, 120, 300])  # 휴장일 몇 개 제거
    assert infer_periods_per_year(idx, "stock") == pytest.approx(252)
    assert infer_periods_per_year(idx, "stock", interval="1d") == pytest.approx(252)


def _us_session_hourly(days: int = 30) -> pd.DatetimeIndex:
    """yfinance 1h와 같은 모양: 09:30~15:30 ET 시작 7개 바/일 (UTC 13:30~19:30, 서머타임 기준)."""
    stamps = []
    for d in pd.bdate_range("2024-06-03", periods=days):
        stamps += [d + pd.Timedelta(hours=13, minutes=30) + pd.Timedelta(hours=h) for h in range(7)]
    return pd.DatetimeIndex(stamps, tz="UTC")


def test_stock_hourly_counts_actual_bars_per_day():
    idx = _us_session_hourly()
    # 7 bars/day × 252 — 6.5h/1h=1638로 계산하던 이전 버그 회귀 방지
    assert infer_periods_per_year(idx, "stock") == pytest.approx(252 * 7)
    assert infer_periods_per_year(idx, "stock", interval="1h") == pytest.approx(252 * 7)


def test_stock_intraday_fallback_without_enough_days():
    idx = _us_session_hourly(1)
    assert infer_periods_per_year(idx, "stock") == pytest.approx(252 * 6.5)


def test_weekly_calendar_based():
    idx = pd.date_range("2020-01-05", periods=200, freq="7D", tz="UTC")
    assert infer_periods_per_year(idx, "crypto") == pytest.approx(365.25 / 7)
    assert infer_periods_per_year(idx, "stock") == pytest.approx(365.25 / 7)


@pytest.mark.parametrize("market,interval,expected", [
    ("crypto", "1h", 8760), ("crypto", "4h", 2190), ("crypto", "1d", 365), ("stock", "1d", 252)])
def test_engine_uses_inferred_factor(market, interval, expected):
    df = generate_synthetic(n_bars=300, interval=interval, market=market, seed=5)
    res = run_backtest(df, pd.Series(1.0, index=df.index), BacktestConfig(market=market))
    assert res.periods_per_year == pytest.approx(expected)


def test_explicit_factor_overrides_inference(crypto_df):
    res = run_backtest(crypto_df, pd.Series(1.0, index=crypto_df.index), BacktestConfig(periods_per_year=123))
    assert res.periods_per_year == 123
