"""항상 롱(비용 0)인 포지션은 Buy & Hold와 같아야 한다."""

import pandas as pd
import pytest

from quant.engine import BacktestConfig, buy_and_hold, run_backtest
from quant.metrics import result_metrics


@pytest.mark.parametrize("fixture", ["crypto_df", "stock_df"])
def test_always_long_equals_buy_and_hold(fixture, request):
    df = request.getfixturevalue(fixture)
    always_long = pd.Series(1.0, index=df.index)
    res = run_backtest(df, always_long, BacktestConfig())
    bh = buy_and_hold(df)
    pd.testing.assert_series_equal(res.returns, bh.returns)
    pd.testing.assert_series_equal(res.equity, bh.equity)
    # B&H 자산곡선 = close / close[0]
    pd.testing.assert_series_equal(res.equity, df["close"] / df["close"].iloc[0], check_names=False)
    m1, m2 = result_metrics(res), result_metrics(bh)
    for k in m1:
        assert m1[k] == pytest.approx(m2[k], nan_ok=True), k


def test_always_long_total_return_equals_last_over_first(crypto_df):
    res = run_backtest(crypto_df, pd.Series(1.0, index=crypto_df.index), BacktestConfig())
    c = crypto_df["close"]
    assert res.equity.iloc[-1] - 1 == pytest.approx(c.iloc[-1] / c.iloc[0] - 1, rel=1e-12)


def test_ohlcv_frame_with_dataframe_target_uses_close_only(crypto_df):
    """회귀 테스트: OHLCV 프레임 + 1열 DataFrame target이 open/high/low/volume을 종목으로 취급하지 않음."""
    tgt = pd.Series(1.0, index=crypto_df.index)
    a = run_backtest(crypto_df, tgt, BacktestConfig())
    b = run_backtest(crypto_df, tgt.to_frame("x"), BacktestConfig())
    assert list(b.positions.columns) == ["close"]
    pd.testing.assert_series_equal(a.returns, b.returns)
