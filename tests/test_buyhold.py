"""항상 롱(비용 0)인 포지션은 Buy & Hold와 같아야 한다."""

import pandas as pd
import pytest

from quant.engine import BacktestConfig, buy_and_hold, infer_periods_per_year, run_backtest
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


def test_annualization_factors(crypto_df, stock_df):
    assert infer_periods_per_year(crypto_df.index, "crypto") == pytest.approx(365)
    assert infer_periods_per_year(stock_df.index, "stock") == pytest.approx(252)
    idx4h = pd.date_range("2024-01-01", periods=100, freq="4h", tz="UTC")
    assert infer_periods_per_year(idx4h, "crypto") == pytest.approx(365 * 6)
    idx1h = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    assert infer_periods_per_year(idx1h, "stock") == pytest.approx(252 * 6.5)
    assert infer_periods_per_year(idx1h, "crypto", interval="4h") == pytest.approx(2190)
