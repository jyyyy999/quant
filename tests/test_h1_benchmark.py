import numpy as np
import pandas as pd
import pytest

from quant.engine import BacktestConfig
from research.hypotheses.h1_benchmark import benchmark_returns, monthly_6040_returns


@pytest.fixture
def prices() -> pd.DataFrame:
    dates = pd.to_datetime(
        ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06"], utc=True,
    )
    return pd.DataFrame({
        "SPY": [100, 110, 121, 133.1, 146.41, 146.41],
        "IEF": [np.nan, 100, 100, 100, 100, 110],
    }, index=dates)


def test_benchmark_returns_include_turnover_and_drift(prices):
    config = BacktestConfig(fee_bps=1.0, slippage_bps=2.0)
    returns = benchmark_returns(prices, config)
    assert returns.index.equals(prices.index[1:])
    assert returns["SPY 바이앤홀드"].tolist() == pytest.approx([0.1 - 0.0003, 0.1, 0.1, 0.1, 0.0])

    drifted_spy = 0.6 * 1.1 / 1.06
    drifted_ief = 0.4 / (0.6 * 1.1**2 + 0.4)
    assert returns["60/40"].tolist() == pytest.approx([
        0.1 - 0.0003,                                   # IEF 첫 종가까지 SPY 100%
        0.06 - 0.8 * 0.0003,                            # IEF 편입, SPY 40% 매도 및 IEF 40% 매수
        0.06 - 2 * (drifted_spy - 0.6) * 0.0003,       # 월 첫 거래일 종가 리밸런싱
        drifted_spy * 0.1,                              # 다음 거래일까지 60/40 비중 드리프트
        drifted_ief * 0.1,
    ])


def test_month_boundary_does_not_change_prior_returns(prices):
    full = monthly_6040_returns(prices, 0.0003)
    through_january = monthly_6040_returns(prices.iloc[:2], 0.0003)
    pd.testing.assert_series_equal(through_january, full.iloc[:1])


def test_missing_quote_after_ief_listing_fails(prices):
    prices.iloc[3, prices.columns.get_loc("IEF")] = np.nan
    with pytest.raises(ValueError, match="종가가 빠졌습니다"):
        monthly_6040_returns(prices, 0.0003)
