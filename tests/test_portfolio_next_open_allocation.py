"""회귀: run_portfolio(execution="next_open")의 배분은 종가 체결 기준 sleeve 수익률로 정한다.

main에서는 next_open이면 배분용 sleeve 수익률도 시가 체결 기준이었다. 청산 직후 sleeve는 창 안에 밤사이 갭 수익률
하나만 남아 σ≈0 → inv_vol이 신호 0인 sleeve에 자본을 몰아 총노출이 급감했다 (H1 2026-12-03 IEF 83%, 4.9%).
CLI `portfolio --strategies ... --allocation inv_vol --execution next_open`이 이 경로를 직접 쓴다.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from quant.data import closes_panel, generate_synthetic_universe
from quant.engine import BacktestConfig, run_backtest
from quant.portfolio import portfolio_fee_sensitivity, run_portfolio
from quant.strategies import Strategy

EXIT = 200       # X sleeve가 청산하는 바 (바 EXIT부터 목표 0)
WINDOW = 20


class StepDown(Strategy):
    """바 EXIT 전까지 1, 이후 0 (테스트 전용, 레지스트리에 등록하지 않는다)."""

    name = "test_step_down"
    default_params = {}

    @property
    def warmup_bars(self) -> int:
        return 0

    def generate(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series((np.arange(len(df)) < EXIT).astype(float), index=df.index)


class AlwaysLong(StepDown):
    name = "test_always_long"

    def generate(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)


@pytest.fixture
def market():
    frames = generate_synthetic_universe(["X", "Y"], n_bars=300, seed=4)
    closes = closes_panel(frames)
    closes.attrs.update(market="stock", periods_per_year=252.0)
    opens = pd.DataFrame({s: f["open"] for s, f in frames.items()})
    return closes, opens


def cfg(execution):
    return BacktestConfig(fee_bps=1, slippage_bps=2, holding_cost_annual=0.01, holding_cost_side="short",
                          market="stock", max_leverage=1.0, periods_per_year=252.0, execution=execution)


def portfolio(closes, execution, opens=None, allocation="inv_vol"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # sleeve 4개: test_step_down@X/@Y (바 EXIT에 청산), test_always_long@X/@Y
        return run_portfolio(closes, [StepDown(), AlwaysLong()], cfg(execution), allocation, "daily", WINDOW,
                             opens=opens)


@pytest.mark.parametrize("allocation", ["inv_vol", "risk_parity"])
def test_flat_sleeve_with_one_overnight_gap_gets_no_allocation(market, allocation):
    closes, opens = market
    nxt = portfolio(closes, "next_open", opens, allocation)
    close = portfolio(closes, "close", allocation=allocation)
    # 창이 바 EXIT+1 .. EXIT+WINDOW 인 날: 청산한 step sleeve의 창 수익률은 종가 기준 전부 0 → σ=0 → 배정 0.
    # main(시가 기준)에서는 창에 밤사이 갭 수익률 1개가 남아 σ≈0 → 1/σ로 자본 대부분을 가져갔다.
    day = closes.index[EXIT + WINDOW]
    steps = ["test_step_down@X", "test_step_down@Y"]
    assert (close.sleeve_returns[steps].iloc[EXIT + 1:EXIT + WINDOW + 1] == 0).all().all()
    assert (nxt.shares.loc[day, steps] == 0).all()
    assert nxt.result.targets.loc[day].sum() == pytest.approx(1.0)  # 신호 0 sleeve가 자본을 가져가지 않는다
    pd.testing.assert_frame_equal(nxt.result.targets, close.result.targets)
    pd.testing.assert_frame_equal(nxt.shares, close.shares)
    pd.testing.assert_frame_equal(nxt.sleeve_returns, close.sleeve_returns)
    assert list(nxt.rebalance_dates) == list(close.rebalance_dates)


def test_next_open_evaluation_and_fee_sensitivity_consistent(market):
    closes, opens = market
    pr = portfolio(closes, "next_open", opens)
    assert pr.result.config.execution == "next_open"
    direct = run_backtest(closes, pr.result.targets, pr.result.config, opens=opens)
    pd.testing.assert_series_equal(pr.result.returns, direct.returns)
    # 바 t 목표 비중 → 바 t+1 시가 체결 포지션
    np.testing.assert_allclose(pr.result.positions.iloc[1:].to_numpy(), pr.result.targets.iloc[:-1].to_numpy())
    fee = portfolio_fee_sensitivity(closes, pr, cfg("next_open"), opens=opens)
    assert fee["total_return"].iloc[0] == pytest.approx(pr.result.equity.iloc[-1] - 1)
    for mult, row in zip((2.0, 3.0), fee.iloc[1:].itertuples(), strict=True):
        scaled = run_backtest(closes, pr.result.targets, pr.result.config.scaled(mult), opens=opens)
        assert row.total_return == pytest.approx(scaled.equity.iloc[-1] - 1)
    assert fee["total_return"].is_monotonic_decreasing


def test_close_execution_is_unchanged_by_opens_argument(market):
    closes, opens = market
    a = portfolio(closes, "close")
    b = portfolio(closes, "close", opens)  # close면 opens 무시
    pd.testing.assert_frame_equal(a.result.positions, b.result.positions)
    pd.testing.assert_series_equal(a.result.returns, b.result.returns)
