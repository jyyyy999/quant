"""H1 비용 1배의 벤치마크 비교표. 루트에서 python -m research.hypotheses.h1_benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant import data as qd
from quant.engine import BacktestConfig, run_backtest
from quant.metrics import compute_metrics, format_metric
from quant.portfolio import rebalance_flags, run_portfolio
from quant.strategies import get_strategy

START = "1994-01-31"
REFERENCE_START = "2008-01-02"
END = "2026-11-25"
PERIODS_PER_YEAR = 252.0
METRICS = {
    "cagr": "CAGR",
    "annual_vol": "연변동성",
    "sharpe": "Sharpe",
    "max_drawdown": "MDD",
    "mdd_duration_days": "최장 낙폭 기간(일)",
    "calmar": "Calmar",
}


def monthly_6040_returns(prices: pd.DataFrame, cost_rate: float) -> pd.Series:
    """첫 행 종가에 진입해 그 다음 바부터 SPY/IEF 60/40의 순수익률을 계산한다."""
    closes = prices[["SPY", "IEF"]]
    ief_available = closes["IEF"].notna()
    if closes["SPY"].hasnans or (ief_available.cummax() & ~ief_available).any():
        raise ValueError("상장 후 SPY 또는 IEF 종가가 빠졌습니다.")
    first_ief_close = ief_available & ~ief_available.shift(fill_value=False)
    trade_at_close = rebalance_flags(closes.index, "monthly") | first_ief_close
    asset_returns = closes.pct_change(fill_method=None).iloc[1:].fillna(0.0)

    weights = np.zeros(2)
    net_returns = []
    for step_returns, rebalance, can_buy_ief in zip(
        asset_returns.to_numpy(), trade_at_close.iloc[:-1], ief_available.iloc[:-1], strict=True,
    ):
        turnover = 0.0
        if rebalance:
            target = np.array([0.6, 0.4] if can_buy_ief else [1.0, 0.0])
            turnover = np.abs(target - weights).sum()
            weights = target

        gross_return = weights @ step_returns
        # 종가 체결 비용은 엔진과 동일하게 다음 바 수익률에서 차감한다.
        net_returns.append(gross_return - turnover * cost_rate)
        weights = weights * (1.0 + step_returns) / (1.0 + gross_return)
    return pd.Series(net_returns, index=asset_returns.index, name="60/40")


def benchmark_returns(prices: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    """평가 시작 직전 종가부터 보유하고 두 벤치마크의 평가 시작일 수익률을 포함한다."""
    spy = prices["SPY"]
    spy_returns = run_backtest(spy, pd.Series(1.0, index=spy.index), config).returns.iloc[1:]
    return pd.DataFrame({
        "SPY 바이앤홀드": spy_returns,
        "60/40": monthly_6040_returns(prices, config.cost_rate),
    })


def main() -> None:
    universe = Path(__file__).resolve().parents[1] / "universes" / "us_etf.yaml"
    symbols = yaml.safe_load(universe.read_text(encoding="utf-8"))["symbols"]
    frames = {
        symbol: qd.load_yfinance(symbol, "1d", end="2026-11-27", max_age_hours=float("inf"))
        for symbol in symbols
    }
    closes = qd.closes_panel(frames).loc[:END]
    periods = [(START, 8261), (REFERENCE_START, 4756)]
    for start, expected_bars in periods:
        period = closes.loc[start:END]
        expected_endpoints = (pd.Timestamp(start, tz=closes.index.tz), pd.Timestamp(END, tz=closes.index.tz))
        if len(period) != expected_bars or (period.index[0], period.index[-1]) != expected_endpoints:
            raise ValueError(f"H1 데이터 구간 불일치: {start} ~ {END}, {expected_bars}개 거래일 필요")

    closes.attrs.update(market="stock", periods_per_year=PERIODS_PER_YEAR)
    config = BacktestConfig(
        fee_bps=1.0, slippage_bps=2.0, holding_cost_annual=0.01, holding_cost_side="short",
        max_leverage=1.0, periods_per_year=PERIODS_PER_YEAR, market="stock",
    )
    # 사전 등록의 비용 1배 H1 수익률만 복원한다.
    strategy = get_strategy(
        "ts_momentum", lookback=252, target_vol=0.10, max_leverage=1.0, vol_window=30, allow_short=False,
    )
    h1 = run_portfolio(closes, [strategy], config, allocation="inv_vol", rebalance="monthly", vol_window=60).result
    first_bar = closes.index.get_loc(pd.Timestamp(START, tz=closes.index.tz))
    active = h1.positions.abs().sum(axis=1) > 1e-12
    if first_bar == 0 or not active.iloc[first_bar] or active.iloc[:first_bar].any():
        raise ValueError(f"H1의 최초 실제 포지션 날짜가 {START}와 일치하지 않습니다.")
    returns = benchmark_returns(closes.iloc[first_bar - 1:], config)
    returns.insert(0, "H1", h1.returns.loc[returns.index])

    for start, _ in periods:
        print(f"### {start} ~ {END}\n")
        print("| 지표 | H1 | SPY 바이앤홀드 | 60/40 |")
        print("|---|---:|---:|---:|")
        metrics = [compute_metrics(returns[column].loc[start:END], PERIODS_PER_YEAR) for column in returns]
        for key, label in METRICS.items():
            values = " | ".join(format_metric(key, row[key]) for row in metrics)
            print(f"| {label} | {values} |")
        print()


if __name__ == "__main__":
    main()
