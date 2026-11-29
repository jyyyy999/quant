"""공개 API 고정 테스트.

이 테스트가 실패했다면 engine/metrics/strategies.base 의 공개 인터페이스가 바뀐 것이다.
의도한 변경이라면 기대값을 갱신하되, PR 설명에 명시하고 리뷰를 받을 것 (CONTRIBUTING.md 참고).
"""

import dataclasses
import inspect

from quant import engine, metrics
from quant.strategies import base

SIGNATURES = {
    engine.run_backtest: "(prices: 'pd.Series | pd.DataFrame', target: 'pd.Series | pd.DataFrame', "
                         "config: 'BacktestConfig | None' = None, funding: 'pd.Series | None' = None, "
                         "opens: 'pd.Series | pd.DataFrame | None' = None) -> 'BacktestResult'",
    engine.buy_and_hold: "(prices: 'pd.Series | pd.DataFrame', config: 'BacktestConfig | None' = None) "
                         "-> 'BacktestResult'",
    engine.infer_periods_per_year: "(index: 'pd.DatetimeIndex', market: 'str' = 'crypto', "
                                   "interval: 'str | None' = None) -> 'float'",
    engine.extract_trades: "(pos: 'pd.DataFrame', asset_ret: 'pd.DataFrame', cfg: 'BacktestConfig', "
                           "ppy: 'float', funding_rate: 'pd.Series | None' = None) -> 'pd.DataFrame'",
    metrics.compute_metrics: "(returns: 'pd.Series', periods_per_year: 'float', "
                             "positions: 'pd.DataFrame | pd.Series | None' = None, "
                             "trades: 'pd.DataFrame | None' = None) -> 'dict[str, float]'",
    metrics.result_metrics: "(res: 'BacktestResult') -> 'dict[str, float]'",
    metrics.compare_table: "(strategy: 'BacktestResult', benchmark: 'BacktestResult', "
                           "names: 'tuple[str, str]' = ('Strategy', 'Buy & Hold')) -> 'pd.DataFrame'",
    metrics.drawdown: "(equity: 'pd.Series') -> 'pd.Series'",
    metrics.max_drawdown_duration: "(equity: 'pd.Series') -> 'tuple[int, float]'",
    base.get_strategy: "(name: 'str', **params: 'Any') -> 'Strategy'",
    base.register: "(cls: 'type[Strategy]') -> 'type[Strategy]'",
}


def test_function_signatures_are_pinned():
    for fn, expected in SIGNATURES.items():
        assert str(inspect.signature(fn)) == expected, f"{fn.__module__}.{fn.__name__} 시그니처 변경"


def test_config_and_result_fields_are_pinned():
    assert [f.name for f in dataclasses.fields(engine.BacktestConfig)] == [
        "fee_bps", "slippage_bps", "holding_cost_annual", "holding_cost_side", "max_leverage",
        "periods_per_year", "market", "execution"]
    assert engine.BacktestConfig().execution == "close"
    assert engine.EXECUTIONS == ("close", "next_open")
    assert [f.name for f in dataclasses.fields(engine.BacktestResult)] == [
        "returns", "gross_returns", "trading_costs", "holding_costs", "equity", "positions", "targets",
        "turnover", "trades", "periods_per_year", "config"]


def test_engine_exports_are_pinned():
    assert engine.__all__ == ["BacktestConfig", "BacktestResult", "run_backtest", "buy_and_hold",
                              "infer_periods_per_year", "extract_trades", "DAYS_PER_YEAR", "EXECUTIONS"]


def test_metric_keys_are_pinned(crypto_df):
    import pandas as pd

    expected = ["total_return", "cagr", "annual_vol", "sharpe", "sortino", "max_drawdown",
                "mdd_duration_days", "calmar", "exposure", "n_trades", "win_rate", "profit_factor",
                "avg_trade_return"]
    assert list(metrics.METRIC_LABELS) == expected
    res = engine.run_backtest(crypto_df, pd.Series(1.0, index=crypto_df.index))
    assert list(metrics.result_metrics(res)) == expected
    assert list(res.trades.columns) == ["symbol", "direction", "entry_time", "exit_time", "bars",
                                        "holding_days", "avg_size", "return", "open"]


def test_strategy_interface_is_pinned():
    s = base.Strategy
    for attr in ("name", "default_params", "param_grid", "param_constraint", "multi_asset", "markets"):
        assert hasattr(s, attr), attr
    assert isinstance(inspect.getattr_static(s, "warmup_bars"), property)
    assert isinstance(inspect.getattr_static(s, "max_leverage"), property)
    assert "generate" in s.__abstractmethods__
    assert str(inspect.signature(s.generate)) == "(self, df: 'pd.DataFrame') -> 'pd.Series | pd.DataFrame'"
