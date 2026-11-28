"""모든 전략/리서치/리포트/CLI가 합성 데이터에서 오류 없이 동작하는지."""

import numpy as np
import pandas as pd
import pytest

import run as cli
from quant.data import generate_synthetic, load_csv
from quant.engine import BacktestConfig, buy_and_hold
from quant.report import DISCLAIMER, build_report
from quant.research import (fee_sensitivity, grid_search, oos_fee_sensitivity, prices_of,
                            run_strategy, walk_forward)
from quant.strategies import REGISTRY, Strategy, get_strategy, register

CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1)


@pytest.mark.parametrize("name", [n for n, c in REGISTRY.items() if not c.multi_asset])
@pytest.mark.parametrize("market", ["crypto", "stock"])
def test_single_asset_strategies_run(name, market):
    df = generate_synthetic(n_bars=900, market=market, seed=11)
    strat = get_strategy(name)
    res = run_strategy(df, strat, CFG)
    assert len(res.returns) == len(df)
    assert np.isfinite(res.returns).all()
    assert res.positions.abs().max().max() <= max(1.0, strat.max_leverage) + 1e-9
    assert (res.equity > 0).all()


@pytest.mark.parametrize("name", [n for n, c in REGISTRY.items() if c.multi_asset])
def test_multi_asset_strategies_run(name, stock_panel):
    res = run_strategy(stock_panel, get_strategy(name), CFG)
    assert np.isfinite(res.returns).all()
    assert res.positions.abs().sum(axis=1).max() <= 1 + 1e-9
    assert len(res.trades) > 0


def test_short_variants(crypto_df):
    for name in ("sma_cross", "donchian", "rsi_reversion", "bollinger", "ts_momentum"):
        res = run_strategy(crypto_df, get_strategy(name, allow_short=True), CFG)
        assert (res.positions.iloc[:, 0] < 0).any(), name


def test_registry_extension(crypto_df):
    @register
    class AlwaysLong(Strategy):
        name = "_test_always_long"
        default_params = {"size": 1.0}

        def generate(self, df):
            return pd.Series(self.p("size"), index=df.index)

    try:
        res = run_strategy(crypto_df, get_strategy("_test_always_long", size=0.5), CFG)
        assert res.positions.iloc[1:, 0].eq(0.5).all()
        with pytest.raises(ValueError):
            get_strategy("_test_always_long", bogus=1)
    finally:
        REGISTRY.pop("_test_always_long")


def test_grid_search_constraint(crypto_df):
    gs = grid_search(crypto_df, "sma_cross", {"fast": [10, 50, 100], "slow": [50, 100]}, CFG,
                     constraint="fast < slow")
    assert len(gs) == 3  # (10,50), (10,100), (50,100)
    assert (gs["fast"] < gs["slow"]).all()
    assert {"sharpe", "cagr", "max_drawdown", "n_trades"} <= set(gs.columns)


def test_walk_forward_and_report(crypto_df, tmp_path):
    wf = walk_forward(crypto_df, "sma_cross", {"fast": [10, 20], "slow": [50, 100]}, CFG,
                      train_days=365, test_days=120, constraint="fast < slow")
    assert len(wf.windows) >= 3
    # OOS는 첫 학습 구간 이후부터 시작
    assert wf.oos.returns.index[0] >= wf.windows["train_end"].iloc[0]
    # 각 창의 OOS 구간은 겹치지 않고 연속
    assert (wf.windows["train_end"].iloc[1:].to_numpy() == wf.windows["test_end"].iloc[:-1].to_numpy()).all()
    fee = oos_fee_sensitivity(wf, CFG)
    assert list(fee["cost_mult"]) == [1.0, 2.0, 3.0]
    assert fee["total_return"].is_monotonic_decreasing
    path = build_report("wf", wf.oos, wf.benchmark, {"a": 1}, tmp_path / "wf.html",
                        fee_df=fee, wf_windows=wf.windows)
    text = path.read_text(encoding="utf-8")
    assert DISCLAIMER in text and "data:image/png;base64," in text


def test_walk_forward_uses_warmup_before_test_start(crypto_df):
    """검증 구간 첫 바부터 신호가 있어야 한다 (학습 구간 데이터로 지표 워밍업)."""
    wf = walk_forward(crypto_df, "sma_cross", {"fast": [20], "slow": [200]}, CFG,
                      train_days=300, test_days=200)
    first_test = wf.windows["train_end"].iloc[0]
    full = get_strategy("sma_cross", fast=20, slow=200).generate(crypto_df)
    seg = wf.target.loc[first_test:wf.windows["test_end"].iloc[0] - pd.Timedelta(seconds=1)]
    pd.testing.assert_series_equal(seg, full.loc[seg.index], check_names=False)


def test_fee_sensitivity_and_full_report(crypto_df, tmp_path):
    strat = get_strategy("donchian", entry=20, exit=10)
    fee = fee_sensitivity(crypto_df, strat, CFG)
    assert fee["total_return"].is_monotonic_decreasing
    gs = grid_search(crypto_df, "donchian", {"entry": [20, 55], "exit": [10, 20]}, CFG)
    res = run_strategy(crypto_df, strat, CFG)
    bh = buy_and_hold(prices_of(crypto_df))
    path = build_report("t", res, bh, {"x": "y"}, tmp_path / "r.html", grid_df=gs,
                        grid_keys=["entry", "exit"], fee_df=fee)
    text = path.read_text(encoding="utf-8")
    assert DISCLAIMER in text
    assert text.count("data:image/png;base64,") == 5  # 자산, DD, 포지션, 월별, 그리드


def test_csv_loader_roundtrip(crypto_df, tmp_path):
    p = tmp_path / "x.csv"
    crypto_df.to_csv(p)
    df = load_csv(p, market="crypto")
    pd.testing.assert_frame_equal(df, crypto_df, check_freq=False)
    assert str(df.index.tz) == "UTC"


@pytest.mark.parametrize("argv", [
    ["backtest", "--strategy", "sma_cross", "--param", "fast=20", "--param", "slow=100", "--fee-bps", "4"],
    ["optimize", "--strategy", "donchian", "--grid", "entry=20,55,100", "--grid", "exit=10,20",
     "--asset-class", "stock"],
    ["walkforward", "--strategy", "ts_momentum", "--train", "730", "--test", "180"],
    ["backtest", "--strategy", "xsec_momentum", "--asset-class", "stock", "--symbols", "A,B,C,D,E"],
])
def test_cli_synthetic(argv, tmp_path):
    out = tmp_path / "r.html"
    path = cli.main([*argv, "--source", "synthetic", "--bars", "1500", "--out", str(out)])
    assert path.exists() and DISCLAIMER in path.read_text(encoding="utf-8")
