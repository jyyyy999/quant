"""BacktestConfig.execution = "next_open" (바 t 종가 신호 → 바 t+1 시가 체결) 손계산 테스트와
execution="close" 기본값이 기존 결과와 비트 단위로 같은지 확인하는 테스트."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import run as cli
from quant.data import closes_panel, generate_synthetic_universe
from quant.engine import BacktestConfig, extract_trades, infer_periods_per_year, run_backtest
from quant.portfolio import portfolio_fee_sensitivity, run_portfolio
from quant.research import fee_sensitivity, oos_fee_sensitivity, run_strategy, walk_forward
from quant.research.matrix import load_config, load_series, read_oos_returns, run_matrix
from quant.strategies import get_strategy

C = 0.001  # 편도 비용 (fee 8bps + slippage 2bps)
COST = BacktestConfig(fee_bps=8, slippage_bps=2, periods_per_year=252, market="stock", execution="next_open")
FREE = dataclasses.replace(COST, fee_bps=0.0, slippage_bps=0.0)
IDX = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")


def ohlc(opens, closes, index=IDX):
    opens, closes = np.asarray(opens, float), np.asarray(closes, float)
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes),
                         "close": closes}, index=index[:len(closes)])


# ---------------------------------------------------------------------------
# 손계산: 진입 → 부분 축소 → 전량 청산
# ---------------------------------------------------------------------------
OPEN = [100.0, 105.0, 104.0, 100.0, 126.0, 90.0]
CLOSE = [100.0, 110.0, 99.0, 120.0, 108.0, 100.0]
TARGET = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0]   # t0 종가 진입 신호, t1 절반 축소, t2 전량 청산


def test_entry_partial_reduce_full_exit_by_hand():
    res = run_backtest(ohlc(OPEN, CLOSE), pd.Series(TARGET, index=IDX), COST)
    g = [0.0,
         110 / 105 - 1,                                        # t1: 시가 105에 1.0 진입, 장중만 받음
         (104 / 110) * (1 + 0.5 * (99 / 104 - 1)) - 1,         # t2: 1.0이 밤사이 갭, 0.5가 장중
         0.5 * (100 / 99 - 1),                                 # t3: 0.5가 밤사이 갭, 시가에 청산 → 장중 0
         0.0, 0.0]
    cost = [0.0, 1.0 * C, 0.5 * C, 0.5 * C, 0.0, 0.0]          # 시가 체결 바에 회전율 × 편도비용
    np.testing.assert_allclose(res.gross_returns.to_numpy(), g, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res.trading_costs.to_numpy(), cost, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res.returns.to_numpy(), np.array(g) - np.array(cost), rtol=0, atol=1e-15)
    np.testing.assert_allclose(res.equity.to_numpy(), np.cumprod(1 + np.array(g) - np.array(cost)), rtol=1e-14)
    assert res.positions.iloc[:, 0].tolist() == [0.0, 1.0, 0.5, 0.0, 0.0, 0.0]
    assert res.turnover.tolist() == [0.0, 1.0, 0.5, 0.5, 0.0, 0.0]

    (trade,) = res.trades.to_dict("records")
    assert (trade["entry_time"], trade["exit_time"], trade["bars"]) == (IDX[1], IDX[3], 2)
    assert trade["holding_days"] == 2.0
    unit = (1 + (110 / 105 - 1) - C) * (99 / 104) * (104 / 110) * (100 / 99) * (1 - C) - 1
    assert trade["return"] == pytest.approx(unit, rel=1e-13)
    assert not trade["open"]


def test_full_exit_ignores_same_day_intraday_move():
    """시가에 전량 청산한 날의 장중 급등락은 포트폴리오 수익에 들어가지 않는다 (롱·숏 모두)."""
    opens = [100.0, 100.0, 100.0, 80.0]
    closes = [100.0, 100.0, 100.0, 160.0]   # t3: 시가 80 → 종가 160 (장중 +100%)
    for side in (1.0, -1.0):
        res = run_backtest(ohlc(opens, closes), pd.Series([0.0, side, 0.0, 0.0], index=IDX[:4]), FREE)
        assert res.positions.iloc[3, 0] == 0.0
        assert res.gross_returns.iloc[3] == pytest.approx(side * (80 / 100 - 1))  # 밤사이 갭만
        assert res.returns.iloc[3] == pytest.approx(side * -0.2)
        assert res.equity.iloc[-1] == pytest.approx(1 + side * -0.2)


def test_new_position_does_not_receive_overnight_gap():
    opens = [100.0, 150.0, 150.0]
    closes = [100.0, 151.5, 151.5]
    res = run_backtest(ohlc(opens, closes), pd.Series([1.0, 1.0, 1.0], index=IDX[:3]), FREE)
    assert res.gross_returns.iloc[1] == pytest.approx(151.5 / 150 - 1)  # +50% 갭은 진입 전


# ---------------------------------------------------------------------------
# 복리 결합: 시가 갭과 장중 수익률이 모두 큰 경우
# ---------------------------------------------------------------------------
def test_compounds_large_gap_and_intraday_by_hand():
    opens = [100.0, 100.0, 150.0]   # t2: 밤사이 +50%
    closes = [100.0, 100.0, 75.0]   # t2: 장중 −50%
    cfg = dataclasses.replace(FREE, max_leverage=2.0)
    res = run_backtest(ohlc(opens, closes), pd.Series([2.0, 0.5, 0.5], index=IDX[:3]), cfg)
    # t2: 이전 비중 2.0이 갭을, 새 비중 0.5가 장중을 받는다
    expected = (1 + 2.0 * 0.5) * (1 + 0.5 * -0.5) - 1
    assert expected == pytest.approx(0.5)
    assert res.gross_returns.iloc[2] == pytest.approx(expected, abs=1e-15)
    assert res.gross_returns.iloc[2] != pytest.approx(2.0 * 0.5 + 0.5 * -0.5)  # 단순 합(0.75)이 아니다

    # 비중이 그대로면 두 구간 복리 = 종가→종가 수익률
    same = run_backtest(ohlc(opens, closes), pd.Series([1.0, 1.0, 1.0], index=IDX[:3]), FREE)
    assert same.gross_returns.iloc[2] == pytest.approx(75 / 100 - 1, abs=1e-15)


# ---------------------------------------------------------------------------
# 다종목 리밸런싱 (opens= 인자) 과 비용 부과 시점
# ---------------------------------------------------------------------------
def test_rebalance_panel_by_hand():
    idx = IDX[:4]
    closes = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0], "B": [50.0, 45.0, 54.0, 60.0]}, index=idx)
    opens = pd.DataFrame({"A": [100.0, 100.0, 132.0, 110.0], "B": [50.0, 55.0, 45.0, 54.0]}, index=idx)
    target = pd.DataFrame({"A": [0.5, 1.0, 0.0, 0.0], "B": [0.5, 0.0, 1.0, 1.0]}, index=idx)
    res = run_backtest(closes, target, COST, opens=opens)
    gA = opens["A"] / closes["A"].shift(1) - 1
    gB = opens["B"] / closes["B"].shift(1) - 1
    iA, iB = closes["A"] / opens["A"] - 1, closes["B"] / opens["B"] - 1
    expected = [
        0.0,
        (1 + 0.5 * iA.iloc[1] + 0.5 * iB.iloc[1]) - 1,                                       # 진입
        (1 + 0.5 * gA.iloc[2] + 0.5 * gB.iloc[2]) * (1 + 1.0 * iA.iloc[2]) - 1,              # A로 리밸런싱
        (1 + 1.0 * gA.iloc[3]) * (1 + 1.0 * iB.iloc[3]) - 1,                                 # A→B 교체
    ]
    np.testing.assert_allclose(res.gross_returns.to_numpy(), expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res.turnover.to_numpy(), [0.0, 1.0, 1.0, 2.0])
    np.testing.assert_allclose(res.trading_costs.to_numpy(), [0.0, C, C, 2 * C], rtol=0, atol=1e-15)


def test_costs_are_charged_on_the_open_execution_bar():
    df = ohlc(OPEN, CLOSE)
    tgt = pd.Series([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], index=IDX)   # t2 종가 신호 → t3 시가 진입, t4 신호 → t5 시가 청산
    res = run_backtest(df, tgt, COST)
    assert res.trading_costs.to_numpy().tolist() == [0.0, 0.0, 0.0, C, 0.0, C]
    free = run_backtest(df, tgt, FREE)
    np.testing.assert_allclose((free.returns - res.returns).to_numpy(), [0, 0, 0, C, 0, C], rtol=0, atol=1e-15)
    assert res.trading_costs.sum() == pytest.approx(res.turnover.sum() * C)


def test_holding_cost_same_rule_as_close():
    df = ohlc(OPEN, CLOSE)
    tgt = pd.Series([1.0, -0.5, 0.0, 1.0, 1.0, 0.0], index=IDX)
    cfg = dataclasses.replace(COST, holding_cost_annual=0.2, holding_cost_side="both")
    a = run_backtest(df, tgt, cfg)
    b = run_backtest(df, tgt, dataclasses.replace(cfg, execution="close"))
    pd.testing.assert_series_equal(a.holding_costs, b.holding_costs)
    pd.testing.assert_frame_equal(a.positions, b.positions)


def test_no_gap_matches_close_execution():
    """시가 = 직전 종가(갭 없음)면 next_open과 close 결과가 같다."""
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))),
                      index=pd.date_range("2020-01-01", periods=300, tz="UTC"))
    df = pd.DataFrame({"open": close.shift(1).fillna(100.0), "high": close, "low": close, "close": close})
    tgt = pd.Series(rng.choice([-1.0, 0.0, 0.5, 1.0], 300), index=close.index)
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1)
    a = run_backtest(df, tgt, dataclasses.replace(cfg, execution="next_open"))
    b = run_backtest(df, tgt, cfg)
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(a.trades["return"].to_numpy(), b.trades["return"].to_numpy(), rtol=1e-12)


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def test_next_open_requires_open_prices(stock_df, stock_panel):
    tgt = pd.Series(1.0, index=stock_df.index)
    with pytest.raises(ValueError, match="시가가 필요"):
        run_backtest(stock_df["close"], tgt, COST)
    with pytest.raises(ValueError, match="시가가 필요"):
        run_backtest(stock_panel, pd.DataFrame(0.1, index=stock_panel.index, columns=stock_panel.columns), COST)
    with pytest.raises(ValueError, match="opens를 따로"):
        run_backtest(stock_df, tgt, COST, opens=stock_df["open"])
    broken = stock_df.copy()
    broken.iloc[10, broken.columns.get_loc("open")] = np.nan
    with pytest.raises(ValueError, match="유효한 시가"):
        run_backtest(broken, tgt, COST)
    with pytest.raises(ValueError, match="execution"):
        BacktestConfig(execution="next_close")


def test_series_with_opens_kwarg_matches_ohlcv(stock_df):
    tgt = pd.Series(np.sign(np.sin(np.arange(len(stock_df)) / 9)), index=stock_df.index)
    a = run_backtest(stock_df, tgt, COST)
    b = run_backtest(stock_df["close"], tgt, COST, opens=stock_df["open"])
    pd.testing.assert_series_equal(a.returns, b.returns)


# ---------------------------------------------------------------------------
# execution="close" 기본값 = 기존 결과 (비트 단위)
# ---------------------------------------------------------------------------
def _legacy_backtest(close: pd.Series, target: pd.Series, cfg: BacktestConfig):
    """이 변경 이전 engine.run_backtest의 단일 종목 계산을 그대로 옮긴 기준 구현."""
    market = close.attrs.get("market", cfg.market)
    name = "asset" if close.name is None else str(close.name)
    close = close.to_frame(name).astype(float)
    tgt = target.to_frame(name).reindex(close.index).astype(float).fillna(0.0)
    tgt = tgt.where(close.notna(), 0.0)
    gross = tgt.abs().sum(axis=1)
    tgt = tgt.mul((cfg.max_leverage / gross).where(gross > cfg.max_leverage, 1.0), axis=0)
    ppy = cfg.periods_per_year or infer_periods_per_year(close.index, market)
    pos = tgt.shift(1).fillna(0.0)
    asset_ret = close.pct_change(fill_method=None).fillna(0.0)
    gross_ret = (pos * asset_ret).sum(axis=1)
    turnover = pos.diff().abs().sum(axis=1)
    turnover.iloc[0] = pos.iloc[0].abs().sum()
    trading_cost = turnover * cfg.cost_rate
    if cfg.holding_cost_side == "long":
        exposure = pos.clip(lower=0).sum(axis=1)
    elif cfg.holding_cost_side == "short":
        exposure = (-pos.clip(upper=0)).sum(axis=1)
    else:
        exposure = pos.abs().sum(axis=1)
    holding_cost = exposure * cfg.holding_cost_annual / ppy
    net = gross_ret - trading_cost - holding_cost
    return net, (1.0 + net).cumprod(), extract_trades(pos, asset_ret, cfg, ppy)


@pytest.mark.parametrize("cfg", [
    BacktestConfig(),
    BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, max_leverage=2.0),
    BacktestConfig(fee_bps=1, slippage_bps=1, holding_cost_annual=0.01, holding_cost_side="short", market="stock"),
    BacktestConfig(fee_bps=10, slippage_bps=1, holding_cost_side="long", periods_per_year=365.0),
])
def test_close_execution_default_is_bit_identical(crypto_df, cfg):
    rng = np.random.default_rng(11)
    tgt = pd.Series(rng.choice([-1.5, -1.0, 0.0, 0.5, 1.0, 2.0], len(crypto_df)), index=crypto_df.index)
    assert cfg.execution == "close"
    explicit = dataclasses.replace(cfg, execution="close")
    net, equity, trades = _legacy_backtest(crypto_df["close"], tgt, cfg)
    for res in (run_backtest(crypto_df, tgt, cfg), run_backtest(crypto_df["close"], tgt, explicit),
                run_backtest(crypto_df, tgt, explicit, opens=crypto_df["open"] * 2)):  # close에서 opens는 무시
        assert res.returns.to_numpy().tobytes() == net.to_numpy().tobytes()
        assert res.equity.to_numpy().tobytes() == equity.to_numpy().tobytes()
        pd.testing.assert_frame_equal(res.trades, trades, check_exact=True)


def test_scaled_keeps_execution():
    assert COST.scaled(2.0) == dataclasses.replace(COST, fee_bps=16, slippage_bps=4)
    assert BacktestConfig(fee_bps=1).scaled(3.0) == BacktestConfig(fee_bps=3.0)


# ---------------------------------------------------------------------------
# research / portfolio / CLI / matrix 전달
# ---------------------------------------------------------------------------
def test_research_functions_use_next_open(stock_df):
    strat = get_strategy("sma_cross", fast=10, slow=40)
    cfg = BacktestConfig(fee_bps=1, slippage_bps=1, market="stock", periods_per_year=252, execution="next_open")
    res = run_strategy(stock_df, strat, cfg)
    direct = run_backtest(stock_df, strat.generate(stock_df), cfg)
    pd.testing.assert_series_equal(res.returns, direct.returns)
    close_res = run_strategy(stock_df, strat, dataclasses.replace(cfg, execution="close"))
    assert not np.allclose(res.returns.to_numpy(), close_res.returns.to_numpy())

    fee = fee_sensitivity(stock_df, strat, cfg)
    assert fee["total_return"].iloc[0] == pytest.approx(res.equity.iloc[-1] - 1)

    wf = walk_forward(stock_df, "sma_cross", {"fast": [10, 20], "slow": [40]}, cfg, 400, 200)
    assert wf.oos.config.execution == "next_open"
    oos_fee = oos_fee_sensitivity(wf, cfg)
    assert oos_fee["total_return"].iloc[0] == pytest.approx(wf.oos.equity.iloc[-1] - 1)
    assert len(wf.benchmark.returns) == len(wf.oos.returns)


def test_portfolio_next_open():
    frames = generate_synthetic_universe(list("ABC"), n_bars=400, seed=9)
    closes = closes_panel(frames)
    opens = pd.DataFrame({s: f["open"] for s, f in frames.items()})
    cfg = BacktestConfig(fee_bps=1, slippage_bps=1, market="stock", periods_per_year=252, execution="next_open")
    with pytest.raises(ValueError, match="opens"):
        run_portfolio(closes, ["sma_cross"], cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = run_portfolio(closes, ["sma_cross", "ts_momentum"], cfg, opens=opens)
        no_gap = run_portfolio(closes, ["sma_cross", "ts_momentum"], cfg, opens=closes.shift(1).fillna(closes))
        close_pr = run_portfolio(closes, ["sma_cross", "ts_momentum"], dataclasses.replace(cfg, execution="close"))
    assert pr.result.config.execution == "next_open"
    direct = run_backtest(closes, pr.result.targets, pr.result.config, opens=opens)
    pd.testing.assert_series_equal(pr.result.returns, direct.returns)
    np.testing.assert_allclose(no_gap.result.returns.to_numpy(), close_pr.result.returns.to_numpy(), atol=1e-12)
    fee = portfolio_fee_sensitivity(closes, pr, cfg, opens=opens)
    assert fee["total_return"].iloc[0] == pytest.approx(pr.result.equity.iloc[-1] - 1)


def test_cli_execution_option(tmp_path):
    parser = cli.build_parser()
    args = parser.parse_args(["backtest", "--source", "synthetic", "--asset-class", "stock", "--strategy",
                              "sma_cross", "--execution", "next_open"])
    data, _ = cli.load_data(args, False)
    cfg = cli.make_config(args, data)
    assert cfg.execution == "next_open"
    assert cli.source_label(args) == "synthetic+next_open"
    assert "시가 체결" in cli.settings_dict(args, cfg, "x")["체결 규칙"]
    default = parser.parse_args(["backtest", "--strategy", "sma_cross"])
    assert default.execution == "close" and cli.source_label(default) == "synthetic"
    assert cli.make_config(default, cli.load_data(default, False)[0]).execution == "close"
    with pytest.raises(SystemExit):
        parser.parse_args(["ml", "--strategy", "ml_lgbm", "--execution", "next_open"])

    pf = parser.parse_args(["portfolio", "--source", "synthetic", "--asset-class", "stock", "--symbols", "A,B",
                            "--strategies", "sma_cross", "--execution", "next_open", "--bars", "300"])
    panel, _, opens = cli.load_panel(pf)
    assert opens is not None and opens.shape == panel.shape
    assert cli.load_panel(parser.parse_args(["portfolio", "--strategies", "sma_cross", "--bars", "300"]))[2] is None

    out = tmp_path / "r.html"
    cli.main(["backtest", "--source", "synthetic", "--asset-class", "stock", "--strategy", "sma_cross",
              "--bars", "600", "--execution", "next_open", "--out", str(out)])
    assert out.exists()


def test_matrix_execution_config(tmp_path):
    uni = tmp_path / "uni.txt"
    uni.write_text("AAA\n", encoding="utf-8")
    base = {"name": "t", "universe": str(uni), "data": {"source": "synthetic", "bars": 300},
            "intervals": ["1d"], "walkforward": {"train_days": 100, "test_days": 50},
            "costs": {"fee_bps": 4, "slippage_bps": 1, "holding_cost_annual": 0.0},
            "strategies": [{"name": "sma_cross", "param_grid": {"fast": [5, 10], "slow": [30]}}],
            "workers": 1, "results_dir": str(tmp_path / "res")}
    import yaml

    def load(**extra):
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump({**base, **extra}), encoding="utf-8")
        return load_config(p)

    assert load().execution == "close"
    cfg = load(execution="next_open")
    assert cfg.execution == "next_open" and cfg.source_label == "synthetic+next_open"
    with pytest.raises(ValueError, match="execution"):
        load(execution="open")

    run = run_matrix(cfg, verbose=False)
    row = run.matrix.iloc[0]
    df = load_series(cfg, "AAA", "1d")
    ppy = infer_periods_per_year(df.index, "crypto", "1d")
    df.attrs.update(market="crypto", periods_per_year=ppy)
    bc = BacktestConfig(fee_bps=4, slippage_bps=1, market="crypto", periods_per_year=ppy, execution="next_open")
    wf = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]}, bc, 100, 50, "fast < slow")
    got = read_oos_returns(run.run_dir, row["oos_returns_path"])
    np.testing.assert_allclose(got.to_numpy(), wf.oos.returns.to_numpy())
    close_wf = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]},
                            dataclasses.replace(bc, execution="close"), 100, 50, "fast < slow")
    assert not np.allclose(got.to_numpy(), close_wf.oos.returns.to_numpy())
