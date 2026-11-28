"""portfolio.py: 배분(균등/역변동성/리스크 패리티), 리밸런싱 주기, 비용 반영, 룩어헤드 없음, CLI."""

import warnings

import numpy as np
import pandas as pd
import pytest

import run as cli
from quant.data import closes_panel, generate_synthetic_universe
from quant.engine import BacktestConfig, run_backtest
from quant.portfolio import (
    ALLOCATIONS,
    REBALANCES,
    CloseOnlyWarning,
    allocation_weights,
    book_config,
    build_sleeves,
    portfolio_fee_sensitivity,
    rebalance_flags,
    risk_parity_weights,
    run_portfolio,
    uses_high_low,
)
from quant.research import run_strategy
from quant.strategies import Strategy, get_strategy

CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.05, holding_cost_side="both",
                     market="stock")


class AlwaysLong(Strategy):
    """테스트용 (레지스트리에 등록하지 않음): 항상 100% 롱."""

    name = "_pf_always_long"
    default_params = {"size": 1.0}

    def generate(self, df):
        return pd.Series(float(self.p("size")), index=df.index)


@pytest.fixture
def panel() -> pd.DataFrame:
    return closes_panel(generate_synthetic_universe(list("ABC"), n_bars=700, seed=5))


# ---------------------------------------------------------------------------
# 리밸런싱 주기
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_rebalance_flags_period_changes(tz):
    idx = pd.bdate_range("2024-01-01", "2024-06-28", tz=tz)
    daily = rebalance_flags(idx, "daily")
    weekly = rebalance_flags(idx, "weekly")
    monthly = rebalance_flags(idx, "monthly")
    assert daily.all()
    assert monthly.sum() == 6  # 1~6월
    assert monthly.iloc[0] and monthly[idx[idx.month == 2][0]]
    assert weekly.sum() == len(set(zip(idx.isocalendar().year, idx.isocalendar().week)))
    assert (idx[weekly.to_numpy()].day_of_week == 0).all()  # 영업일 데이터: 주 첫 바 = 월요일
    assert monthly.sum() < weekly.sum() < daily.sum()


def test_rebalance_flags_rejects_unknown_freq():
    with pytest.raises(ValueError):
        rebalance_flags(pd.bdate_range("2024-01-01", periods=5), "yearly")


# ---------------------------------------------------------------------------
# 배분 알고리즘
# ---------------------------------------------------------------------------
def test_risk_parity_equalizes_risk_contributions():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 4)) * np.array([0.01, 0.02, 0.03, 0.05])
    a[:, 1] += 0.5 * a[:, 0]  # 상관 부여
    cov = np.cov(a.T)
    w = risk_parity_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    rc = w * (cov @ w)
    assert rc / rc.sum() == pytest.approx(np.full(4, 0.25), abs=1e-6)


def test_risk_parity_uncorrelated_equals_inverse_vol_and_single_asset():
    vols = np.array([0.01, 0.02, 0.04])
    w = risk_parity_weights(np.diag(vols**2))
    assert w == pytest.approx((1 / vols) / (1 / vols).sum(), rel=1e-6)
    assert risk_parity_weights(np.array([[0.04]])) == pytest.approx([1.0])


def test_allocation_weights_methods():
    rng = np.random.default_rng(1)
    win = pd.DataFrame(rng.normal(size=(120, 3)) * [0.01, 0.02, 0.04], columns=list("xyz"))
    assert allocation_weights(win, "equal") == pytest.approx([1 / 3] * 3)
    iv = allocation_weights(win, "inv_vol")
    sd = win.std().to_numpy()
    assert iv == pytest.approx((1 / sd) / (1 / sd).sum())
    assert iv[0] > iv[1] > iv[2]
    rp = allocation_weights(win, "risk_parity")
    assert rp.sum() == pytest.approx(1.0)
    rc = rp * (win.cov().to_numpy() @ rp)
    assert rc / rc.sum() == pytest.approx(np.full(3, 1 / 3), abs=1e-6)


@pytest.mark.parametrize("method", ["inv_vol", "risk_parity"])
def test_flat_sleeve_gets_zero_and_rest_renormalized(method):
    rng = np.random.default_rng(2)
    win = pd.DataFrame({"a": rng.normal(size=100) * 0.01, "flat": 0.0, "b": rng.normal(size=100) * 0.02})
    w = allocation_weights(win, method)
    assert w[1] == 0.0
    assert w.sum() == pytest.approx(1.0)
    assert (allocation_weights(win[["flat"]], method) == 0).all()  # 활성 sleeve 없음 → 현금


def test_allocation_rejects_unknown_method():
    with pytest.raises(ValueError):
        allocation_weights(pd.DataFrame({"a": [0.0, 0.1]}), "kelly")


# ---------------------------------------------------------------------------
# sleeve / 엔진 일치
# ---------------------------------------------------------------------------
def test_sleeves_are_per_symbol_for_single_asset_and_one_for_multi_asset(stock_panel):
    sl = build_sleeves(stock_panel, ["sma_cross", "xsec_momentum"], "stock")
    assert list(sl) == [f"sma_cross@{c}" for c in stock_panel.columns] + ["xsec_momentum"]
    for _, panel in sl.values():
        assert panel.index.equals(stock_panel.index) and list(panel.columns) == list(stock_panel.columns)
        assert np.isfinite(panel.to_numpy()).all()
    only_a = sl["sma_cross@A"][1]
    assert (only_a.drop(columns="A") == 0).all().all()


def test_duplicate_strategies_get_unique_sleeve_names(panel):
    sl = build_sleeves(panel, [get_strategy("sma_cross", fast=10, slow=50), get_strategy("sma_cross")])
    assert len(sl) == 2 * panel.shape[1]
    assert "sma_cross@A#2" in sl


def test_single_multi_asset_sleeve_matches_run_strategy(stock_panel):
    """xsec_momentum 하나만 담은 포트폴리오 = xsec_momentum을 엔진에 직접 넣은 결과 (비용 포함)."""
    strat = get_strategy("xsec_momentum", lookback=120, skip=10, top_n=2)
    pr = run_portfolio(stock_panel, [strat], CFG, "equal", "monthly")
    ref = run_strategy(stock_panel, strat, CFG)
    pd.testing.assert_series_equal(pr.result.returns, ref.returns, rtol=1e-9, atol=1e-12, check_names=False)
    assert pr.result.trading_costs.sum() > 0


def test_single_symbol_single_sleeve_matches_engine(stock_panel):
    one = stock_panel[["A"]]
    one.attrs.update(stock_panel.attrs)
    strat = get_strategy("sma_cross", fast=10, slow=40)
    pr = run_portfolio(one, [strat], CFG, "equal", "weekly")
    frame = pd.DataFrame({"close": one["A"]})  # sma_cross는 종가만 쓴다
    ref = run_backtest(one, strat.generate(frame), CFG)
    pd.testing.assert_series_equal(pr.result.returns, ref.returns, rtol=1e-9, atol=1e-12, check_names=False)


# ---------------------------------------------------------------------------
# 리밸런싱/드리프트
# ---------------------------------------------------------------------------
def test_equal_weight_drifts_between_rebalances_and_resets_on_schedule(panel):
    sub = panel[["A", "B"]]
    sub.attrs.update(panel.attrs)
    monthly = run_portfolio(sub, [AlwaysLong()], CFG, "equal", "monthly")
    daily = run_portfolio(sub, [AlwaysLong()], CFG, "equal", "daily")
    flags = rebalance_flags(sub.index, "monthly")
    sa, sb = monthly.shares["_pf_always_long@A"], monthly.shares["_pf_always_long@B"]

    assert np.allclose(daily.shares.to_numpy(), 0.5)
    assert np.allclose(sa + sb, 1.0)
    assert np.allclose(sa[flags], 0.5)  # 리밸런싱 바에서는 정확히 1/2
    # 직전 리밸런싱 바 i0 이후: 상대 자본 = 가격 비율 (항상 롱 → sleeve 자본 = 종목 가격)
    pos = np.flatnonzero(flags.to_numpy())
    i0 = pos[1]
    nxt = pos[2]
    for i in range(i0 + 1, nxt):
        ga, gb = sub["A"].iloc[i] / sub["A"].iloc[i0], sub["B"].iloc[i] / sub["B"].iloc[i0]
        assert sa.iloc[i] == pytest.approx(ga / (ga + gb))
    assert not np.allclose(sa.iloc[i0 + 1:nxt], 0.5)
    assert len(monthly.rebalance_dates) == flags.sum()
    assert len(daily.rebalance_dates) == len(sub)
    # 일 리밸런싱은 드리프트가 없어 월 리밸런싱보다 포지션 변화(회전율)가 일정 수준 이상 다르다
    assert not np.allclose(monthly.result.positions.to_numpy(), daily.result.positions.to_numpy())


def test_inverse_vol_weights_follow_sleeve_volatility(panel):
    pr = run_portfolio(panel, [AlwaysLong()], CFG, "inv_vol", "monthly", vol_window=60)
    rets = pr.sleeve_returns
    flags = rebalance_flags(rets.index, "monthly").to_numpy()
    i = np.flatnonzero(flags)[5]  # 충분한 이력 이후 리밸런싱 바
    sd = rets.iloc[i + 1 - 60:i + 1].std(ddof=1)
    expected = (1 / sd) / (1 / sd).sum()
    assert pr.shares.iloc[i].to_numpy() == pytest.approx(expected.to_numpy())


@pytest.mark.parametrize("allocation", ["inv_vol", "risk_parity"])
def test_vol_based_allocation_is_in_cash_until_window_is_filled(panel, allocation):
    pr = run_portfolio(panel, [AlwaysLong()], CFG, allocation, "daily", vol_window=40)
    assert (pr.shares.iloc[:39] == 0).all().all()
    assert (pr.result.targets.iloc[:39] == 0).all().all()
    assert pr.shares.iloc[39:].sum(axis=1).round(9).eq(1.0).all()
    assert pr.rebalance_dates[0] == panel.index[39]


# ---------------------------------------------------------------------------
# 비용 / 레버리지
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("allocation", ALLOCATIONS)
@pytest.mark.parametrize("rebalance", list(REBALANCES))
def test_costs_are_charged_on_combined_book(stock_panel, allocation, rebalance):
    strategies = ["sma_cross", "ts_momentum", "xsec_momentum"]
    free = BacktestConfig(market="stock")
    pr = run_portfolio(stock_panel, strategies, CFG, allocation, rebalance)
    pr0 = run_portfolio(stock_panel, strategies, free, allocation, rebalance)
    r = pr.result
    # 가격 손익(gross)은 비용과 무관하게 동일하고, 순수익 = gross − 거래비용 − 보유비용
    assert r.gross_returns.to_numpy() == pytest.approx(pr0.result.gross_returns.to_numpy())
    assert r.returns.to_numpy() == pytest.approx((r.gross_returns - r.trading_costs - r.holding_costs).to_numpy())
    assert r.trading_costs.sum() == pytest.approx(r.turnover.sum() * CFG.cost_rate)
    assert r.trading_costs.sum() > 0 and r.holding_costs.sum() > 0
    assert r.equity.iloc[-1] < pr0.result.equity.iloc[-1]
    assert pr0.result.trading_costs.sum() == 0
    assert np.isfinite(r.returns).all() and (r.equity > 0).all()


def test_fee_sensitivity_is_monotonic(stock_panel):
    pr = run_portfolio(stock_panel, ["sma_cross", "xsec_momentum"], CFG, "inv_vol", "weekly")
    df = portfolio_fee_sensitivity(stock_panel, pr, CFG)
    assert list(df["cost_mult"]) == [1.0, 2.0, 3.0]
    assert df["total_return"].is_monotonic_decreasing
    assert df["total_return"].iloc[0] == pytest.approx(pr.result.equity.iloc[-1] - 1)


@pytest.mark.parametrize("allocation", ALLOCATIONS)
def test_gross_exposure_respects_strategy_leverage_caps(stock_panel, allocation):
    """합산 상한 = max(cfg 상한, max_leverage 파라미터를 가진 전략 상한). 파라미터 없는 전략만이면 cfg 상한."""
    cfg = BacktestConfig(fee_bps=1, slippage_bps=1, market="stock", max_leverage=1.0)
    plain = [get_strategy("sma_cross", allow_short=True), "xsec_momentum"]
    pr = run_portfolio(stock_panel, plain, cfg, allocation, "weekly")
    assert pr.result.gross_exposure.max() <= 1.0 + 1e-9

    mixed = [get_strategy("ts_momentum", allow_short=True), *plain]
    assert book_config(cfg, mixed).max_leverage == 2.0
    assert book_config(cfg, plain).max_leverage == 1.0
    pr = run_portfolio(stock_panel, mixed, cfg, allocation, "weekly")
    assert pr.result.gross_exposure.max() <= 2.0 + 1e-9
    capped = [get_strategy("ts_momentum", allow_short=True, max_leverage=1.0), *plain]
    pr = run_portfolio(stock_panel, capped, cfg, allocation, "weekly")
    assert pr.result.gross_exposure.max() <= 1.0 + 1e-9


def test_single_ts_momentum_sleeve_matches_run_strategy(stock_panel):
    """max_leverage=2 전략의 sleeve도 cfg 상한(1.0)에 잘리지 않고 run_strategy와 같은 결과를 낸다."""
    one = stock_panel[["A"]]
    one.attrs.update(stock_panel.attrs)
    strat = get_strategy("ts_momentum")
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.05, market="stock", max_leverage=1.0)
    pr = run_portfolio(one, [strat], cfg, "equal", "monthly")
    ref_data = pd.DataFrame({"close": one["A"]})
    ref_data.attrs.update(one.attrs)
    ref = run_strategy(ref_data, strat, cfg)
    assert ref.gross_exposure.max() > 1.0 + 1e-6  # 테스트가 의미 있으려면 실제로 1배를 넘어야 한다
    pd.testing.assert_series_equal(pr.result.returns, ref.returns, rtol=1e-9, atol=1e-12, check_names=False)
    assert pr.result.positions.to_numpy() == pytest.approx(ref.positions.to_numpy(), abs=1e-12)


@pytest.mark.parametrize("allocation", ["equal", "inv_vol"])
def test_executed_exposure_matches_shares_times_sleeve_targets(stock_panel, allocation):
    """엔진이 합산 포지션을 비례 축소하지 않는다 → 집행 목표 = Σ shares_k × sleeve 목표."""
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, market="stock", max_leverage=1.0)
    strategies = [get_strategy("ts_momentum"), get_strategy("sma_cross"), "xsec_momentum"]
    pr = run_portfolio(stock_panel, strategies, cfg, allocation, "weekly", vol_window=40)
    sleeves = build_sleeves(stock_panel, strategies, "stock")
    expected = sum(panel.mul(pr.shares[name], axis=0) for name, (_, panel) in sleeves.items())
    assert pr.result.gross_exposure.max() > 1.0 + 1e-6  # 상한 1.0이었다면 잘렸을 구간이 있다
    pd.testing.assert_frame_equal(pr.result.targets, expected, rtol=1e-9, atol=1e-12, check_freq=False)
    # sleeve별 실현 기여: sleeve 자체 gross 수익에 share를 곱해 더한 것이 합산 gross와 (드리프트 정의상) 일치
    lagged = pr.shares.shift(1).fillna(0.0)
    assert (lagged * pr.sleeve_returns).sum(axis=1).to_numpy() == pytest.approx(
        pr.result.gross_returns.to_numpy(), abs=1e-12)


def test_fee_sensitivity_does_not_reclip_leveraged_book(stock_panel):
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, market="stock", max_leverage=1.0)
    pr = run_portfolio(stock_panel, ["ts_momentum", "sma_cross"], cfg, "equal", "weekly")
    assert pr.result.gross_exposure.max() > 1.0 + 1e-6
    df = portfolio_fee_sensitivity(stock_panel, pr, cfg)
    assert df["total_return"].iloc[0] == pytest.approx(pr.result.equity.iloc[-1] - 1)


# ---------------------------------------------------------------------------
# 룩어헤드 없음
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("allocation", ALLOCATIONS)
@pytest.mark.parametrize("rebalance", list(REBALANCES))
def test_no_lookahead_truncation_and_future_perturbation(stock_panel, allocation, rebalance):
    strategies = ["sma_cross", "ts_momentum", "xsec_momentum"]
    kw = dict(strategies=strategies, cfg=CFG, allocation=allocation, rebalance=rebalance, vol_window=40)
    full = run_portfolio(stock_panel, **kw)
    rng = np.random.default_rng(7)
    for t in (300, 430, 611):
        cut = stock_panel.iloc[:t + 1].copy()
        cut.attrs.update(stock_panel.attrs)
        part = run_portfolio(cut, **kw)
        pd.testing.assert_frame_equal(part.result.targets, full.result.targets.iloc[:t + 1], rtol=1e-9, atol=1e-12)
        pd.testing.assert_frame_equal(part.shares, full.shares.iloc[:t + 1], rtol=1e-9, atol=1e-12)

        shock = stock_panel.copy()
        shock.attrs.update(stock_panel.attrs)
        shock.iloc[t + 1:] = shock.iloc[t + 1:] * rng.uniform(0.3, 3.0, size=shock.iloc[t + 1:].shape)
        pert = run_portfolio(shock, **kw)
        pd.testing.assert_frame_equal(pert.result.targets.iloc[:t + 1], full.result.targets.iloc[:t + 1],
                                      rtol=1e-9, atol=1e-12)
        # 체결은 한 바 뒤이므로 t+1 바의 포지션까지도 t 이전 정보만 반영한다
        pd.testing.assert_frame_equal(pert.result.positions.iloc[:t + 2], full.result.positions.iloc[:t + 2],
                                      rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def test_input_validation(stock_panel):
    with pytest.raises(ValueError, match="배분"):
        run_portfolio(stock_panel, ["sma_cross"], CFG, allocation="kelly")
    with pytest.raises(ValueError, match="리밸런싱"):
        run_portfolio(stock_panel, ["sma_cross"], CFG, rebalance="yearly")
    with pytest.raises(ValueError, match="vol_window"):
        run_portfolio(stock_panel, ["sma_cross"], CFG, vol_window=1)
    with pytest.raises(ValueError, match="전략"):
        run_portfolio(stock_panel, [], CFG)
    with pytest.raises(ValueError):
        run_portfolio(stock_panel["A"], ["sma_cross"], CFG)  # Series는 패널이 아님
    crypto = stock_panel.copy()
    crypto.attrs["market"] = "crypto"
    with pytest.raises(ValueError, match="xsec_momentum"):
        run_portfolio(crypto, ["xsec_momentum"], BacktestConfig(market="crypto"))


def test_late_listing_symbol_is_flat_before_listing(stock_panel):
    p = stock_panel.copy()
    p.attrs.update(stock_panel.attrs)
    p.iloc[:300, p.columns.get_loc("G")] = np.nan
    pr = run_portfolio(p, ["sma_cross"], CFG, "equal", "monthly")
    assert (pr.result.targets["G"].iloc[:300] == 0).all()
    assert np.isfinite(pr.result.returns).all()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_portfolio_runs_and_writes_report(tmp_path, capsys):
    out = tmp_path / "pf.html"
    path = cli.main(["portfolio", "--source", "synthetic", "--asset-class", "stock", "--symbols", "AAA,BBB,CCC",
                     "--bars", "700", "--strategies", "sma_cross,xsec_momentum", "--allocation", "risk_parity",
                     "--rebalance", "weekly", "--vol-window", "40", "--param", "sma_cross.fast=10",
                     "--param", "xsec_momentum.lookback=120", "--out", str(out)])
    assert path == out and out.exists()
    text = out.read_text(encoding="utf-8")
    assert "portfolio[risk_parity/weekly]" in text
    assert "비용 민감도" in text
    stdout = capsys.readouterr().out
    assert "sleeve 4개" in stdout  # sma_cross × 3종목 + xsec_momentum


@pytest.mark.parametrize("source,asset_class", [("synthetic", "crypto")])
def test_cli_portfolio_crypto_synthetic(tmp_path, source, asset_class):
    out = tmp_path / "pfc.html"
    cli.main(["portfolio", "--source", source, "--asset-class", asset_class, "--symbols", "BTC,ETH",
              "--bars", "500", "--strategies", "ts_momentum,donchian", "--allocation", "inv_vol",
              "--rebalance", "monthly", "--out", str(out)])
    assert out.exists()


def test_cli_portfolio_rejects_bad_input(tmp_path):
    base = ["portfolio", "--source", "synthetic", "--asset-class", "stock", "--symbols", "AAA,BBB", "--bars", "300",
            "--out", str(tmp_path / "x.html")]
    with pytest.raises(SystemExit):
        cli.main([*base, "--strategies", "nope"])
    with pytest.raises(SystemExit):
        cli.main([*base, "--strategies", "sma_cross", "--param", "fast=20"])  # 전략. 접두 없음
    with pytest.raises(SystemExit):
        cli.main([*base, "--strategies", "sma_cross", "--param", "ts_momentum.window=5"])
    with pytest.raises(SystemExit):
        cli.main([*base, "--strategies", "sma_cross", "--allocation", "kelly"])
    with pytest.raises(SystemExit):  # 크립토 시장에서 주식 전용 전략
        cli.main(["portfolio", "--source", "synthetic", "--asset-class", "crypto", "--symbols", "AAA,BBB",
                  "--bars", "300", "--strategies", "xsec_momentum", "--out", str(tmp_path / "y.html")])


def test_existing_subcommands_still_require_strategy():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["backtest"])
    args = cli.build_parser().parse_args(["backtest", "--strategy", "sma_cross", "--param", "fast=5"])
    assert args.strategy == "sma_cross" and args.param == ["fast=5"]


# ---------------------------------------------------------------------------
# 종가 패널 변형 경고 (high/low가 필요한 전략)
# ---------------------------------------------------------------------------
def test_uses_high_low_detects_donchian_only(stock_panel):
    c = stock_panel["A"].dropna()
    assert uses_high_low(get_strategy("donchian"), c)
    for name in ("sma_cross", "rsi_reversion", "bollinger", "ts_momentum", "xsec_momentum"):
        assert not uses_high_low(get_strategy(name), c), name


def test_run_portfolio_warns_and_records_close_only_strategies(stock_panel):
    with pytest.warns(CloseOnlyWarning, match="donchian"):
        pr = run_portfolio(stock_panel, ["donchian", "sma_cross"], CFG, "equal", "monthly")
    assert pr.close_only_strategies == ["donchian"]


def test_no_warning_for_close_only_safe_strategies(stock_panel, recwarn):
    pr = run_portfolio(stock_panel, ["sma_cross", "xsec_momentum"], CFG, "equal", "monthly")
    assert pr.close_only_strategies == []
    assert not [w for w in recwarn if issubclass(w.category, CloseOnlyWarning)]


def test_cli_portfolio_flags_close_channel_variant(tmp_path, capsys):
    out = tmp_path / "don.html"
    with warnings.catch_warnings():
        warnings.simplefilter("error", CloseOnlyWarning)  # CLI가 라이브러리 경고를 중복으로 내보내지 않는다
        cli.main(["portfolio", "--source", "synthetic", "--asset-class", "stock", "--symbols", "AAA,BBB",
                  "--bars", "400", "--strategies", "donchian,sma_cross", "--out", str(out)])
    stdout = capsys.readouterr().out
    assert "[경고]" in stdout and "종가 채널 변형" in stdout and "donchian" in stdout
    html_text = out.read_text(encoding="utf-8")
    assert "종가 채널 변형" in html_text and "입력 변형" in html_text


def test_cli_portfolio_no_variant_notice_without_high_low_strategies(tmp_path, capsys):
    out = tmp_path / "plain.html"
    cli.main(["portfolio", "--source", "synthetic", "--asset-class", "stock", "--symbols", "AAA,BBB",
              "--bars", "400", "--strategies", "sma_cross", "--out", str(out)])
    assert "[경고]" not in capsys.readouterr().out
    assert "종가 채널 변형" not in out.read_text(encoding="utf-8")
