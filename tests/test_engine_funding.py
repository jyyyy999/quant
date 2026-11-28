"""엔진의 펀딩비 시계열 반영 테스트 (run_backtest(funding=...)).

가격을 평평하게 두면 손익은 비용뿐이라 펀딩비 합계를 손으로 계산한 값과 직접 비교할 수 있다.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import run
from quant import data as qd
from quant.engine import BacktestConfig, run_backtest

CFG = BacktestConfig(periods_per_year=365)
T0 = pd.Timestamp("2024-01-01", tz="UTC")


def bars(step: str, n: int) -> pd.Series:
    """T0부터 step 간격 n개 바(시작 시각 인덱스)의 평평한 종가."""
    idx = pd.date_range(T0, periods=n, freq=step)
    return pd.Series(100.0, index=idx, name="close")


def settlements(n: int, rate=lambda k: (k + 1) * 1e-4) -> pd.Series:
    """T0부터 8시간마다 n번 정산. k번째(0부터) 정산 시각 = T0 + 8h×k, 펀딩비 = rate(k)."""
    idx = pd.date_range(T0, periods=n, freq="8h")
    return pd.Series([rate(k) for k in range(n)], index=idx, name="funding_rate")


def target_for(close: pd.Series, held: list[int], size: float = 1.0) -> pd.Series:
    """바 i를 *보유*하려면 target[i-1] = size 이므로, held(보유 바 번호)에 맞춰 target을 만든다."""
    t = pd.Series(0.0, index=close.index)
    for i in held:
        t.iloc[i - 1] = size
    return t


# ---------------------------------------------------------------------------
# funding=None 은 기존 결과와 완전히 동일
# ---------------------------------------------------------------------------
def _assert_same(a, b):
    pd.testing.assert_series_equal(a.returns, b.returns, check_exact=True)
    pd.testing.assert_series_equal(a.holding_costs, b.holding_costs, check_exact=True)
    pd.testing.assert_series_equal(a.trading_costs, b.trading_costs, check_exact=True)
    pd.testing.assert_series_equal(a.equity, b.equity, check_exact=True)
    pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)


def test_funding_none_is_identical_to_default(crypto_df):
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, max_leverage=2.0)
    target = np.sign(crypto_df["close"].diff(5)).fillna(0.0) * 1.5
    _assert_same(run_backtest(crypto_df, target, cfg), run_backtest(crypto_df, target, cfg, funding=None))


def test_zero_funding_is_identical_to_none(crypto_df):
    cfg = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1)
    target = np.sign(crypto_df["close"].diff(5)).fillna(0.0)
    idx = pd.date_range(crypto_df.index[0] - pd.Timedelta(days=2), crypto_df.index[-1] + pd.Timedelta(days=2),
                        freq="8h")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 커버리지 경고도 없어야 한다
        with_zero = run_backtest(crypto_df, target, cfg, funding=pd.Series(0.0, index=idx))
    _assert_same(run_backtest(crypto_df, target, cfg), with_zero)


# ---------------------------------------------------------------------------
# 손으로 계산한 합계
# ---------------------------------------------------------------------------
def test_daily_bars_sum_three_settlements_by_hand():
    close = bars("D", 6)
    target = target_for(close, held=[1, 2])  # 보유 바: 1/2일, 1/3일 (포지션 1.0)
    res = run_backtest(close, target, CFG, funding=settlements(20))
    # 바1 구간 (01-02 00:00, 01-03 00:00]: 01-02 08:00(k=4), 16:00(k=5), 01-03 00:00(k=6) → 5+6+7 = 18e-4
    # 바2 구간 (01-03 00:00, 01-04 00:00]: k=7,8,9 → 8+9+10 = 27e-4
    np.testing.assert_allclose(res.holding_costs.to_numpy(), [0, 18e-4, 27e-4, 0, 0, 0], atol=1e-15)
    # 가격 변동·거래비용이 없으므로 순수익률 = −펀딩비
    np.testing.assert_allclose(res.returns.to_numpy(), -res.holding_costs.to_numpy(), atol=1e-15)
    assert res.returns.sum() == pytest.approx(-45e-4)
    assert (res.returns == res.gross_returns - res.trading_costs - res.holding_costs).all()


@pytest.mark.parametrize("step", ["1h", "4h", "D"])
def test_total_is_independent_of_bar_interval(step):
    """같은 시간 구간(01-02 00:00 ~ 01-05 00:00]을 보유하면 봉 간격과 무관하게 같은 펀딩비 합계."""
    s = pd.Timedelta(step if step != "D" else "1D")
    n = int(pd.Timedelta(days=9) / s)
    close = bars(step, n)
    start, end = pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-05", tz="UTC")
    held = [i for i, o in enumerate(close.index) if start <= o <= end - s]
    res = run_backtest(close, target_for(close, held), CFG, funding=settlements(30))
    # 구간 안 정산: 01-02 08:00(k=4) ~ 01-05 00:00(k=12), 9회 → (5+...+13)e-4 = 81e-4
    assert res.holding_costs.sum() == pytest.approx(81e-4, abs=1e-15)
    # 1h/4h는 정산이 든 바(9개)만, 1d는 보유 3개 바 모두 (바당 3회 합산) 비용이 생긴다
    assert (res.holding_costs.to_numpy() != 0).sum() == (9 if step != "D" else 3)
    if step == "4h":  # 바 안에 정산이 없는 바의 비용은 0
        assert res.holding_costs.iloc[1] == 0.0


def test_each_hourly_bar_pays_only_its_own_settlement():
    close = bars("1h", 30)
    res = run_backtest(close, pd.Series(1.0, index=close.index), CFG, funding=settlements(5))
    expected = np.zeros(30)
    # 바 i(시작 i시)의 수익률 구간은 (i:00, i+1:00] 이므로 h:00 정산은 인덱스 h-1 바에 속한다.
    # 08:00(k=1, 2e-4) → 바 7, 16:00(k=2, 3e-4) → 바 15, 24:00(k=3, 4e-4) → 바 23.
    # 00:00(k=0)은 첫 바 이전 구간이라 버려지고, k>=4(01-02 08:00~)는 데이터 끝(30바) 이후다.
    expected[7], expected[15], expected[23] = 2e-4, 3e-4, 4e-4
    np.testing.assert_allclose(res.holding_costs.to_numpy(), expected, atol=1e-15)


# ---------------------------------------------------------------------------
# 부호: 롱은 양의 펀딩비 지불, 숏은 수취
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("size,rate,sign", [
    (1.0, 1e-4, +1),    # 롱 + 양의 펀딩 → 지불
    (-1.0, 1e-4, -1),   # 숏 + 양의 펀딩 → 수취
    (1.0, -1e-4, -1),   # 롱 + 음의 펀딩 → 수취
    (-1.0, -1e-4, +1),  # 숏 + 음의 펀딩 → 지불
    (0.5, 1e-4, +1),    # 포지션 크기에 비례
    (-2.0, 1e-4, -1),
])
def test_funding_sign_and_size(size, rate, sign):
    close = bars("D", 6)
    target = target_for(close, held=[1, 2], size=size)
    cfg = BacktestConfig(periods_per_year=365, max_leverage=2.0)
    res = run_backtest(close, target, cfg, funding=settlements(20, rate=lambda k: rate))
    # 보유 2바 × 정산 3회 = 6회 × 펀딩비 × 포지션
    assert res.holding_costs.sum() == pytest.approx(6 * rate * size, abs=1e-15)
    assert np.sign(res.holding_costs.sum()) == sign
    assert np.sign(res.returns.sum()) == -sign  # 비용이면 손실, 수취면 이익


def test_funding_adds_to_fixed_holding_cost():
    close = bars("D", 6)
    target = target_for(close, held=[1, 2])
    cfg = BacktestConfig(holding_cost_annual=0.365, periods_per_year=365)  # 바당 0.001
    res = run_backtest(close, target, cfg, funding=settlements(20))
    np.testing.assert_allclose(res.holding_costs.to_numpy(), [0, 0.001 + 18e-4, 0.001 + 27e-4, 0, 0, 0],
                               atol=1e-15)


def test_funding_ignores_holding_cost_side():
    """holding_cost_side는 고정 연율 비용에만 적용된다. 펀딩은 항상 부호 있는 포지션에 부과."""
    close = bars("D", 6)
    target = target_for(close, held=[1, 2], size=-1.0)
    cfg = BacktestConfig(holding_cost_annual=0.365, holding_cost_side="long", periods_per_year=365)
    res = run_backtest(close, target, cfg, funding=settlements(20))
    # 숏에는 고정 보유비용이 없고(long 전용), 펀딩 수취분(−45e-4)만 남는다
    assert res.holding_costs.sum() == pytest.approx(-45e-4, abs=1e-15)


# ---------------------------------------------------------------------------
# 정산 시각 경계
# ---------------------------------------------------------------------------
def test_settlement_at_bar_close_is_paid_by_exiting_position_not_entering_one():
    close = bars("1h", 20)  # 정산 k=1 → 08:00
    f = settlements(5)
    # 바 7 (07:00~08:00)만 보유: 08:00 종가에 청산되는 포지션이 08:00 정산을 낸다
    r7 = run_backtest(close, target_for(close, held=[7]), CFG, funding=f)
    assert r7.holding_costs.iloc[7] == pytest.approx(2e-4)
    assert r7.holding_costs.sum() == pytest.approx(2e-4)
    # 바 8 (08:00~09:00)만 보유: 08:00 종가에 *진입*한 포지션은 08:00 정산을 내지 않는다
    r8 = run_backtest(close, target_for(close, held=[8]), CFG, funding=f)
    assert r8.holding_costs.sum() == 0.0
    # 바 6~7 보유 시 07:00→08:00 구간의 정산 1회만, 바 8~15 보유 시 16:00 정산(k=2) 1회만
    assert run_backtest(close, target_for(close, held=[8, 9, 10, 11, 12, 13, 14, 15]), CFG,
                        funding=f).holding_costs.sum() == pytest.approx(3e-4)


def test_settlements_outside_data_range_are_ignored():
    close = bars("D", 4)
    target = pd.Series(1.0, index=close.index)  # 보유 바: 1, 2, 3 → 구간 (01-02, 01-05]
    f = settlements(40)  # 01-01 00:00 ~ 01-14 이후까지
    res = run_backtest(close, target, CFG, funding=f)
    # 01-02 00:00 이전(k=0..3)과 마지막 바 종가(01-05 00:00) 이후(k>=13)는 반영되지 않는다 → k=4..12 = 81e-4
    assert res.holding_costs.sum() == pytest.approx(81e-4, abs=1e-15)


def test_data_gap_accumulates_over_the_whole_return_interval():
    """결측 바가 있으면 그 수익률 구간(두 봉 이상)에 걸친 정산을 모두 합산한다."""
    close = bars("D", 7).drop(bars("D", 7).index[3])  # 1/4 바 결측
    target = pd.Series(1.0, index=close.index)
    res = run_backtest(close, target, CFG, funding=settlements(30))
    # 1/5 바의 구간 = (close[1/3]=01-04 00:00, close[1/5]=01-06 00:00] : k=10..15 → (11+...+16)e-4 = 81e-4
    assert res.holding_costs.loc[pd.Timestamp("2024-01-05", tz="UTC")] == pytest.approx(81e-4, abs=1e-15)


def test_naive_index_is_treated_as_utc():
    close = bars("D", 6)
    target = target_for(close, held=[1, 2])
    f = settlements(20)
    naive_close = close.copy()
    naive_close.index = naive_close.index.tz_localize(None)
    naive_target = target.copy()
    naive_target.index = naive_close.index
    a = run_backtest(close, target, CFG, funding=f)
    b = run_backtest(naive_close, naive_target, CFG, funding=f)
    c = run_backtest(naive_close, naive_target, CFG, funding=f.tz_convert(None))
    np.testing.assert_allclose(a.holding_costs.to_numpy(), b.holding_costs.to_numpy())
    np.testing.assert_allclose(a.holding_costs.to_numpy(), c.holding_costs.to_numpy())


# ---------------------------------------------------------------------------
# 룩어헤드 없음
# ---------------------------------------------------------------------------
def _signal(close: pd.Series) -> pd.Series:
    return np.sign(close.diff(7)).fillna(0.0)


def test_future_funding_does_not_change_past(crypto_df):
    close = crypto_df["close"]
    target = _signal(close)
    idx = pd.date_range(close.index[0], close.index[-1] + pd.Timedelta(days=3), freq="8h")
    rng = np.random.default_rng(0)
    f = pd.Series(rng.normal(0, 3e-4, len(idx)), index=idx)
    k = 600
    cutoff = close.index[k] + pd.Timedelta(days=1)  # 바 k의 종가 시각
    f2 = f.copy()
    f2[f2.index > cutoff] = f2[f2.index > cutoff] * -7 + 1e-3  # 종가 이후 펀딩비를 마구 바꾼다
    a = run_backtest(close, target, CFG, funding=f)
    b = run_backtest(close, target, CFG, funding=f2)
    pd.testing.assert_series_equal(a.returns.iloc[:k + 1], b.returns.iloc[:k + 1], check_exact=True)
    pd.testing.assert_series_equal(a.holding_costs.iloc[:k + 1], b.holding_costs.iloc[:k + 1], check_exact=True)
    assert not np.allclose(a.returns.iloc[k + 1:], b.returns.iloc[k + 1:])  # 이후 구간은 실제로 달라진다


def test_future_target_does_not_change_past_funding_cost(crypto_df):
    close = crypto_df["close"]
    target = _signal(close)
    idx = pd.date_range(close.index[0], close.index[-1] + pd.Timedelta(days=3), freq="8h")
    f = pd.Series(np.random.default_rng(1).normal(0, 3e-4, len(idx)), index=idx)
    k = 500
    t2 = target.copy()
    t2.iloc[k:] = -t2.iloc[k:]  # 바 k 이후 목표 포지션을 뒤집는다 (바 k의 신호는 바 k+1부터 적용)
    a = run_backtest(close, target, CFG, funding=f)
    b = run_backtest(close, t2, CFG, funding=f)
    # 비교 구간(바 k까지)의 포지션이 같으므로 그 구간 펀딩비도 같아야 한다
    pd.testing.assert_series_equal(a.holding_costs.iloc[:k + 1], b.holding_costs.iloc[:k + 1], check_exact=True)
    assert not np.allclose(a.holding_costs.iloc[k + 1:], b.holding_costs.iloc[k + 1:])


def test_truncating_data_does_not_change_past(crypto_df):
    close = crypto_df["close"]
    target = _signal(close)
    idx = pd.date_range(close.index[0], close.index[-1] + pd.Timedelta(days=3), freq="8h")
    f = pd.Series(np.random.default_rng(2).normal(0, 3e-4, len(idx)), index=idx)
    k = 400
    full = run_backtest(close, target, CFG, funding=f)
    cut = run_backtest(close.iloc[:k + 1], target.iloc[:k + 1], CFG, funding=f)
    pd.testing.assert_series_equal(full.returns.iloc[:k + 1], cut.returns, check_exact=True)


# ---------------------------------------------------------------------------
# 트레이드 수익률 / 검증 / 경고
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("size,expected", [
    (1.0, (1 - 18e-4) * (1 - 27e-4) - 1),   # 롱: 펀딩 지불
    (-1.0, (1 + 18e-4) * (1 + 27e-4) - 1),  # 숏: 펀딩 수취
])
def test_trade_return_includes_funding(size, expected):
    close = bars("D", 6)
    res = run_backtest(close, target_for(close, held=[1, 2], size=size), BacktestConfig(periods_per_year=365,
                                                                                        max_leverage=1.0),
                       funding=settlements(20))
    assert len(res.trades) == 1
    assert res.trades.loc[0, "return"] == pytest.approx(expected, abs=1e-12)
    # 트레이드 수익률은 자산곡선과 일치 (단위 포지션, 비용은 펀딩뿐)
    assert res.equity.iloc[-1] - 1 == pytest.approx(expected, abs=1e-12)


def test_rejects_multi_asset_and_bad_types():
    panel = pd.DataFrame({"A": bars("D", 6), "B": bars("D", 6)})
    with pytest.raises(ValueError, match="단일 종목"):
        run_backtest(panel, pd.DataFrame(0.5, index=panel.index, columns=panel.columns), CFG,
                     funding=settlements(20))
    close = bars("D", 6)
    with pytest.raises(TypeError, match="funding_rate"):
        run_backtest(close, pd.Series(1.0, index=close.index), CFG,
                     funding=settlements(5).to_frame())  # load_binance_funding 형식(DataFrame)은 컬럼을 골라서
    dup = settlements(5)
    dup = pd.concat([dup, dup.iloc[:1]])
    with pytest.raises(ValueError, match="중복"):
        run_backtest(close, pd.Series(1.0, index=close.index), CFG, funding=dup)


def test_warns_when_funding_does_not_cover_held_bars():
    close = bars("D", 10)
    target = pd.Series(1.0, index=close.index)
    with pytest.warns(UserWarning, match="펀딩비 데이터가 포지션 보유"):
        res = run_backtest(close, target, CFG, funding=settlements(6))  # 01-01 ~ 01-02 16:00 까지만
    assert res.holding_costs.iloc[-1] == 0.0  # 덮이지 않은 바의 펀딩비는 0
    with pytest.warns(UserWarning, match="펀딩비 데이터가"):
        run_backtest(close, target, CFG, funding=settlements(5).iloc[:0])  # 빈 시계열
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_backtest(close, target, CFG, funding=settlements(40))  # 충분히 덮으면 경고 없음


def test_load_binance_funding_format_works(monkeypatch):
    """data.load_binance_funding 형식(funding_rate 컬럼, UTC 정산 시각 인덱스)에서 바로 쓸 수 있다."""
    raw = pd.DataFrame([
        {"symbol": "BTCUSDT", "fundingTime": int((T0 + pd.Timedelta(hours=8 * k)).timestamp() * 1000),
         "fundingRate": f"{(k + 1) * 1e-4}", "markPrice": "100.0", "rateType": "Regular"}
        for k in range(20)])
    f = qd._normalize_funding(raw, "BTCUSDT")["funding_rate"]
    close = bars("D", 6)
    res = run_backtest(close, target_for(close, held=[1, 2]), CFG, funding=f)
    assert res.holding_costs.sum() == pytest.approx(45e-4, abs=1e-15)


# ---------------------------------------------------------------------------
# CLI: --funding auto
# ---------------------------------------------------------------------------
CLI_COMMON = ["--source", "binance", "--symbol", "BTCUSDT", "--interval", "4h",
              "--start", "2024-01-01", "--end", "2024-06-01"]
CLI_ARGS = [*CLI_COMMON, "--strategy", "sma_cross"]


def _fake_loaders(monkeypatch, seen: dict):
    df = qd.generate_synthetic(n_bars=1200, interval="4h", market="crypto", seed=5)

    def fake_binance(symbol, interval, market, start, end, use_cache, refresh):
        return df.copy()

    def fake_funding(symbol, start=None, end=None, use_cache=True, refresh=False):
        seen["call"] = (symbol, start, end)
        idx = pd.date_range(df.index[0] - pd.Timedelta(days=1), df.index[-1] + pd.Timedelta(days=2), freq="8h")
        out = pd.DataFrame({"funding_rate": np.full(len(idx), 1e-4)}, index=idx)
        out.attrs["market"] = "crypto"
        return out

    monkeypatch.setattr(qd, "load_binance", fake_binance)
    monkeypatch.setattr(qd, "load_binance_funding", fake_funding)
    return df


def test_cli_funding_auto_applies_funding_and_disables_fixed_holding_default(monkeypatch, tmp_path, capsys):
    seen: dict = {}
    df = _fake_loaders(monkeypatch, seen)
    args = run.build_parser().parse_args(["backtest", *CLI_ARGS, "--funding", "auto"])
    data, _ = run.load_data(args, False)
    f = run.load_funding(args, data)
    assert f is not None and len(f) > 100
    # 데이터 전 구간 + 마지막 바 종가 시각의 정산까지 요청한다
    assert seen["call"][1] == df.index[0]
    assert seen["call"][2] > df.index[-1] + pd.Timedelta(hours=4)
    cfg = run.make_config(args, data, f)
    assert cfg.holding_cost_annual == 0.0  # 고정 연율 10% 기본값은 이중 계상 방지를 위해 끈다
    # 명시한 --holding-cost는 유지된다
    args2 = run.build_parser().parse_args(["backtest", *CLI_ARGS, "--funding", "auto", "--holding-cost", "0.05"])
    assert run.make_config(args2, data, f).holding_cost_annual == 0.05
    # --funding off(기본)는 기존 기본값 그대로
    args3 = run.build_parser().parse_args(["backtest", *CLI_ARGS])
    assert run.load_funding(args3, data) is None
    assert run.make_config(args3, data).holding_cost_annual == 0.10

    out = tmp_path / "bt.html"
    run.main(["backtest", *CLI_ARGS, "--funding", "auto", "--out", str(out)])
    text = capsys.readouterr().out
    assert "펀딩비" in text and out.exists()
    assert "펀딩비" in out.read_text(encoding="utf-8")  # 리포트 설정 표에 펀딩 가정이 기록된다


def test_cli_funding_auto_skips_non_futures(monkeypatch, capsys):
    seen: dict = {}
    _fake_loaders(monkeypatch, seen)
    args = run.build_parser().parse_args(["backtest", *CLI_ARGS, "--binance-market", "spot", "--funding", "auto"])
    data, _ = run.load_data(args, False)
    assert run.load_funding(args, data) is None
    assert "call" not in seen
    assert "[경고]" in capsys.readouterr().out


def test_cli_funding_option_only_on_supported_commands():
    run.build_parser().parse_args(["walkforward", *CLI_ARGS, "--funding", "auto"])
    run.build_parser().parse_args(["optimize", *CLI_ARGS, "--funding", "auto"])
    # ml / portfolio는 펀딩비를 연결하지 않았으므로 옵션 자체를 받지 않는다 (조용히 무시되지 않도록)
    for cmd, base in (("ml", CLI_ARGS), ("portfolio", [*CLI_COMMON, "--strategies", "sma_cross"])):
        run.build_parser().parse_args([cmd, *base])
        with pytest.raises(SystemExit):
            run.build_parser().parse_args([cmd, *base, "--funding", "auto"])
