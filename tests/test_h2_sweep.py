"""H2 liquidity sweep 이벤트 스터디(research/hypotheses/h2_sweep.py) 테스트.

정의는 research/hypotheses/h2_liquidity_sweep.md(사전 등록)를 따른다. 룩어헤드 테스트는 맨 아래에 있다.
"""

import numpy as np
import pandas as pd
import pytest

from quant.engine import BacktestConfig, run_backtest
from quant.indicators import atr
from research.hypotheses import h2_sweep as h2

BAR = pd.Timedelta(minutes=15)


def make_df(o, h, l, c, start="2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(c), freq="15min", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx, dtype=float)


def flat(n=300, level=100.0, half=0.5):
    """시가=종가=level, 고가/저가 = level ± half 인 평평한 봉 배열."""
    return (np.full(n, level), np.full(n, level + half), np.full(n, level - half), np.full(n, level))


def set_bar(arrs, k, o, h, l, c):
    for a, v in zip(arrs, (o, h, l, c)):
        a[k] = v


def random_walk(n=1500, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(rng.normal(0, 0.0005, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.003, n)))
    return make_df(o, h, l, c)


def long_breakout_setup(n=300):
    """봉 30에서 종가 롱 돌파(종가 101 > 직전 20봉 최고 100.5), 이후 101 수준에서 횡보."""
    arrs = flat(n)
    set_bar(arrs, 30, 100.0, 101.0, 99.8, 101.0)
    for k in range(31, n):
        set_bar(arrs, k, 101.0, 101.5, 100.5, 101.0)
    return arrs


# ---------------------------------------------------------------------------
# 신호 정의
# ---------------------------------------------------------------------------
def test_prior_extremes_exclude_current_bar():
    arrs = flat(60)
    set_bar(arrs, 40, 100, 100.5, 90.0, 100)
    ext = h2.prior_extremes(make_df(*arrs))
    assert ext["prior_low"].iloc[:20].isna().all()
    assert ext["prior_low"].iloc[40] == 99.5          # 봉 40 자신의 저가 제외
    assert ext["prior_low"].iloc[41] == 90.0          # 다음 봉부터 반영
    assert ext["prior_low"].iloc[60 - 1] == 90.0
    arrs2 = flat(80)
    set_bar(arrs2, 40, 100, 100.5, 90.0, 100)
    assert h2.prior_extremes(make_df(*arrs2))["prior_low"].iloc[61] == 99.5  # 20봉 지나면 빠짐


def test_sweep_definition_is_strict_and_symmetric():
    arrs = flat(60)
    set_bar(arrs, 30, 100, 100.2, 99.0, 99.6)    # 저가 99 < 99.5, 종가 99.6 > 99.5 → 저점 sweep
    set_bar(arrs, 35, 100, 100.2, 98.5, 99.0)    # 저가 98.5 < 99.0이지만 종가 = 직전 최저가 99.0 → 아님 (엄격)
    set_bar(arrs, 40, 100, 101.0, 99.8, 100.4)   # 고가 101 > 100.5, 종가 100.4 < 100.5 → 고점 sweep
    set_bar(arrs, 50, 100, 102.0, 98.0, 100.0)   # 저가 98 < 98.5·고가 102 > 101, 종가 안쪽 → 양쪽 동시, 진입 없음
    df = make_df(*arrs)
    flags = h2.sweep_flags(df)
    d = h2.sweep_direction(df)
    assert d.iloc[30] == 1 and flags["low_sweep"].iloc[30]
    assert d.iloc[35] == 0 and not flags["low_sweep"].iloc[35]
    assert d.iloc[40] == -1
    assert flags.iloc[50].all() and d.iloc[50] == 0
    assert (d.iloc[:20] == 0).all()


def test_breakout_uses_close_not_high():
    arrs = flat(60)
    set_bar(arrs, 30, 100, 102.0, 99.8, 100.4)   # 고가만 돌파 → 신호 없음
    set_bar(arrs, 35, 100, 102.0, 99.8, 101.0)   # 종가 101 > 직전 최고 102? 아니오 (봉 30의 102 포함) → 없음
    set_bar(arrs, 40, 100, 103.0, 99.8, 102.5)   # 종가 102.5 > 102 → 롱
    set_bar(arrs, 45, 100, 100.2, 98.0, 99.0)    # 종가 99 < 99.5 → 숏
    d = h2.breakout_direction(make_df(*arrs))
    assert d.iloc[30] == 0 and d.iloc[35] == 0
    assert d.iloc[40] == 1 and d.iloc[45] == -1


def test_stop_levels_formula():
    df = random_walk(200)
    ext = h2.prior_extremes(df)
    a = atr(df, 14)
    for k in (0.0, 0.5, 1.0):
        st = h2.stop_levels(df, k)
        pd.testing.assert_series_equal(st["long_stop"], ext["prior_low"] * (1 - 1e-4) - k * a, check_names=False)
        pd.testing.assert_series_equal(st["short_stop"], ext["prior_high"] * (1 + 1e-4) + k * a, check_names=False)


# ---------------------------------------------------------------------------
# 질문 A 거래 시뮬레이션
# ---------------------------------------------------------------------------
def _single_trade(arrs, atr_mult=0.0):
    tr, skipped = h2.breakout_trades(make_df(*arrs), atr_mult)
    assert skipped == 0 and len(tr) == 1
    return tr.iloc[0]


def test_breakout_target_hit():
    arrs = long_breakout_setup()
    stop = 99.5 * (1 - 1e-4)
    target = 101 + 2 * (101 - stop)
    set_bar(arrs, 40, 101, target + 0.01, 100.5, 101)
    t = _single_trade(arrs)
    assert (t.side, t.s, t.e, t.j, t.exit_type) == (1, 30, 31, 40, "target")
    assert t.entry_price == 101 and t.stop == pytest.approx(stop) and t.exit_price == pytest.approx(target)
    assert t.risk == pytest.approx((101 - stop) / 101)


def test_breakout_target_fill_is_not_improved_by_gap():
    arrs = long_breakout_setup()
    set_bar(arrs, 40, 110, 111, 109, 110)        # 익절가 위로 갭 → 그래도 익절가 체결 (보수적)
    t = _single_trade(arrs)
    assert t.exit_type == "target" and t.exit_price == pytest.approx(101 + 2 * (101 - 99.5 * (1 - 1e-4)))


def test_breakout_stop_and_whipsaw():
    arrs = long_breakout_setup()
    set_bar(arrs, 40, 101, 101.2, 99.0, 100.9)   # 손절 후 같은 봉 종가가 손절가 위 → 털림
    t = _single_trade(arrs)
    assert (t.j, t.exit_type, t.whipsaw) == (40, "stop", True)
    assert t.exit_price == pytest.approx(99.5 * (1 - 1e-4))

    arrs = long_breakout_setup()
    for k in range(40, 300):
        set_bar(arrs, k, 99.0, 99.2, 98.8, 99.0)
    arrs[0][40] = arrs[1][40] = 101.0            # 봉 40 시가는 손절가 위
    t = _single_trade(arrs)
    assert (t.j, t.exit_type, t.whipsaw) == (40, "stop", False)

    arrs = long_breakout_setup()
    for k in range(40, 300):
        set_bar(arrs, k, 99.0, 99.2, 98.8, 99.0)
    arrs[0][40] = arrs[1][40] = 101.0
    arrs[3][48] = 99.6                           # 8번째 이후 종가가 손절가 위 → 털림
    arrs[1][48] = 99.7
    assert _single_trade(arrs).whipsaw
    arrs[3][48], arrs[1][48] = 99.0, 99.2
    arrs[3][49], arrs[1][49] = 99.6, 99.7        # 9번째 종가는 판정 밖
    assert not _single_trade(arrs).whipsaw


def test_breakout_stop_first_when_both_touched():
    arrs = long_breakout_setup()
    set_bar(arrs, 40, 101, 106, 99.0, 101)
    t = _single_trade(arrs)
    assert t.exit_type == "stop" and t.j == 40


def test_breakout_gap_through_stop_fills_at_open():
    arrs = long_breakout_setup()
    set_bar(arrs, 40, 98.0, 98.2, 97.5, 98.0)
    t = _single_trade(arrs)
    assert t.exit_type == "stop" and t.exit_price == 98.0


def test_breakout_time_exit_after_192_bars():
    t = _single_trade(long_breakout_setup())
    assert t.exit_type == "time" and t.j == 31 + 191 and t.exit_price == 101.0 and np.isnan(t.whipsaw)


def test_breakout_skips_when_entry_open_is_beyond_stop():
    arrs = long_breakout_setup()
    set_bar(arrs, 31, 99.0, 101.5, 98.9, 101.0)
    tr, skipped = h2.breakout_trades(make_df(*arrs), 0.0)
    assert skipped == 1 and tr.empty


def test_breakout_atr_stops_are_wider():
    arrs = long_breakout_setup()
    df = make_df(*arrs)
    a = atr(df, 14).iloc[30]
    for k in (0.5, 1.0):
        t = _single_trade(arrs, k)
        assert t.stop == pytest.approx(99.5 * (1 - 1e-4) - k * a)


def test_breakout_short_is_symmetric():
    arrs = flat(300)
    set_bar(arrs, 30, 100.0, 100.2, 99.0, 99.0)
    for k in range(31, 300):
        set_bar(arrs, k, 99.0, 99.5, 98.5, 99.0)
    stop = 100.5 * (1 + 1e-4)
    target = 99 - 2 * (stop - 99)
    set_bar(arrs, 40, 99, 99.5, target - 0.01, 99)
    t = _single_trade(arrs)
    assert (t.side, t.exit_type, t.j) == (-1, "target", 40)
    assert t.stop == pytest.approx(stop) and t.exit_price == pytest.approx(target)


def test_breakout_signals_during_hold_are_ignored():
    arrs = long_breakout_setup()
    target = 101 + 2 * (101 - 99.5 * (1 - 1e-4))
    assert 104.1 >= target > 102
    set_bar(arrs, 35, 101, 102, 101, 102)                 # 보유 중 롱 신호 → 무시
    set_bar(arrs, 40, 101, 104.1, 100.5, 104.05)          # 익절 봉(j)의 종가 신호도 무시
    set_bar(arrs, 41, 104, 105, 104, 105)                 # 청산 다음 봉 신호 → 채택
    for k in range(42, 300):
        set_bar(arrs, k, 105, 105.5, 104.5, 105)
    tr, _ = h2.breakout_trades(make_df(*arrs), 0.0)
    assert tr["s"].tolist() == [30, 41]
    assert tr["j"].iloc[0] == 40 and tr["entry_price"].iloc[1] == 105


def test_breakout_eligibility_range():
    arrs = flat(300)
    set_bar(arrs, 100, 100, 101, 99.8, 101)      # s = 100 > n − 201 = 99 → 대상 아님
    tr, _ = h2.breakout_trades(make_df(*arrs), 0.0)
    assert tr.empty
    arrs = flat(301)
    set_bar(arrs, 100, 100, 101, 99.8, 101)
    tr, _ = h2.breakout_trades(make_df(*arrs), 0.0)
    assert tr["s"].tolist() == [100]


# ---------------------------------------------------------------------------
# 질문 B 거래
# ---------------------------------------------------------------------------
def test_sweep_trades_horizon_and_non_overlap():
    arrs = flat(80)
    for k in range(80):
        arrs[3][k] = arrs[0][k] = 100 + 0.001 * k   # 종가를 봉마다 다르게 (청산가 확인용)
    set_bar(arrs, 30, 100, 100.2, 99.0, 99.6)        # 저점 sweep → 롱
    set_bar(arrs, 33, 100, 101.0, 99.8, 100.2)       # h=4 보유 봉 31..34 안 → 무시
    set_bar(arrs, 34, 100, 101.2, 99.8, 100.3)       # 청산 봉(34)의 sweep → 무시
    set_bar(arrs, 35, 100, 101.4, 99.8, 100.4)       # 청산 다음 봉 → 숏 채택
    df = make_df(*arrs)
    tr = h2.sweep_trades(df, 4)
    assert tr["s"].tolist() == [30, 35] and tr["side"].tolist() == [1, -1]
    assert tr["e"].tolist() == [31, 36] and tr["j"].tolist() == [34, 39]
    assert tr["entry_price"].iloc[0] == df["open"].iloc[31]
    assert tr["exit_price"].iloc[0] == df["close"].iloc[34]
    one = h2.sweep_trades(df, 1)
    assert one["j"].iloc[0] == one["e"].iloc[0] == 31


def test_sweep_trades_eligibility_upper_bound():
    arrs = flat(60)
    set_bar(arrs, 55, 100, 100.2, 99.0, 99.6)
    df = make_df(*arrs)
    assert h2.sweep_trades(df, 4)["s"].tolist() == [55]      # 55 ≤ 60 − 1 − 4
    assert h2.sweep_trades(df, 5).empty                      # 55 > 54


def test_random_trades_match_counts_and_are_reproducible():
    df = random_walk(500)
    a = h2.random_trades(df, 16, 30, 20, np.random.default_rng([0, 1, 16]))
    b = h2.random_trades(df, 16, 30, 20, np.random.default_rng([0, 1, 16]))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 50 and (a["side"] == 1).sum() == 30 and (a["side"] == -1).sum() == 20
    assert a["s"].is_unique and a["s"].min() >= 20 and a["s"].max() <= 500 - 1 - 16
    assert (a["j"] - a["e"] == 15).all()
    assert (a["exit_price"].to_numpy() == df["close"].to_numpy()[a["j"]]).all()


# ---------------------------------------------------------------------------
# 비용·펀딩·봉 수익률
# ---------------------------------------------------------------------------
def test_funding_between_window_boundaries():
    t0 = pd.Timestamp("2024-01-01 08:00", tz="UTC")
    f = pd.Series([0.001, 0.002, 0.004], index=[t0, t0 + pd.Timedelta(hours=8), t0 + pd.Timedelta(hours=16)])
    got = h2.funding_between(f, pd.DatetimeIndex([t0, t0 - BAR]), pd.DatetimeIndex([t0 + pd.Timedelta(hours=8)] * 2))
    assert got.tolist() == pytest.approx([0.002, 0.003])     # 진입 시각 정산 제외, 청산 종가 시각 포함


def test_funding_per_bar_and_unassigned():
    idx = pd.date_range("2024-01-01 07:00", periods=8, freq="15min", tz="UTC")
    idx = idx.delete(4)                                       # 08:00 봉 결측
    f = pd.Series([0.001, 0.003], index=pd.DatetimeIndex(["2024-01-01 07:45", "2024-01-01 08:15"], tz="UTC"))
    per = h2.funding_per_bar(f, idx)
    assert per[2] == 0.001                                    # 07:30 봉의 종가(07:45) 정산
    assert per.sum() == pytest.approx(0.001)                  # 08:15 정산은 결측 봉(08:00) 구간 → 미배정
    assert h2.unassigned_settlements(f, idx) == 1


def test_add_returns_costs_and_funding_sign():
    arrs = flat(40)
    df = make_df(*arrs)
    f = pd.Series(0.0001, index=pd.date_range("2023-12-31", "2024-01-02", freq="8h", tz="UTC"))
    tr = h2._frame([
        {"side": 1, "s": 10, "e": 11, "j": 39, "entry_price": 100.0, "exit_price": 101.0, "exit_type": "time",
         "stop": np.nan, "target": np.nan, "risk": 0.01, "whipsaw": np.nan},
        {"side": -1, "s": 10, "e": 11, "j": 39, "entry_price": 100.0, "exit_price": 101.0, "exit_type": "time",
         "stop": np.nan, "target": np.nan, "risk": 0.01, "whipsaw": np.nan},
    ])
    out = h2.add_returns(tr, df, f)
    # 봉 11(02:45) ~ 봉 39 종가(10:00): 08:00 정산 1회
    assert out["funding"].tolist() == pytest.approx([0.0001, -0.0001])
    assert out["net_1x"].tolist() == pytest.approx([0.01 - 0.0016 - 0.0001, -0.01 - 0.0016 + 0.0001])
    assert out["net_2x"].tolist() == pytest.approx([0.01 - 0.0032 - 0.0001, -0.01 - 0.0032 + 0.0001])
    assert out["R_1x"].iloc[0] == pytest.approx(out["net_1x"].iloc[0] / 0.01)
    assert (out["year"] == 2024).all()


@pytest.mark.parametrize("side", [1, -1])
def test_bar_returns_match_engine_next_open(side):
    """고립된 거래 하나의 봉 수익률이 엔진(execution="next_open", 실펀딩)과 같다."""
    n = 120
    rng = np.random.default_rng(7)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    o = np.r_[100.0, c[:-1]]                                 # 시가 = 직전 종가 (엔진 청산 시가와 종가 일치)
    df = make_df(o, np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999, c)
    funding = pd.Series(rng.normal(0, 0.0005, 6), index=pd.date_range("2024-01-01 04:00", periods=6, freq="4h",
                                                                         tz="UTC"))
    s, e, j = 20, 21, 80
    trade = h2._frame([{"side": side, "s": s, "e": e, "j": j, "entry_price": o[e], "exit_price": c[j],
                        "exit_type": "time", "stop": np.nan, "target": np.nan, "risk": np.nan,
                        "whipsaw": np.nan}])
    mine = h2.bar_returns(trade, df, h2.funding_per_bar(funding, df.index), h2.COST_1X)

    target = pd.Series(0.0, index=df.index)
    target.iloc[s:j] = float(side)                           # position[e..j] = side, open[j+1]에 청산
    cfg = BacktestConfig(fee_bps=5, slippage_bps=3, execution="next_open", periods_per_year=35040.0)
    eng = run_backtest(df, target, cfg, funding=funding).returns
    np.testing.assert_allclose(mine.iloc[:j].to_numpy(), eng.iloc[:j].to_numpy(), atol=1e-12)
    assert mine.iloc[j] == pytest.approx(eng.iloc[j] + eng.iloc[j + 1], abs=1e-12)
    assert (mine.iloc[j + 1:] == 0).all()


def test_bar_returns_same_bar_exit_charges_both_costs():
    arrs = flat(40)
    df = make_df(*arrs)
    trade = h2._frame([{"side": 1, "s": 9, "e": 10, "j": 10, "entry_price": 100.0, "exit_price": 99.0,
                        "exit_type": "stop", "stop": 99.0, "target": 102.0, "risk": 0.01, "whipsaw": False}])
    r = h2.bar_returns(trade, df, np.zeros(40), h2.COST_1X)
    assert r.iloc[10] == pytest.approx(-0.01 - 0.0016) and r.drop(r.index[10]).eq(0).all()


def test_daily_returns_compound_and_fill_zero():
    idx = pd.date_range("2024-01-01", periods=96 * 2, freq="15min", tz="UTC")
    bar = pd.Series(0.0, index=idx)
    bar.iloc[1], bar.iloc[2] = 0.01, -0.02
    d = h2.daily_returns(bar, "2024-01-01", "2024-01-04")
    assert len(d) == 4
    assert d.iloc[0] == pytest.approx(1.01 * 0.98 - 1) and (d.iloc[1:] == 0).all()


def test_pooled_bars_equal_weight_with_missing_zero():
    a = pd.Series([0.03, 0.03], index=pd.date_range("2024-01-01", periods=2, freq="15min", tz="UTC"))
    b = pd.Series([0.06], index=a.index[1:])
    out = h2.pooled_bars([a, b, pd.Series(dtype=float)])
    assert out.tolist() == pytest.approx([0.03 / 3, 0.09 / 3])


# ---------------------------------------------------------------------------
# 부트스트랩·판정
# ---------------------------------------------------------------------------
def test_day_bootstrap_shape_block_and_paired_difference():
    boot = h2.DayBootstrap("2024-01-01", "2024-03-31", n_boot=500, seed=0)
    assert boot.block == int(np.ceil(91 ** (1 / 3))) and boot.idx.shape == (500, 91)
    steps = np.diff(boot.idx[:, :boot.block], axis=1) % 91
    assert (steps == 1).all()                                 # 블록 안은 연속(원형)
    rng = np.random.default_rng(0)
    times = pd.Series(pd.date_range("2024-01-01", "2024-03-31 12:00", freq="12h", tz="UTC"))
    vals = pd.Series(rng.normal(0.001, 0.01, len(times)))
    dist = boot.means(times, vals)
    lo, hi = h2.ci(dist)
    assert lo < vals.mean() < hi
    assert np.allclose(dist - boot.means(times, vals), 0)     # 같은 표본의 차이는 정확히 0
    with pytest.raises(ValueError):
        boot.day_pos(pd.DatetimeIndex(["2024-04-01"], tz="UTC"))


def test_bootstrap_defaults_are_registered_values():
    assert h2.N_BOOTSTRAP == 10_000 and h2.SEED == 0
    assert h2.N_TRIALS == 12 and h2.HORIZONS == (1, 4, 16, 96)
    assert h2.COST_1X == pytest.approx(0.0008) and h2.STOP_ATR == {"a": 0.0, "b": 0.5, "c": 1.0}
    assert (h2.WINDOW, h2.MAX_HOLD, h2.WHIPSAW_BARS, h2.REWARD_RISK) == (20, 192, 8, 2.0)


def test_verdict_helpers():
    assert h2.expectation_label(0.001, 0.0001) == "비용 2배 양의 기대값"
    assert h2.expectation_label(0.001, -0.0001) == "양수이나 유의하지 않음"
    assert h2.expectation_label(0.0, -0.0001) == "양의 기대값 아님"
    assert h2.cell_passes(0.51, 0.951) and not h2.cell_passes(0.5, 0.99) and not h2.cell_passes(0.9, 0.95)


def test_cell_dsr_uses_twelve_trials():
    rng = np.random.default_rng(0)
    days = pd.date_range("2021-01-01", periods=500, freq="D", tz="UTC")
    daily = {k: pd.Series(rng.normal(0.0005, 0.01, 500), index=days) for k in range(12)}
    sr = np.array([h2.per_obs_sharpe(r) for r in daily.values()])
    one = h2.cell_dsr(daily, float(np.var(sr, ddof=1)))
    zero_var = h2.cell_dsr(daily, 0.0)
    best = int(np.argmax(sr))
    assert one[best] < zero_var[best]                          # 다중검정 보정으로 낮아진다
    assert all(0 <= v <= 1 for v in one.values())


# ---------------------------------------------------------------------------
# 룩어헤드 테스트: 신호 봉 t 이후 데이터를 바꾸거나 잘라도 t까지의 신호·극값·ATR·손절가가 같다
# ---------------------------------------------------------------------------
def _perturb_after(df: pd.DataFrame, t: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    k = len(df) - t - 1
    scale = np.exp(rng.normal(0, 0.05, k))
    for col in ("open", "high", "low", "close"):
        out.iloc[t + 1:, out.columns.get_loc(col)] = df[col].to_numpy()[t + 1:] * scale
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    return out


SIGNAL_FUNCS = {
    "prior_extremes": h2.prior_extremes,
    "sweep_flags": h2.sweep_flags,
    "sweep_direction": h2.sweep_direction,
    "breakout_direction": h2.breakout_direction,
    "stop_a": lambda d: h2.stop_levels(d, 0.0),
    "stop_b": lambda d: h2.stop_levels(d, 0.5),
    "stop_c": lambda d: h2.stop_levels(d, 1.0),
}


@pytest.mark.parametrize("name", list(SIGNAL_FUNCS))
@pytest.mark.parametrize("t", [25, 300, 777, 1400])
def test_signals_do_not_use_data_after_signal_bar(name, t):
    df = random_walk()
    f = SIGNAL_FUNCS[name]
    full = f(df)
    perturbed = f(_perturb_after(df, t, seed=t))
    truncated = f(df.iloc[: t + 1])
    if isinstance(full, pd.Series):
        full, perturbed, truncated = full.to_frame(), perturbed.to_frame(), truncated.to_frame()
    pd.testing.assert_frame_equal(full.iloc[: t + 1], perturbed.iloc[: t + 1])
    pd.testing.assert_frame_equal(full.iloc[: t + 1], truncated)


@pytest.mark.parametrize("t", [400, 900])
def test_completed_trades_do_not_depend_on_later_data(t):
    """t 이후 가격을 바꿔도, 털림 판정까지 t 이전에 끝난 질문 A 거래와 t 이전에 청산된 질문 B 거래는 같다."""
    df = random_walk()
    df2 = _perturb_after(df, t, seed=t + 1)
    for k in h2.STOP_ATR.values():
        a, _ = h2.breakout_trades(df, k)
        b, _ = h2.breakout_trades(df2, k)
        done_a = a[a["j"] + h2.WHIPSAW_BARS <= t].reset_index(drop=True)
        assert len(done_a) > 0
        pd.testing.assert_frame_equal(done_a, b.iloc[: len(done_a)].reset_index(drop=True))
    for h in h2.HORIZONS:
        a, b = h2.sweep_trades(df, h), h2.sweep_trades(df2, h)
        done = a[a["j"] <= t].reset_index(drop=True)
        assert len(done) > 0
        pd.testing.assert_frame_equal(done, b.iloc[: len(done)].reset_index(drop=True))


def test_entry_decision_uses_only_next_open_after_signal():
    """신호 봉 s의 거래 진입·손절가는 open[s+1]까지만 본다: s+1 봉의 고가·저가·종가를 바꿔도 손절가·진입가는 같다."""
    df = random_walk()
    a, _ = h2.breakout_trades(df, 0.5)
    s = int(a["s"].iloc[3])
    df2 = df.copy()
    df2.iloc[s + 1, df2.columns.get_loc("close")] *= 1.001
    b, _ = h2.breakout_trades(df2, 0.5)
    row_a, row_b = a.iloc[3], b[b["s"] == s].iloc[0]
    assert row_a["stop"] == row_b["stop"] and row_a["entry_price"] == row_b["entry_price"]


def test_main_runs_end_to_end_on_synthetic_data(monkeypatch, capsys):
    """실데이터 실행 전에 스크립트 본문이 끝까지 도는지 합성 데이터로 확인한다 (네트워크 없음)."""
    frames = {}
    for i, sym in enumerate(h2.SYMBOLS):
        df = random_walk(3000, seed=10 + i)
        df.index = pd.date_range("2024-03-01", periods=len(df), freq="15min", tz="UTC")
        funding = pd.Series(np.random.default_rng(i).normal(0.0001, 0.0002, 200),
                            index=pd.date_range("2024-02-28", periods=200, freq="8h", tz="UTC"))
        h2.check_funding_coverage(funding, df.index)
        frames[sym] = (df, funding)
    real_boot = h2.DayBootstrap
    monkeypatch.setattr(h2, "load", lambda sym: frames[sym])
    monkeypatch.setattr(h2, "DayBootstrap", lambda: real_boot(n_boot=50))
    h2.main()
    out = capsys.readouterr().out
    assert "## 질문 A" in out and "질문 B 판정" in out and "진입 연도별" in out
    assert "nan" not in out.split("### 방식별 요약")[1].split("\n\n")[1].split("\n")[2]


def test_check_funding_coverage_rejects_gaps_at_edges():
    idx = pd.date_range("2024-01-01", periods=10, freq="15min", tz="UTC")
    f = pd.Series(0.0001, index=pd.date_range("2024-01-01 01:00", periods=3, freq="8h", tz="UTC"))
    with pytest.raises(ValueError, match="덮지 않습니다"):
        h2.check_funding_coverage(f, idx)
