"""룩어헤드 테스트: 미래 가격을 바꿔도 과거 포지션/수익률은 변하지 않아야 한다."""

import numpy as np
import pandas as pd
import pytest

from quant.engine import BacktestConfig, run_backtest
from quant.research import run_strategy
from quant.strategies import REGISTRY, get_strategy

CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, max_leverage=2.0)
SINGLE = [n for n, c in REGISTRY.items() if not c.multi_asset]
MULTI = [n for n, c in REGISTRY.items() if c.multi_asset]


def perturb_future(df: pd.DataFrame, k: int, jump: float = 1.3, seed: int = 0) -> pd.DataFrame:
    """k번째 바 *이후*(k+1~)의 가격만 크게 바꾼다.

    첫 미래 바에 jump배 점프(1.3 또는 0.7)를 주므로, 바 k+1을 엿보는 전략이라면
    둘 중 하나의 방향에서는 반드시 바 k 신호가 바뀐다.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    shock = jump * np.exp(np.cumsum(rng.normal(0, 0.08, len(df) - k - 1)))
    for col in [c for c in ("open", "high", "low", "close") if c in out.columns] or list(out.columns):
        out.iloc[k + 1:, out.columns.get_loc(col)] *= shock
    out.attrs.update(df.attrs)
    return out


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("k", [400, 800])
@pytest.mark.parametrize("jump", [1.3, 0.7])
def test_future_prices_do_not_change_past(name, k, jump, crypto_df):
    strat = get_strategy(name)
    base = run_strategy(crypto_df, strat, CFG)
    changed = run_strategy(perturb_future(crypto_df, k, jump), strat, CFG)
    # 목표 포지션: 바 k까지 동일 (바 k의 신호는 바 k 종가까지만 사용)
    pd.testing.assert_series_equal(base.targets.iloc[: k + 1, 0], changed.targets.iloc[: k + 1, 0])
    # 보유 포지션/수익률/자산곡선: 바 k까지 동일
    pd.testing.assert_frame_equal(base.positions.iloc[: k + 1], changed.positions.iloc[: k + 1])
    pd.testing.assert_series_equal(base.returns.iloc[: k + 1], changed.returns.iloc[: k + 1])
    pd.testing.assert_series_equal(base.equity.iloc[: k + 1], changed.equity.iloc[: k + 1])
    # 미래가 실제로 바뀌었는지(테스트가 무의미하지 않은지) 확인
    assert not np.allclose(base.returns.iloc[k + 2:], changed.returns.iloc[k + 2:])


@pytest.mark.parametrize("name", SINGLE)
def test_truncated_data_gives_same_signals(name, crypto_df):
    """데이터를 바 k에서 잘라도 바 k까지의 신호가 같아야 한다 (미래 인덱스/통계 사용 금지)."""
    strat = get_strategy(name)
    full = strat.generate(crypto_df)
    for k in range(250, len(crypto_df) - 1, 37):  # 여러 절단점: 우연히 일치할 확률 제거
        cut = crypto_df.iloc[: k + 1].copy()
        cut.attrs.update(crypto_df.attrs)
        part = strat.generate(cut)
        pd.testing.assert_series_equal(full.iloc[: k + 1], part, check_names=False, obj=f"cut@{k}")


@pytest.mark.parametrize("name", MULTI)
def test_multi_asset_no_lookahead(name, stock_panel):
    strat = get_strategy(name, lookback=126, skip=5, top_n=3)
    base = run_strategy(stock_panel, strat, CFG)
    full = strat.generate(stock_panel)
    for k in (300, 450, 600, 750):
        for jump in (1.3, 0.7):
            changed = run_strategy(perturb_future(stock_panel, k, jump), strat, CFG)
            pd.testing.assert_frame_equal(base.positions.iloc[: k + 1], changed.positions.iloc[: k + 1])
            pd.testing.assert_series_equal(base.returns.iloc[: k + 1], changed.returns.iloc[: k + 1])
        cut = stock_panel.iloc[: k + 1].copy()
        cut.attrs.update(stock_panel.attrs)
        pd.testing.assert_frame_equal(full.iloc[: k + 1], strat.generate(cut))


def test_engine_shift_target_at_t_affects_only_t_plus_1(crypto_df):
    """엔진 단위 테스트: target[t]를 바꾸면 수익률은 t+1부터만 바뀐다."""
    close = crypto_df["close"]
    tgt = pd.Series(0.0, index=close.index)
    tgt.iloc[::7] = 1.0
    t = 500
    tgt2 = tgt.copy()
    tgt2.iloc[t] = -1.0 if tgt.iloc[t] != -1.0 else 1.0
    a = run_backtest(close, tgt, CFG)
    b = run_backtest(close, tgt2, CFG)
    pd.testing.assert_series_equal(a.returns.iloc[: t + 1], b.returns.iloc[: t + 1])
    assert a.returns.iloc[t + 1] != b.returns.iloc[t + 1]
    assert a.positions.iloc[t + 1, 0] == tgt.iloc[t]


def test_perfect_foresight_target_is_not_rewarded(crypto_df):
    """'오늘 수익률 부호'를 target으로 주면(전략이 미래를 볼 수 없는 정보), 엔진은 다음 바에 적용하므로
    완벽한 수익이 나오지 않는다. 반대로 shift가 없었다면 모든 바에서 이익이었을 것."""
    close = crypto_df["close"]
    today_sign = np.sign(close.pct_change().fillna(0.0))
    res = run_backtest(close, today_sign, BacktestConfig())
    cheat = (today_sign * close.pct_change().fillna(0.0))  # shift 없는 가상의 결과
    assert (cheat >= 0).all()
    assert (res.returns < 0).any()
