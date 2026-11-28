"""MACD 전략의 교차 부호/워밍업 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies import get_strategy

IDX = pd.date_range("2020-01-01", periods=120, freq="D")


def _close_df(close) -> pd.DataFrame:
    return pd.DataFrame({"close": np.asarray(close, dtype=float)}, index=IDX)


def test_monotonic_up_is_long_after_warmup():
    strat = get_strategy("macd")
    out = strat.generate(_close_df(np.linspace(100.0, 200.0, len(IDX))))
    assert (out.iloc[: strat.warmup_bars] == 0).all()
    assert (out.iloc[strat.warmup_bars:] == 1.0).all()


def test_monotonic_down_is_short_with_allow_short():
    strat = get_strategy("macd", allow_short=True)
    out = strat.generate(_close_df(np.linspace(200.0, 100.0, len(IDX))))
    assert (out.iloc[: strat.warmup_bars] == 0).all()
    assert (out.iloc[strat.warmup_bars:] == -1.0).all()


def test_flat_prices_stay_flat():
    strat = get_strategy("macd")
    out = strat.generate(_close_df(np.full(len(IDX), 100.0)))
    assert (out == 0.0).all()


def test_cross_flips_sign():
    close = np.concatenate([np.linspace(100.0, 200.0, 60), np.linspace(200.0, 100.0, 60)])
    strat = get_strategy("macd", allow_short=True)
    out = strat.generate(_close_df(close))
    assert (out.iloc[strat.warmup_bars:60] == 1.0).all()
    assert (out.iloc[-20:] == -1.0).all()
    assert int((out.diff().fillna(0.0) != 0).sum()) == 2  # 0→1, 1→-1
