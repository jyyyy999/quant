"""스토캐스틱 평균회귀 전략의 진입·청산 상태 전이 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies import get_strategy

IDX = pd.date_range("2020-01-01", periods=120, freq="D")


def _ohlc(close) -> pd.DataFrame:
    c = np.asarray(close, dtype=float)
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995,
                         "close": c, "volume": 1.0}, index=IDX)


def _first_entry(out, direction: float) -> int:
    entries = np.flatnonzero(out.to_numpy() == direction)
    assert entries.size > 0, f"{direction} 진입이 없음"
    return int(entries[0])


def _has_exit(out, direction: float) -> bool:
    values = out.to_numpy()
    return bool(((values[:-1] == direction) & (values[1:] == 0)).any())


def test_oversold_long_then_recovery_exit():
    close = np.concatenate([np.linspace(140.0, 80.0, 30), np.linspace(80.0, 140.0, 30),
                            np.linspace(140.0, 80.0, 30), np.linspace(80.0, 140.0, 30)])
    strat = get_strategy("stochastic")
    out = strat.generate(_ohlc(close))
    assert (out.iloc[: strat.warmup_bars] == 0).all()
    assert _first_entry(out, 1.0) >= strat.warmup_bars
    assert _has_exit(out, 1.0)


def test_overbought_short_then_recovery_exit():
    close = np.concatenate([np.linspace(80.0, 140.0, 30), np.linspace(140.0, 80.0, 30),
                            np.linspace(80.0, 140.0, 30), np.linspace(140.0, 80.0, 30)])
    strat = get_strategy("stochastic", allow_short=True)
    out = strat.generate(_ohlc(close))
    assert _first_entry(out, -1.0) >= strat.warmup_bars
    assert _has_exit(out, -1.0)
