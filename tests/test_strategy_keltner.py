"""켈트너 채널 돌파 전략의 진입·청산 상태 전이 테스트."""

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


def test_long_breakout_then_midline_exit():
    close = np.concatenate([np.full(30, 100.0), np.linspace(100.0, 160.0, 30),
                            np.linspace(160.0, 80.0, 30), np.full(30, 80.0)])
    strat = get_strategy("keltner")
    out = strat.generate(_ohlc(close))
    assert (out.iloc[: strat.warmup_bars] == 0).all()
    assert _first_entry(out, 1.0) >= strat.warmup_bars
    assert _has_exit(out, 1.0)


def test_short_breakout_then_midline_exit():
    close = np.concatenate([np.full(30, 100.0), np.linspace(100.0, 40.0, 30),
                            np.linspace(40.0, 120.0, 30), np.full(30, 120.0)])
    strat = get_strategy("keltner", allow_short=True)
    out = strat.generate(_ohlc(close))
    assert _first_entry(out, -1.0) >= strat.warmup_bars
    assert _has_exit(out, -1.0)
