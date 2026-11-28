"""스토캐스틱 평균회귀 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import hold_state
from .base import Strategy, register


@register
class StochasticReversion(Strategy):
    """%D가 과매도 구간이면 롱, 중립선을 회복하면 청산 (숏은 과매수에서 대칭).

    - %K = 100 * (close - lowest_low) / (highest_high - lowest_low) (k_period)
    - %D = %K의 d_period 단순이동평균 → 신호는 %D로 판단한다.
    - 롱: %D < lower 진입, %D > exit_level 청산 / 숏: %D > upper 진입, %D < exit_level 청산.
    """

    name = "stochastic"
    default_params = {"k_period": 14, "d_period": 3, "lower": 20.0, "upper": 80.0,
                      "exit_level": 50.0, "allow_short": False}
    param_grid = {"k_period": [7, 14, 21], "d_period": [3, 5],
                  "lower": [10.0, 20.0, 30.0], "upper": [70.0, 80.0, 90.0]}
    param_constraint = "lower < exit_level < upper"

    @property
    def warmup_bars(self) -> int:
        # %K는 k_period-1, %D는 k_period + d_period - 2에서 처음 유효하다.
        return int(self.p("k_period")) + int(self.p("d_period")) - 2

    def generate(self, df: pd.DataFrame) -> pd.Series:
        high, low, close = df["high"], df["low"], df["close"]
        k_n, d_n = int(self.p("k_period")), int(self.p("d_period"))
        lowest = low.rolling(k_n).min()
        highest = high.rolling(k_n).max()
        raw_k = 100.0 * (close - lowest) / (highest - lowest).replace(0, np.nan)
        d = raw_k.rolling(d_n).mean()
        lo, hi, ex = float(self.p("lower")), float(self.p("upper")), float(self.p("exit_level"))
        short = bool(self.p("allow_short"))
        pos = hold_state((d < lo).to_numpy(), (d > ex).to_numpy(),
                         (d > hi).to_numpy() if short else None,
                         (d < ex).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)
