"""MACD(Moving Average Convergence Divergence) 추세 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, register


@register
class MACD(Strategy):
    """MACD 선이 신호선 위면 롱, 아래면 숏(allow_short) 또는 현금.

    - fast/slow EMA와 신호선 EMA 모두 adjust=False + min_periods → 바 t까지의 정보만 사용.
    - 신호선은 MACD 값에 대한 EMA이므로 slow + signal - 2 바부터 유효하다.
    """

    name = "macd"
    default_params = {"fast": 12, "slow": 26, "signal": 9, "allow_short": False}
    param_grid = {"fast": [8, 12, 16], "slow": [21, 26, 35], "signal": [5, 9, 12]}
    param_constraint = "fast < slow"

    @property
    def warmup_bars(self) -> int:
        return int(self.p("slow")) + int(self.p("signal")) - 2

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        fast_n, slow_n, sig_n = int(self.p("fast")), int(self.p("slow")), int(self.p("signal"))
        fast = c.ewm(span=fast_n, adjust=False, min_periods=fast_n).mean()
        slow = c.ewm(span=slow_n, adjust=False, min_periods=slow_n).mean()
        macd = fast - slow
        signal = macd.ewm(span=sig_n, adjust=False, min_periods=sig_n).mean()
        short_val = -1.0 if self.p("allow_short") else 0.0
        pos = pd.Series(
            np.where(macd > signal, 1.0, np.where(macd < signal, short_val, 0.0)),
            index=df.index,
        )
        return pos.where(signal.notna(), 0.0)  # 워밍업 구간은 0
