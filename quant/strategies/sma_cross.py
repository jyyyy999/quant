"""SMA 교차 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, register


@register
class SMACross(Strategy):
    """단·장기 이동평균 교차. fast > slow면 롱, 아니면 숏(allow_short) 또는 현금."""

    name = "sma_cross"
    default_params = {"fast": 20, "slow": 100, "allow_short": False}
    param_grid = {"fast": [10, 20, 50], "slow": [50, 100, 200]}
    param_constraint = "fast < slow"

    @property
    def warmup_bars(self) -> int:
        return max(int(self.p("fast")), int(self.p("slow"))) - 1

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        fast = c.rolling(int(self.p("fast"))).mean()
        slow = c.rolling(int(self.p("slow"))).mean()
        short_val = -1.0 if self.p("allow_short") else 0.0
        pos = pd.Series(np.where(fast > slow, 1.0, short_val), index=df.index)
        return pos.where(slow.notna() & fast.notna(), 0.0)  # 워밍업 구간은 0
