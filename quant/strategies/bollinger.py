"""볼린저 밴드 평균회귀 전략."""

from __future__ import annotations

import pandas as pd

from ..indicators import hold_state
from .base import Strategy, register


@register
class BollingerReversion(Strategy):
    """하단 밴드 이탈 시 롱, 중심선 회복 시 청산 (숏은 대칭)."""

    name = "bollinger"
    default_params = {"period": 20, "k": 2.0, "allow_short": False}
    param_grid = {"period": [10, 20, 50], "k": [1.5, 2.0, 2.5]}

    @property
    def warmup_bars(self) -> int:
        return int(self.p("period")) - 1

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        n, k = int(self.p("period")), float(self.p("k"))
        mid = c.rolling(n).mean()
        sd = c.rolling(n).std(ddof=0)
        upper, lower = mid + k * sd, mid - k * sd
        short = bool(self.p("allow_short"))
        pos = hold_state((c < lower).to_numpy(), (c >= mid).to_numpy(),
                         (c > upper).to_numpy() if short else None,
                         (c <= mid).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)
