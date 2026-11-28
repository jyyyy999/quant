"""RSI 평균회귀 전략."""

from __future__ import annotations

import pandas as pd

from ..indicators import hold_state, rsi
from .base import Strategy, register


@register
class RSIReversion(Strategy):
    """RSI < lower 롱 진입, RSI > exit_level 청산. 숏은 RSI > upper 진입, RSI < exit_level 청산."""

    name = "rsi_reversion"
    default_params = {"period": 14, "lower": 30, "upper": 70, "exit_level": 50, "allow_short": False}
    param_grid = {"period": [7, 14, 21], "lower": [20, 25, 30]}
    param_constraint = "lower < exit_level < upper"

    @property
    def warmup_bars(self) -> int:
        return int(self.p("period"))

    def generate(self, df: pd.DataFrame) -> pd.Series:
        r = rsi(df["close"], int(self.p("period")))
        lo, hi, ex = self.p("lower"), self.p("upper"), self.p("exit_level")
        short = bool(self.p("allow_short"))
        pos = hold_state((r < lo).to_numpy(), (r > ex).to_numpy(),
                         (r > hi).to_numpy() if short else None,
                         (r < ex).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)
