"""시계열 모멘텀 + 변동성 타기팅 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine import infer_periods_per_year
from .base import Strategy, register


@register
class TSMomentum(Strategy):
    """방향 = sign(lookback 바 수익률), 크기 = target_vol / 실현변동성(vol_window), 상한 max_leverage."""

    name = "ts_momentum"
    default_params = {"lookback": 90, "target_vol": 0.4, "max_leverage": 2.0,
                      "vol_window": 30, "allow_short": False}
    param_grid = {"lookback": [30, 60, 90, 180], "target_vol": [0.2, 0.4, 0.6]}

    @property
    def warmup_bars(self) -> int:
        return max(int(self.p("lookback")), int(self.p("vol_window")))

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        ppy = df.attrs.get("periods_per_year") or infer_periods_per_year(
            df.index, df.attrs.get("market", "crypto"))
        mom = c / c.shift(int(self.p("lookback"))) - 1.0
        direction = np.sign(mom)
        if not self.p("allow_short"):
            direction = direction.clip(lower=0)
        vol = np.log(c).diff().rolling(int(self.p("vol_window"))).std() * np.sqrt(ppy)
        size = (float(self.p("target_vol")) / vol).clip(upper=float(self.p("max_leverage")))
        return (direction * size).replace([np.inf, -np.inf], np.nan).fillna(0.0)
