"""돈치안(터틀) 채널 돌파 전략."""

from __future__ import annotations

import pandas as pd

from ..indicators import hold_state
from .base import Strategy, register


@register
class Donchian(Strategy):
    """종가가 직전 entry개 바 고가를 돌파하면 진입, 직전 exit개 바 저가를 이탈하면 청산 (숏은 대칭)."""

    name = "donchian"
    default_params = {"entry": 55, "exit": 20, "allow_short": False}
    param_grid = {"entry": [20, 55, 100], "exit": [10, 20, 50]}
    param_constraint = "exit < entry"

    @property
    def warmup_bars(self) -> int:
        return int(self.p("entry"))

    def generate(self, df: pd.DataFrame) -> pd.Series:
        e, x = int(self.p("entry")), int(self.p("exit"))
        # 채널은 오늘을 제외한 과거 구간 → shift(1). 오늘 종가와 비교하므로 룩어헤드 없음.
        upper = df["high"].rolling(e).max().shift(1)
        lower = df["low"].rolling(e).min().shift(1)
        exit_low = df["low"].rolling(x).min().shift(1)
        exit_high = df["high"].rolling(x).max().shift(1)
        c = df["close"]
        short = bool(self.p("allow_short"))
        pos = hold_state((c > upper).to_numpy(), (c < exit_low).to_numpy(),
                         (c < lower).to_numpy() if short else None,
                         (c > exit_high).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)
