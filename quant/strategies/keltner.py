"""켈트너 채널 돌파 전략."""

from __future__ import annotations

import pandas as pd

from ..indicators import hold_state
from .base import Strategy, register


def _wilder_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ATR. 바 t까지의 고가/저가/종가만 쓰는 인과적 지표."""
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


@register
class KeltnerBreakout(Strategy):
    """종가가 EMA ± k·ATR 밴드를 돌파하면 추세 진입, 중심선을 이탈하면 청산 (숏은 대칭).

    - 중심선 EMA와 ATR 모두 인과적이며, 바 t 종가가 바 t 밴드를 넘는지로 판단한다.
    - 롱: close > upper 진입, close < mid 청산 / 숏: close < lower 진입, close > mid 청산.
    """

    name = "keltner"
    default_params = {"period": 20, "atr_period": 10, "k": 2.0, "allow_short": False}
    param_grid = {"period": [10, 20, 50], "atr_period": [5, 10, 20], "k": [1.5, 2.0, 2.5]}
    param_constraint = None

    @property
    def warmup_bars(self) -> int:
        return max(int(self.p("period")), int(self.p("atr_period"))) - 1

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        mid = c.ewm(span=int(self.p("period")), adjust=False,
                    min_periods=int(self.p("period"))).mean()
        atr = _wilder_atr(df, int(self.p("atr_period")))
        k = float(self.p("k"))
        upper, lower = mid + k * atr, mid - k * atr
        short = bool(self.p("allow_short"))
        pos = hold_state((c > upper).to_numpy(), (c < mid).to_numpy(),
                         (c < lower).to_numpy() if short else None,
                         (c > mid).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)
