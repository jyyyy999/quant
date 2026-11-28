"""ADX 추세 강도 필터 + SMA 교차 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, register


def _wilder_adx(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ADX. 바 t까지의 고가/저가/종가만 쓰는 인과적 지표.

    +DM/-DM/TR을 Wilder 평활(alpha=1/period, adjust=False)한 뒤 DX를 다시 평활한다.
    DX는 period-1에서, ADX는 2*period-2에서 처음 유효하다.
    """
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()


@register
class ADXSMATrend(Strategy):
    """SMA 교차 방향으로만 진입하되, ADX가 임계값을 넘을 때만 추세로 인정한다.

    - fast SMA > slow SMA & ADX > threshold → 롱
    - fast SMA < slow SMA & ADX > threshold → 숏(allow_short) 또는 현금
    - 추세 강도가 약하면(ADX <= threshold) 포지션 0
    """

    name = "adx_sma"
    default_params = {"fast": 20, "slow": 50, "adx_period": 14, "adx_threshold": 20.0,
                      "allow_short": False}
    param_grid = {"fast": [10, 20, 50], "slow": [50, 100, 200],
                  "adx_period": [7, 14, 21], "adx_threshold": [10.0, 15.0, 20.0]}
    param_constraint = "fast < slow"

    @property
    def warmup_bars(self) -> int:
        # slow SMA는 slow-1, ADX는 2*adx_period-2에서 처음 유효 → 둘 중 늦은 바
        return max(int(self.p("slow")) - 1, 2 * int(self.p("adx_period")) - 2)

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        fast_n, slow_n = int(self.p("fast")), int(self.p("slow"))
        fast_ma = c.rolling(fast_n).mean()
        slow_ma = c.rolling(slow_n).mean()
        adx = _wilder_adx(df, int(self.p("adx_period")))
        trending = adx > float(self.p("adx_threshold"))
        short_val = -1.0 if self.p("allow_short") else 0.0
        long_sig = (fast_ma > slow_ma) & trending
        short_sig = (fast_ma < slow_ma) & trending
        pos = pd.Series(
            np.where(long_sig, 1.0, np.where(short_sig, short_val, 0.0)),
            index=df.index,
        )
        valid = fast_ma.notna() & slow_ma.notna() & adx.notna()
        return pos.where(valid, 0.0)  # 워밍업 구간은 0
