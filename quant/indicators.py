"""전략들이 공유하는 인과적(causal) 지표/헬퍼.

모든 함수는 바 t의 값을 계산할 때 t 이하의 데이터만 사용한다.
여러 전략이 의존하므로 동작 변경 시 리뷰 필수. 전략 전용 헬퍼는 각 전략 파일 안에 둘 것.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["adx", "atr", "hold_state", "rsi", "stochastic", "true_range"]


def hold_state(enter_long: np.ndarray, exit_long: np.ndarray,
               enter_short: np.ndarray | None = None,
               exit_short: np.ndarray | None = None) -> np.ndarray:
    """진입/청산 신호 배열로 상태기계 포지션(1/0/-1)을 만든다. 순차 처리이므로 룩어헤드 없음.

    같은 바에서 청산 후 반대 방향 진입이 가능하다 (청산 조건을 먼저 평가).
    """
    n = len(enter_long)
    out = np.zeros(n)
    state = 0.0
    for i in range(n):
        if state == 1 and exit_long[i]:
            state = 0.0
        elif state == -1 and exit_short is not None and exit_short[i]:
            state = 0.0
        if state == 0:
            if enter_long[i]:
                state = 1.0
            elif enter_short is not None and enter_short[i]:
                state = -1.0
        out[i] = state
    return out


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI (ewm alpha=1/period, adjust=False → 인과적).

    - 평균 하락폭 0, 평균 상승폭 > 0 → 100
    - 평균 상승폭·하락폭 모두 0 (가격 변동 없음) → 50 (중립)
    - 워밍업(첫 period 바) → NaN
    """
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((down == 0) & (up > 0), 100.0)
    out = out.mask((down == 0) & (up == 0), 50.0)
    return out.where(up.notna() & down.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range = max(고-저, |고-전일종가|, |저-전일종가|). 첫 바는 고-저만 유효."""
    high, low, close = df["high"], df["low"], df["close"]
    return pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ATR (True Range의 ewm alpha=1/period, adjust=False). 바 t까지의 고가/저가/종가만 쓰는 인과적 지표.

    워밍업(첫 period-1 바) → NaN.
    """
    return true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ADX. 바 t까지의 고가/저가/종가만 쓰는 인과적 지표.

    +DM/-DM/TR을 Wilder 평활(alpha=1/period, adjust=False)한 뒤 DX를 다시 평활한다.
    DX는 period-1에서, ADX는 2*period-2에서 처음 유효하다.
    """
    high, low = df["high"], df["low"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    alpha = 1.0 / period
    tr_avg = atr(df, period)
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / tr_avg
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / tr_avg
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()


def stochastic(df: pd.DataFrame, k_period: int, d_period: int) -> tuple[pd.Series, pd.Series]:
    """스토캐스틱 (%K, %D). 바 t까지의 고가/저가/종가만 쓰는 인과적 지표.

    %K = 100 * (close - lowest_low) / (highest_high - lowest_low) (k_period 롤링), %D = %K의 d_period 단순이동평균.
    고저 범위가 0이면 %K는 NaN. %K는 k_period-1, %D는 k_period + d_period - 2에서 처음 유효하다.
    """
    lowest = df["low"].rolling(k_period).min()
    highest = df["high"].rolling(k_period).max()
    raw_k = 100.0 * (df["close"] - lowest) / (highest - lowest).replace(0, np.nan)
    return raw_k, raw_k.rolling(d_period).mean()
