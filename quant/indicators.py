"""전략들이 공유하는 인과적(causal) 지표/헬퍼.

모든 함수는 바 t의 값을 계산할 때 t 이하의 데이터만 사용한다.
여러 전략이 의존하므로 동작 변경 시 리뷰 필수. 전략 전용 헬퍼는 각 전략 파일 안에 둘 것.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["hold_state", "rsi"]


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
