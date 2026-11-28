"""라벨 (정의상 미래를 본다 → 학습 시 반드시 purge 필요).

각 라벨 함수는 DataFrame(인덱스 = 입력 인덱스)을 반환한다:
    label   : float. 라벨 값. 아직 확정되지 않은(데이터 끝에 걸린) 바는 NaN
    ret     : 라벨 확정 시점까지의 로그수익률
    end_pos : 라벨이 확정되는 바의 정수 위치 (그 바 종가에서 라벨을 알 수 있음). 미확정이면 UNKNOWN_END

바 k 종가 시점에 학습에 쓸 수 있는 샘플은 end_pos <= k 인 것뿐이다.
`cv.purged_walk_forward_splits`가 이 규칙(+엠바고)을 적용한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["UNKNOWN_END", "direction_labels", "triple_barrier_labels"]

UNKNOWN_END = np.iinfo(np.int64).max


def direction_labels(close: pd.Series, horizon: int, threshold: float = 0.0) -> pd.DataFrame:
    """N봉 뒤 수익률 방향: label = 1 if log(close[i+h]/close[i]) > threshold else 0."""
    if horizon < 1:
        raise ValueError("horizon >= 1 이어야 합니다")
    logp = np.log(close.to_numpy(dtype=float))
    n = len(logp)
    ret = np.full(n, np.nan)
    if n > horizon:
        ret[: n - horizon] = logp[horizon:] - logp[: n - horizon]
    label = np.where(np.isnan(ret), np.nan, (ret > threshold).astype(float))
    pos = np.arange(n, dtype=np.int64)
    end = np.where(np.isnan(ret), UNKNOWN_END, pos + horizon)
    return pd.DataFrame({"label": label, "ret": ret, "end_pos": end}, index=close.index)


def triple_barrier_labels(close: pd.Series, horizon: int, pt_mult: float = 2.0, sl_mult: float = 2.0,
                          vol_window: int = 20) -> pd.DataFrame:
    """트리플 배리어 라벨 (종가 기준 터치).

    바 i에서 진입했다고 보고, 수평 배리어 폭 = mult × σ_i × √horizon
    (σ_i = 바 i까지의 trailing vol_window 로그수익률 표준편차 → 배리어 폭 자체는 과거 정보만 사용).
    i+1 ~ i+horizon 바 중 먼저 닿는 쪽으로 label = 1 (익절선), -1 (손절선), 둘 다 안 닿으면 0 (수직 배리어).
    end_pos = 처음 닿은 바 (없으면 i+horizon). 데이터 끝까지 아무 배리어도 확정되지 않으면 NaN.
    """
    if horizon < 1:
        raise ValueError("horizon >= 1 이어야 합니다")
    logp = np.log(close.to_numpy(dtype=float))
    n = len(logp)
    sigma = pd.Series(logp).diff().rolling(vol_window, min_periods=vol_window).std().to_numpy()
    up = pt_mult * sigma * np.sqrt(horizon)
    dn = -sl_mult * sigma * np.sqrt(horizon)

    label = np.full(n, np.nan)
    ret = np.full(n, np.nan)
    end = np.full(n, UNKNOWN_END, dtype=np.int64)
    done = np.isnan(sigma) | (sigma <= 0)
    for j in range(1, horizon + 1):
        if j >= n:
            break
        path = np.full(n, np.nan)
        path[: n - j] = logp[j:] - logp[: n - j]
        avail = ~done & ~np.isnan(path)
        hit_up = avail & (path >= up)
        hit_dn = avail & (path <= dn)
        last = avail & (j == horizon) & ~hit_up & ~hit_dn
        for mask, val in ((hit_up, 1.0), (hit_dn, -1.0), (last, 0.0)):
            label[mask] = val
            ret[mask] = path[mask]
            end[mask] = np.flatnonzero(mask) + j
        done |= hit_up | hit_dn | last
    return pd.DataFrame({"label": label, "ret": ret, "end_pos": end}, index=close.index)
