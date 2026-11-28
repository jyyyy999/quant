"""인과적(causal) 피처.

바 t의 피처는 바 t 종가(및 t의 고가/저가/거래량)까지의 데이터로만 계산한다.
- 모든 롤링 통계는 trailing window (center=False). 전체 표본 평균/표준편차/최대값 정규화는 쓰지 않는다.
- 트리 모델(LightGBM)은 스케일링이 필요 없으므로 별도 정규화를 하지 않는다.
- 이력이 부족한 초기 바는 NaN으로 남긴다 (학습에서 제외, 예측 시 포지션 0).
tests/test_ml_features.py 가 랜덤 미래 교란/절단 검사로 이를 강제한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rsi

__all__ = ["FEATURE_COLUMNS", "REQUIRED_COLUMNS", "feature_warmup", "make_features", "valid_rows"]

FEATURE_COLUMNS = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_20", "vol_60", "vol_ratio",
    "rsi_14",
    "dist_ma_20", "dist_ma_60",
    "range_20",
    "volume_z_20", "volume_ratio_5_20",
]

# 종가만으로 계산되는 피처. 이 피처들이 모두 유한한 바만 학습/예측에 쓴다 (고가/저가/거래량 피처는 결측 허용).
REQUIRED_COLUMNS = [c for c in FEATURE_COLUMNS if c not in ("range_20", "volume_z_20", "volume_ratio_5_20")]

# 가장 긴 창(60) + diff 1바 + 여유. 이 바 이후로는 모든 피처가 유한값.
_MAX_WINDOW = 60


def feature_warmup() -> int:
    """모든 피처가 정의되기 시작하는 바 위치."""
    return _MAX_WINDOW


def valid_rows(features: pd.DataFrame) -> np.ndarray:
    """행 단위 판정 (전체 표본 통계 없음): 필수 피처가 모두 유한한 바."""
    return features[REQUIRED_COLUMNS].notna().all(axis=1).to_numpy()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV → 피처 DataFrame (인덱스 동일, 컬럼 = FEATURE_COLUMNS).

    volume 컬럼이 없으면 거래량 피처는 NaN (LightGBM은 NaN을 결측으로 처리).
    """
    close = df["close"].astype(float)
    logp = np.log(close)
    r1 = logp.diff()

    out = pd.DataFrame(index=df.index)
    for n in (1, 5, 20, 60):
        out[f"ret_{n}"] = logp.diff(n)

    vol20 = r1.rolling(20, min_periods=20).std()
    vol60 = r1.rolling(60, min_periods=60).std()
    out["vol_20"] = vol20
    out["vol_60"] = vol60
    out["vol_ratio"] = vol20 / vol60.replace(0, np.nan)

    out["rsi_14"] = rsi(close, 14)

    for n in (20, 60):
        ma = close.rolling(n, min_periods=n).mean()
        out[f"dist_ma_{n}"] = close / ma - 1

    if {"high", "low"} <= set(df.columns):
        hl = np.log(df["high"].astype(float) / df["low"].astype(float))
        out["range_20"] = hl.rolling(20, min_periods=20).mean()
    else:
        out["range_20"] = np.nan

    if "volume" in df.columns:
        lv = np.log(df["volume"].astype(float).clip(lower=1e-12))
        mu = lv.rolling(20, min_periods=20).mean()
        sd = lv.rolling(20, min_periods=20).std()
        out["volume_z_20"] = (lv - mu) / sd.replace(0, np.nan)
        out["volume_ratio_5_20"] = (lv.rolling(5, min_periods=5).mean() - mu)
    else:
        out["volume_z_20"] = np.nan
        out["volume_ratio_5_20"] = np.nan

    return out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
