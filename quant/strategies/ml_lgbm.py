"""LightGBM 예측 확률 → 포지션. generate() 안에서 purged 워크포워드로 시점별 재학습.

동작
----
1) 피처(quant.ml.features, 인과적)와 라벨(N봉 방향 또는 트리플 배리어) 계산
2) 바 위치 train_bars, train_bars + retrain_every, ... 마다 재학습 (데이터 시작에 고정된 격자):
   학습 샘플 = 직전 train_bars 바 중 라벨이 (재학습 시점 - embargo) 이전에 확정된 것만 (purge + embargo)
   그중 시간순 마지막 valid_fraction 은 early stopping 검증셋 (학습 창 안에서만 떼고, fit 셋과도 purge+embargo)
3) 다음 retrain_every 바 동안 그 모델로 P(상승)을 예측 → 임계값으로 포지션
   p > threshold → +1,  allow_short 이고 p < 1 - threshold → -1,  그 외 0

전체 기간으로 학습한 모델을 저장해 쓰지 않는다. 각 바의 포지션은 그 바 종가까지의 데이터로 학습/예측한 결과다.
(라벨은 미래를 보지만 end_pos < 재학습 시점 - embargo 인 것만 쓰므로 재학습 시점 이후 가격과 무관)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ml.cv import purged_walk_forward_splits
from ..ml.features import make_features, valid_rows
from ..ml.labels import direction_labels, triple_barrier_labels
from ..ml.model import WalkForwardPrediction, walk_forward_fit_predict
from .base import Strategy, register

_LGBM_KEYS = ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "feature_fraction",
              "bagging_fraction")


@register
class MLStrategy(Strategy):
    name = "ml_lgbm"
    default_params = {
        "label": "direction",       # "direction" | "triple_barrier"
        "horizon": 5,               # 라벨 기간 (바)
        "pt_mult": 1.0,             # 트리플 배리어 익절 폭 (σ√h 배수)
        "sl_mult": 1.0,             # 트리플 배리어 손절 폭
        "train_bars": 500,          # 롤링 학습 창 (바) = 첫 예측 위치
        "retrain_every": 100,       # 재학습 주기 = 검증 구간 길이 (바)
        "embargo": 5,               # purge 외 추가 간격 (바)
        "threshold": 0.55,          # 진입 확률 임계값 (0.5 ~ 1)
        "allow_short": False,
        "min_train_samples": 100,   # fit 샘플이 이보다 적으면 그 구간은 학습 없이 포지션 0
        "valid_fraction": 0.2,      # 학습 창 안 시간순 마지막 비율 → early stopping 검증셋
        "early_stopping_rounds": 30,
        # 과최적화 억제 기본값 (n_estimators 는 early stopping 상한)
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "seed": 0,
    }
    param_grid = {"horizon": [5, 10], "threshold": [0.52, 0.55]}

    @property
    def warmup_bars(self) -> int:
        return int(self.p("train_bars"))

    # ------------------------------------------------------------------
    def _check(self) -> None:
        if self.p("label") not in ("direction", "triple_barrier"):
            raise ValueError(f"{self.name}: label 은 'direction' 또는 'triple_barrier'")
        if not 0.5 <= float(self.p("threshold")) < 1.0:
            raise ValueError(f"{self.name}: threshold 는 [0.5, 1) 범위")
        if int(self.p("train_bars")) < 1 or int(self.p("retrain_every")) < 1:
            raise ValueError(f"{self.name}: train_bars, retrain_every >= 1")
        if not 0.0 <= float(self.p("valid_fraction")) < 1.0:
            raise ValueError(f"{self.name}: valid_fraction 은 [0, 1) 범위")

    def make_target(self, df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
        """이진 학습 타깃 y (NaN = 미확정)와 라벨 확정 위치 end_pos."""
        h = int(self.p("horizon"))
        if self.p("label") == "direction":
            lab = direction_labels(df["close"], h)
            y = lab["label"]
        else:
            lab = triple_barrier_labels(df["close"], h, float(self.p("pt_mult")), float(self.p("sl_mult")))
            y = (lab["label"] == 1).astype(float).where(lab["label"].notna())
        return y, lab["end_pos"].to_numpy()

    def fit_predict(self, df: pd.DataFrame, in_sample: bool = False) -> WalkForwardPrediction:
        """워크포워드 재학습 + OOS 예측. in_sample=True 면 fold 별 인샘플 예측도 포함 (리포트용)."""
        self._check()
        X = make_features(df)
        y, end_pos = self.make_target(df)
        valid = valid_rows(X)
        folds = purged_walk_forward_splits(end_pos, test_size=int(self.p("retrain_every")),
                                           train_size=int(self.p("train_bars")),
                                           embargo=int(self.p("embargo")), sample_mask=valid)
        params = {k: self.p(k) for k in _LGBM_KEYS}
        return walk_forward_fit_predict(X, y, folds, valid, params, int(self.p("min_train_samples")),
                                        int(self.p("seed")), in_sample=in_sample, end_pos=end_pos,
                                        valid_fraction=float(self.p("valid_fraction")),
                                        embargo=int(self.p("embargo")),
                                        early_stopping_rounds=int(self.p("early_stopping_rounds")))

    def proba_to_position(self, proba: pd.Series) -> pd.Series:
        thr = float(self.p("threshold"))
        pos = pd.Series(0.0, index=proba.index)
        pos[proba > thr] = 1.0
        if self.p("allow_short"):
            pos[proba < 1 - thr] = -1.0
        return pos

    def generate(self, df: pd.DataFrame) -> pd.Series:
        pred = self.fit_predict(df)
        pos = self.proba_to_position(pred.oos_proba)
        pos.iloc[: self.warmup_bars] = 0.0
        return pos
