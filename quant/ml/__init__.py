"""ML 리서치 도구: 피처, 라벨, purged 워크포워드 CV, LightGBM 학습/예측.

모든 피처는 바 t까지의 데이터만 사용한다. 라벨은 정의상 미래를 보므로 학습 시에는
반드시 `cv.purged_walk_forward_splits`로 "해당 시점에 이미 실현된" 라벨만 쓴다.

`evaluate`(백테스트·리포트용)는 엔진/전략에 의존하므로 여기서 import 하지 않는다 (순환 import 방지).
"""

from __future__ import annotations

from .cv import purged_walk_forward_splits
from .features import FEATURE_COLUMNS, make_features
from .labels import direction_labels, triple_barrier_labels
from .model import LGBM_DEFAULTS, WalkForwardPrediction, fit_lgbm, predict_proba, walk_forward_fit_predict

__all__ = ["FEATURE_COLUMNS", "LGBM_DEFAULTS", "WalkForwardPrediction", "direction_labels", "fit_lgbm",
           "make_features", "predict_proba", "purged_walk_forward_splits", "triple_barrier_labels",
           "walk_forward_fit_predict"]
