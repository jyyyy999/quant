"""LightGBM 학습/예측 + 워크포워드 fold 루프.

- 각 fold 모델은 그 fold 의 학습 샘플(cv.Fold.train_idx, purge/embargo 적용)로만 학습한다.
- 전체 기간으로 학습한 모델을 저장/재사용하는 API 는 의도적으로 제공하지 않는다.
- 과최적화 억제 기본값: 얕은 트리(num_leaves 15), 큰 리프(min_child_samples 50), 피처/행 서브샘플 0.8,
  그리고 학습 창 *안의* 시간순 마지막 20% 로 early stopping (n_estimators 는 상한일 뿐).
- 재현성: num_threads=1, deterministic=True, 고정 seed(서브샘플 포함) → 같은 학습 데이터면 같은 예측
  (룩어헤드 절단 테스트 전제).
- 네이티브 lgb.train 사용 (scikit-learn 의존성 불필요). lightgbm 은 학습 시점에 import
  → 전략 자동 탐색이 lightgbm 미설치 환경에서도 깨지지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .cv import Fold, chronological_holdout

__all__ = ["EARLY_STOPPING_ROUNDS", "LGBM_DEFAULTS", "ConstantModel", "FoldFit", "LGBMModel", "WalkForwardPrediction",
           "feature_importance", "fit_lgbm", "n_trees", "predict_proba", "walk_forward_fit_predict"]

LGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 500,          # early stopping 사용 시 상한
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "reg_lambda": 1.0,
}
EARLY_STOPPING_ROUNDS = 30
# sklearn 스타일 이름 → 네이티브 파라미터 이름
_NATIVE = {"min_child_samples": "min_data_in_leaf", "reg_lambda": "lambda_l2"}
# bagging_freq=1 이 있어야 bagging_fraction 이 실제로 적용된다
_FIXED = {"objective": "binary", "metric": "binary_logloss", "bagging_freq": 1, "num_threads": 1,
          "deterministic": True, "force_col_wise": True, "verbose": -1}


@dataclass
class LGBMModel:
    """lightgbm.Booster 래퍼. early stopping 시 Booster 가 best iteration 으로 예측/중요도를 낸다."""
    booster_: Any
    feature_names: list[str]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.booster_.predict(X[self.feature_names]), dtype=float)
        return np.column_stack([1 - p, p])


@dataclass
class ConstantModel:
    """학습 라벨이 한 클래스뿐일 때 쓰는 대체 모델 (LightGBM 은 단일 클래스 학습 불가)."""
    p: float
    feature_names: list[str]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


def fit_lgbm(X: pd.DataFrame, y: pd.Series | np.ndarray, params: dict[str, Any] | None = None,
             seed: int = 0, X_val: pd.DataFrame | None = None, y_val: pd.Series | np.ndarray | None = None,
             early_stopping_rounds: int = EARLY_STOPPING_ROUNDS) -> LGBMModel | ConstantModel:
    """이진 분류기 학습. y ∈ {0,1}.

    X_val/y_val 이 주어지면 그 검증셋의 logloss 로 early stopping (예측/중요도는 best iteration 기준).
    검증셋은 호출자가 *학습 창 안에서* 시간순으로 떼어 줘야 한다 (cv.chronological_holdout).
    """
    y = np.asarray(y, dtype=int)
    if len(y) == 0:
        raise ValueError("학습 샘플이 없습니다")
    if len(np.unique(y)) < 2:
        return ConstantModel(float(y[0]), list(X.columns))
    import lightgbm as lgb

    cfg = {**LGBM_DEFAULTS, **(params or {})}
    rounds = int(cfg.pop("n_estimators"))
    native = {_NATIVE.get(k, k): v for k, v in cfg.items()}
    native.update(_FIXED, seed=int(seed))
    data = lgb.Dataset(X, label=y, params={"verbose": -1})
    if X_val is not None and len(X_val):
        val = lgb.Dataset(X_val, label=np.asarray(y_val, dtype=int), reference=data, params={"verbose": -1})
        booster = lgb.train(native, data, num_boost_round=rounds, valid_sets=[val],
                            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    else:
        booster = lgb.train(native, data, num_boost_round=rounds)
    return LGBMModel(booster, list(X.columns))


def n_trees(model: LGBMModel | ConstantModel) -> int:
    """예측에 쓰이는 트리 수 (early stopping 시 best iteration)."""
    if isinstance(model, ConstantModel):
        return 0
    best = model.booster_.best_iteration
    return int(best) if best and best > 0 else int(model.booster_.current_iteration())


def predict_proba(model: LGBMModel | ConstantModel, X: pd.DataFrame) -> np.ndarray:
    """P(y=1)."""
    if len(X) == 0:
        return np.empty(0)
    return np.asarray(model.predict_proba(X))[:, 1]


def feature_importance(model: LGBMModel | ConstantModel, columns: list[str]) -> pd.Series:
    """gain 기준 피처 중요도 (ConstantModel 은 0)."""
    if isinstance(model, ConstantModel):
        return pd.Series(0.0, index=columns)
    gain = model.booster_.feature_importance(importance_type="gain")
    return pd.Series(np.asarray(gain, dtype=float), index=columns)


_EMPTY = np.empty(0, dtype=np.int64)


@dataclass
class FoldFit:
    fold: Fold
    n_train: int                        # 실제 fit 샘플 수 (purge/embargo/결측/검증셋 제외 후)
    importance: pd.Series               # gain 중요도 (학습 안 했으면 0)
    is_proba: pd.Series                 # 학습 창 [train_lo, test_start) 바의 예측 (in_sample=True 일 때)
    trained: bool
    fit_idx: np.ndarray = field(default_factory=lambda: _EMPTY)   # fit 샘플 위치
    val_idx: np.ndarray = field(default_factory=lambda: _EMPTY)   # early stopping 검증 샘플 위치 (학습 창 안)
    n_trees: int = 0                    # 예측에 쓰인 트리 수


@dataclass
class WalkForwardPrediction:
    oos_proba: pd.Series                # 각 바의 OOS 예측 확률 (예측 없음 = NaN)
    folds: list[FoldFit] = field(default_factory=list)


def walk_forward_fit_predict(X: pd.DataFrame, y: pd.Series, folds: list[Fold], valid: np.ndarray,
                             params: dict[str, Any] | None = None, min_train_samples: int = 50,
                             seed: int = 0, in_sample: bool = False, end_pos: np.ndarray | None = None,
                             valid_fraction: float = 0.2, embargo: int = 0,
                             early_stopping_rounds: int = EARLY_STOPPING_ROUNDS) -> WalkForwardPrediction:
    """fold 마다 그 fold 의 과거 학습 샘플로 학습 → 검증 구간 예측.

    X, y           : 같은 인덱스. y 는 {0,1}, NaN = 미확정 (학습에서 제외)
    valid          : 학습/예측 가능한 바 (필수 피처 유효)
    in_sample      : True 면 학습 창 바에 대한 예측도 저장 (리포트 IS/OOS 비교용)
    end_pos        : 라벨 확정 위치. valid_fraction > 0 이면 필수 (학습 창 내부 검증셋 purge 용)
    valid_fraction : fold 학습 샘플 중 시간순 마지막 비율을 early stopping 검증셋으로 사용 (0 이면 미사용)
    embargo        : fit 셋과 검증셋 사이 purge 간격
    """
    if valid_fraction > 0 and end_pos is None:
        raise ValueError("valid_fraction > 0 이면 end_pos 가 필요합니다")
    valid = np.asarray(valid, dtype=bool)
    yv = y.to_numpy(dtype=float)
    oos = np.full(len(X), np.nan)
    fits: list[FoldFit] = []
    cols = list(X.columns)
    for f in folds:
        tr = f.train_idx[valid[f.train_idx] & ~np.isnan(yv[f.train_idx])]
        te = f.test_idx[valid[f.test_idx]]
        if valid_fraction > 0:
            fit, val = chronological_holdout(tr, end_pos, valid_fraction, embargo)
        else:
            fit, val = tr, tr[:0]
        if len(fit) < min_train_samples:
            fits.append(FoldFit(f, len(fit), pd.Series(0.0, index=cols), pd.Series(dtype=float), False, fit, val))
            continue
        model = fit_lgbm(X.iloc[fit], yv[fit], params, seed,
                         X.iloc[val] if len(val) else None, yv[val] if len(val) else None, early_stopping_rounds)
        oos[te] = predict_proba(model, X.iloc[te])
        is_p = pd.Series(dtype=float)
        if in_sample:
            win = np.arange(f.train_lo, f.test_start)
            win = win[valid[win]]
            is_p = pd.Series(predict_proba(model, X.iloc[win]), index=X.index[win])
        fits.append(FoldFit(f, len(fit), feature_importance(model, cols), is_p, True, fit, val, n_trees(model)))
    return WalkForwardPrediction(pd.Series(oos, index=X.index), fits)
