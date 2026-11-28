"""quant.ml.model: 학습/예측, 재현성, fold 루프."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.ml.cv import purged_walk_forward_splits
from quant.ml.model import (
    LGBM_DEFAULTS,
    ConstantModel,
    fit_lgbm,
    n_trees,
    predict_proba,
    walk_forward_fit_predict,
)


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"),
                     index=pd.date_range("2020-01-01", periods=n, tz="UTC"))
    y = pd.Series((X["a"] + 0.3 * rng.normal(size=n) > 0).astype(float), index=X.index)
    return X, y


def test_fit_predict_learns_signal_and_is_deterministic():
    X, y = _toy()
    m1 = fit_lgbm(X.iloc[:400], y.iloc[:400], seed=1)
    m2 = fit_lgbm(X.iloc[:400], y.iloc[:400], seed=1)
    p1 = predict_proba(m1, X.iloc[400:])
    np.testing.assert_array_equal(p1, predict_proba(m2, X.iloc[400:]))
    assert ((p1 > 0.5) == (y.iloc[400:] == 1)).mean() > 0.8
    assert ((0 <= p1) & (p1 <= 1)).all()


def test_single_class_uses_constant_model():
    X, _ = _toy(100)
    m = fit_lgbm(X, np.ones(100))
    assert isinstance(m, ConstantModel)
    np.testing.assert_array_equal(predict_proba(m, X), np.ones(100))
    with pytest.raises(ValueError):
        fit_lgbm(X.iloc[:0], np.array([]))


def test_defaults_resist_overfitting():
    assert LGBM_DEFAULTS["num_leaves"] <= 15
    assert LGBM_DEFAULTS["min_child_samples"] >= 50
    assert LGBM_DEFAULTS["learning_rate"] == 0.05
    assert LGBM_DEFAULTS["feature_fraction"] == 0.8 and LGBM_DEFAULTS["bagging_fraction"] == 0.8


def test_early_stopping_cuts_trees_on_noise():
    """라벨이 순수 노이즈면 검증 logloss 가 곧 나빠져 상한(500)보다 훨씬 적은 트리에서 멈춘다."""
    rng = np.random.default_rng(5)
    X, _ = _toy(800)
    y = pd.Series(rng.integers(0, 2, 800).astype(float), index=X.index)
    m_es = fit_lgbm(X.iloc[:500], y.iloc[:500], X_val=X.iloc[500:640], y_val=y.iloc[500:640])
    m_full = fit_lgbm(X.iloc[:500], y.iloc[:500])
    assert n_trees(m_es) < 100 <= n_trees(m_full) == LGBM_DEFAULTS["n_estimators"]
    # 같은 입력이면 early stopping 결과도 재현 가능
    m_es2 = fit_lgbm(X.iloc[:500], y.iloc[:500], X_val=X.iloc[500:640], y_val=y.iloc[500:640])
    np.testing.assert_array_equal(predict_proba(m_es, X.iloc[640:]), predict_proba(m_es2, X.iloc[640:]))


def _spy_fit(monkeypatch):
    import quant.ml.model as mm

    seen = []
    real = mm.fit_lgbm

    def spy(Xtr, ytr, params=None, seed=0, X_val=None, y_val=None, early_stopping_rounds=30):
        seen.append((Xtr.index, None if X_val is None else X_val.index))
        return real(Xtr, ytr, params, seed, X_val, y_val, early_stopping_rounds)

    monkeypatch.setattr(mm, "fit_lgbm", spy)
    return seen


def test_walk_forward_without_holdout_uses_fold_train_rows(monkeypatch):
    """valid_fraction=0: 각 fold 모델은 그 fold 의 train_idx 행만으로 학습된다."""
    X, y = _toy()
    end = np.arange(len(X)) + 3
    end[end >= len(X)] = np.iinfo(np.int64).max
    y.iloc[-3:] = np.nan
    folds = purged_walk_forward_splits(end, test_size=100, train_size=200, embargo=2)
    seen = _spy_fit(monkeypatch)
    valid = np.ones(len(X), dtype=bool)
    pred = walk_forward_fit_predict(X, y, folds, valid, min_train_samples=10, in_sample=True, valid_fraction=0.0)
    assert len(seen) == len(folds)
    for (idx, val), f in zip(seen, folds):
        assert idx.equals(X.index[f.train_idx]) and val is None
    assert pred.oos_proba.iloc[:200].isna().all() and pred.oos_proba.iloc[200:].notna().all()
    for ff in pred.folds:
        assert ff.trained and ff.importance.sum() > 0
        assert ff.is_proba.index.equals(X.index[ff.fold.train_lo:ff.fold.test_start])


def test_walk_forward_holdout_is_last_20pct_inside_train_window(monkeypatch):
    """early stopping 검증셋 = fold 학습 샘플의 시간순 마지막 20%, fit 셋은 그 앞 + purge/embargo."""
    X, y = _toy()
    h, emb = 3, 2
    end = np.arange(len(X)) + h
    end[end >= len(X)] = np.iinfo(np.int64).max
    y.iloc[-h:] = np.nan
    folds = purged_walk_forward_splits(end, test_size=100, train_size=200, embargo=emb)
    seen = _spy_fit(monkeypatch)
    pred = walk_forward_fit_predict(X, y, folds, np.ones(len(X), dtype=bool), min_train_samples=10,
                                    end_pos=end, valid_fraction=0.2, embargo=emb)
    pos = {ts: i for i, ts in enumerate(X.index)}
    for (fit_ix, val_ix), f, ff in zip(seen, folds, pred.folds):
        fit = np.array([pos[t] for t in fit_ix])
        val = np.array([pos[t] for t in val_ix])
        np.testing.assert_array_equal(val, f.train_idx[-int(np.ceil(0.2 * len(f.train_idx))):])
        assert val.min() >= f.train_lo and val.max() < f.test_start, "검증셋은 학습 창 안"
        assert end[val].max() < f.test_start - emb
        assert fit.max() < val.min() and end[fit].max() < val.min() - emb, "fit 라벨이 검증셋과 겹치면 안 됨"
        np.testing.assert_array_equal(fit, ff.fit_idx)
        np.testing.assert_array_equal(val, ff.val_idx)
        assert 0 < ff.n_trees <= LGBM_DEFAULTS["n_estimators"]
    with pytest.raises(ValueError):
        walk_forward_fit_predict(X, y, folds, np.ones(len(X), dtype=bool), valid_fraction=0.2)


def test_walk_forward_skips_fold_with_too_few_samples():
    X, y = _toy(300)
    end = np.arange(300) + 1
    folds = purged_walk_forward_splits(end, test_size=100, train_size=100)
    pred = walk_forward_fit_predict(X, y, folds, np.ones(300, dtype=bool), min_train_samples=500,
                                    valid_fraction=0.0)
    assert pred.oos_proba.isna().all()
    assert not any(ff.trained for ff in pred.folds)
