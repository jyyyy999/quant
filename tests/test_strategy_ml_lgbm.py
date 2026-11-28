"""ml_lgbm 전략 고유 테스트.

계약 테스트(test_strategies_contract.py)가 기본/그리드/allow_short 케이스의 룩어헤드를 이미 검사한다.
여기서는 (1) 트리플 배리어 등 추가 케이스 룩어헤드, (2) 시점별 재학습이 과거 데이터만 쓰는지,
(3) 전체 기간 모델을 들고 있지 않은지를 확인한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_strategies_contract import assert_no_lookahead, make_data

import quant.ml.model as mm
from quant.ml.features import make_features, valid_rows
from quant.strategies import get_strategy
from quant.strategies.ml_lgbm import MLStrategy


@pytest.mark.parametrize("params", [
    {"label": "triple_barrier"},
    {"label": "triple_barrier", "allow_short": True, "pt_mult": 1.5, "sl_mult": 0.8},
    {"retrain_every": 37, "train_bars": 300, "embargo": 0, "horizon": 1},
])
def test_no_lookahead_extra_cases(params):
    strat = get_strategy("ml_lgbm", **params)
    assert_no_lookahead(strat, make_data("crypto", False), seed=11)


@pytest.mark.parametrize("label", ["direction", "triple_barrier"])
def test_retrains_each_window_on_past_only(monkeypatch, label):
    """재학습 시점 k마다 한 번 학습. fit/검증(early stopping) 행 모두 [k - train_bars, k) 안,
    라벨 확정 < k - embargo. 검증셋 = 학습 샘플의 시간순 마지막 20%, fit 라벨은 검증셋 시작 - embargo 이전 확정."""
    df = make_data("stock", False)
    strat = MLStrategy(label=label, horizon=7, train_bars=400, retrain_every=120, embargo=4)
    _, end_pos = strat.make_target(df)
    pos_of = {ts: i for i, ts in enumerate(df.index)}
    calls = []
    real = mm.fit_lgbm

    def spy(X, y, params=None, seed=0, X_val=None, y_val=None, early_stopping_rounds=30):
        calls.append((np.array([pos_of[ts] for ts in X.index]), np.array([pos_of[ts] for ts in X_val.index])))
        return real(X, y, params, seed, X_val, y_val, early_stopping_rounds)

    monkeypatch.setattr(mm, "fit_lgbm", spy)
    strat.generate(df)
    starts = list(range(400, len(df), 120))
    assert len(calls) == len(starts), "구간마다 정확히 한 번 재학습"
    # 기대 학습 샘플을 독립적으로 재구성: 창 [k-400, k) ∩ 피처 유효 ∩ 라벨 확정 < k - embargo
    y, _ = strat.make_target(df)
    ok = valid_rows(make_features(df)) & y.notna().to_numpy()
    pos = np.arange(len(df))
    for k, (fit, val) in zip(starts, calls):
        tr = pos[(pos >= k - 400) & (pos < k) & ok & (end_pos < k - 4)]
        np.testing.assert_array_equal(val, tr[-int(np.ceil(0.2 * len(tr))):])
        both = np.concatenate([fit, val])
        assert both.min() >= k - 400 and both.max() < k, "fit/검증 모두 학습 창 안"
        assert end_pos[both].max() < k - 4, "학습·검증 라벨은 재학습 시점 - embargo 이전에 확정돼야 함"
        assert fit.max() < val.min() and end_pos[fit].max() < val.min() - 4, "fit 라벨이 검증셋과 겹치면 안 됨"


def test_overfit_resistant_defaults():
    p = MLStrategy.default_params
    assert p["num_leaves"] <= 15 and p["min_child_samples"] >= 50 and p["learning_rate"] == 0.05
    assert p["feature_fraction"] == 0.8 and p["bagging_fraction"] == 0.8 and p["valid_fraction"] == 0.2
    pred = MLStrategy().fit_predict(make_data("crypto", False))
    trees = [ff.n_trees for ff in pred.folds if ff.trained]
    assert trees and max(trees) < MLStrategy.default_params["n_estimators"], "early stopping 이 동작해야 함"


def test_positions_follow_oos_probability():
    df = make_data("crypto", False)
    strat = MLStrategy(allow_short=True, threshold=0.6)
    pred = strat.fit_predict(df)
    pos = strat.generate(df)
    p = pred.oos_proba
    assert (pos[p > 0.6] == 1).all() and (pos[p < 0.4] == -1).all()
    assert (pos[p.isna() | ((p >= 0.4) & (p <= 0.6))] == 0).all()
    assert (pos.iloc[: strat.warmup_bars] == 0).all()


def test_no_model_state_kept_between_calls():
    """generate() 는 매번 새로 학습한다. 전체 기간 모델을 인스턴스에 저장하지 않는다."""
    df = make_data("crypto", False)
    strat = MLStrategy()
    before = dict(vars(strat))
    a = strat.generate(df)
    assert vars(strat).keys() == before.keys()
    b = strat.generate(df.iloc[:700])
    pd.testing.assert_series_equal(a.iloc[:700], b)


def test_short_data_gives_flat_position():
    df = make_data("crypto", False).iloc[:450]
    pos = MLStrategy().generate(df)
    assert (pos == 0).all() and pos.index.equals(df.index)


@pytest.mark.parametrize("bad", [{"label": "nope"}, {"threshold": 0.4}, {"threshold": 1.0}, {"retrain_every": 0}])
def test_invalid_params_raise(bad):
    with pytest.raises(ValueError):
        MLStrategy(**bad).generate(make_data("crypto", False))
