"""quant.ml.cv: purge + embargo 워크포워드 분할 검사."""

from __future__ import annotations

import numpy as np
import pytest

from quant.ml.cv import chronological_holdout, purged_walk_forward_splits
from quant.ml.labels import UNKNOWN_END


def _end_pos(n, h):
    e = np.arange(n) + h
    e[e >= n] = UNKNOWN_END
    return e


@pytest.mark.parametrize("h,embargo", [(1, 0), (5, 0), (5, 3), (20, 10)])
def test_purge_and_embargo_remove_overlapping_labels(h, embargo):
    n = 1000
    end = _end_pos(n, h)
    folds = purged_walk_forward_splits(end, test_size=100, train_size=300, embargo=embargo)
    assert len(folds) == 7
    for f in folds:
        assert len(f.train_idx) > 0
        assert f.train_idx.max() < f.test_start, "학습 샘플은 검증 구간보다 과거"
        assert end[f.train_idx].max() < f.test_start - embargo, "라벨이 검증 구간(+embargo)과 겹치면 안 됨"
        assert f.train_idx.min() >= f.test_start - 300
        # purge 가 정확히 h + embargo 개를 제거 (창 내 연속 위치)
        assert len(f.train_idx) == 300 - h - embargo
        np.testing.assert_array_equal(f.test_idx, np.arange(f.test_start, f.test_end))


def test_variable_label_end_purge():
    """트리플 배리어처럼 확정 시점이 제각각이면 확정 시점 기준으로 제외."""
    n = 50
    end = np.arange(n) + 1
    end[25] = 40  # 늦게 확정되는 샘플
    end[28] = 29
    folds = purged_walk_forward_splits(end, test_size=10, first_test=30, embargo=0)
    f = folds[0]
    assert 25 not in f.train_idx and 28 in f.train_idx and 29 not in f.train_idx


def test_folds_are_anchored_so_truncation_only_drops_tail():
    end = _end_pos(1000, 5)
    full = purged_walk_forward_splits(end, test_size=100, train_size=300, embargo=2)
    cut_n = 655
    cut = purged_walk_forward_splits(_end_pos(cut_n, 5), test_size=100, train_size=300, embargo=2)
    assert [f.test_start for f in cut] == [f.test_start for f in full if f.test_start < cut_n]
    for a, b in zip(cut, full):
        np.testing.assert_array_equal(a.train_idx, b.train_idx)
    assert cut[-1].test_end == cut_n


def test_expanding_window_and_sample_mask():
    end = _end_pos(500, 3)
    mask = np.ones(500, dtype=bool)
    mask[:60] = False
    folds = purged_walk_forward_splits(end, test_size=100, train_size=None, first_test=200, sample_mask=mask)
    assert [f.test_start for f in folds] == [200, 300, 400]
    for f in folds:
        assert f.train_lo == 0 and f.train_idx.min() == 60
        assert f.train_idx.max() == f.test_start - 4


def test_invalid_args():
    with pytest.raises(ValueError):
        purged_walk_forward_splits(np.arange(10), test_size=0)
    with pytest.raises(ValueError):
        purged_walk_forward_splits(np.arange(10), test_size=2, embargo=-1)


@pytest.mark.parametrize("h,embargo", [(1, 0), (5, 3)])
def test_chronological_holdout_inside_train_window(h, embargo):
    end = _end_pos(1000, h)
    f = purged_walk_forward_splits(end, test_size=100, train_size=300, embargo=embargo)[2]
    fit, val = chronological_holdout(f.train_idx, end, 0.2, embargo)
    n_val = int(np.ceil(0.2 * len(f.train_idx)))
    np.testing.assert_array_equal(val, f.train_idx[-n_val:])
    assert set(val) <= set(f.train_idx) and set(fit) <= set(f.train_idx), "검증셋은 학습 창 안에서만"
    assert val.max() < f.test_start
    assert fit.max() < val.min() and end[fit].max() < val.min() - embargo
    assert len(fit) == len(f.train_idx) - n_val - h - embargo
    assert not set(fit) & set(val)


def test_chronological_holdout_edge_cases():
    idx = np.array([5, 1, 3, 2, 4])  # 정렬 안 된 입력도 시간순으로 처리
    fit, val = chronological_holdout(idx, np.arange(10), 0.4)
    np.testing.assert_array_equal(val, [4, 5])
    np.testing.assert_array_equal(fit, [1, 2, 3])
    fit, val = chronological_holdout(idx, np.arange(10), 0.0)
    assert len(val) == 0 and len(fit) == 5
    with pytest.raises(ValueError):
        chronological_holdout(idx, np.arange(10), 1.0)
