"""Purged + embargo 워크포워드 CV.

워크포워드이므로 학습 샘플은 항상 검증 구간보다 과거에 있다. 그래도 라벨이 미래 구간을 덮으면
(예: 바 i의 라벨 = close[i+h]/close[i]) 검증 구간 시작 직전 샘플의 라벨이 검증 구간 가격을 포함해
누수가 생긴다. 이를 막기 위해:

- purge  : 라벨 확정 위치 end_pos[i] 가 검증 구간 시작(test_start) 이상인 학습 샘플 제거.
           → 남는 학습 라벨은 모두 test_start 이전 바 종가에서 이미 실현된 것.
- embargo: 추가로 end_pos[i] >= test_start - embargo 인 샘플도 제거 (학습 끝과 검증 시작 사이 간격).
           피처/라벨의 자기상관이 경계 너머로 번지는 것을 흡수하는 안전 여유.

즉 학습 샘플 조건:  train_lo <= i < test_start  그리고  end_pos[i] < test_start - embargo.

검증 구간은 데이터 시작에 고정(anchored)된 격자 [first_test + m·test_size, ...) 로 잘린다.
→ 데이터 끝을 잘라도(truncate) 앞쪽 fold 들은 그대로 → 전략의 시점별 재학습 결과가 재현 가능.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Fold", "chronological_holdout", "purged_walk_forward_splits"]


@dataclass(frozen=True)
class Fold:
    train_idx: np.ndarray   # 학습 샘플 정수 위치 (purge/embargo 적용 후)
    test_idx: np.ndarray    # 검증(예측) 바 정수 위치 [test_start, test_end)
    train_lo: int           # 학습 창 시작 위치 (purge 전)
    test_start: int
    test_end: int           # 미포함


def purged_walk_forward_splits(end_pos: np.ndarray, test_size: int, train_size: int | None = None,
                               first_test: int | None = None, embargo: int = 0,
                               sample_mask: np.ndarray | None = None) -> list[Fold]:
    """워크포워드 fold 목록.

    end_pos     : 각 바 라벨의 확정 위치 (labels.* 의 end_pos). 미확정은 큰 값 → 자동 제외
    test_size   : 검증 구간 길이 (= 재학습 주기, 바)
    train_size  : 롤링 학습 창 길이 (바). None 이면 확장(expanding) 창
    first_test  : 첫 검증 구간 시작 위치. 기본값 train_size (없으면 test_size)
    embargo     : purge 외 추가 간격 (바)
    sample_mask : 추가로 학습에서 제외할 샘플(False) 지정, 예: 피처 NaN
    """
    end_pos = np.asarray(end_pos)
    n = len(end_pos)
    if test_size < 1:
        raise ValueError("test_size >= 1 이어야 합니다")
    if embargo < 0:
        raise ValueError("embargo >= 0 이어야 합니다")
    start = first_test if first_test is not None else (train_size if train_size is not None else test_size)
    if start < 1:
        raise ValueError("first_test >= 1 이어야 합니다")
    mask = np.ones(n, dtype=bool) if sample_mask is None else np.asarray(sample_mask, dtype=bool)
    pos = np.arange(n)
    folds: list[Fold] = []
    for test_start in range(start, n, test_size):
        test_end = min(test_start + test_size, n)
        lo = 0 if train_size is None else max(0, test_start - train_size)
        keep = (pos >= lo) & (pos < test_start) & mask & (end_pos < test_start - embargo)
        folds.append(Fold(train_idx=pos[keep], test_idx=pos[test_start:test_end], train_lo=lo,
                          test_start=test_start, test_end=test_end))
    return folds


def chronological_holdout(train_idx: np.ndarray, end_pos: np.ndarray, valid_fraction: float,
                          embargo: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """학습 창 *안에서* 시간순 마지막 valid_fraction 을 검증셋(early stopping 용)으로 뗀다.

    train_idx 는 이미 fold 의 purge/embargo 가 적용된 학습 샘플 (전부 검증 구간 이전, 라벨 확정도 이전).
    검증셋 = train_idx 중 시간순 마지막 ceil(fraction·N)개. 학습(fit)셋에도 같은 규칙으로 purge + embargo:
    fit 샘플은 val_start 이전이고 라벨 확정 위치 end_pos < val_start - embargo.
    → 검증셋은 fold 의 test 구간과도, fit 셋의 라벨과도 겹치지 않는다.
    반환: (fit_idx, val_idx). valid_fraction <= 0 이면 (train_idx, 빈 배열).
    """
    train_idx = np.sort(np.asarray(train_idx))
    if not 0 <= valid_fraction < 1:
        raise ValueError("valid_fraction 은 [0, 1) 범위")
    n_val = int(np.ceil(valid_fraction * len(train_idx)))
    if n_val == 0:
        return train_idx, train_idx[:0]
    val_idx = train_idx[-n_val:]
    val_start = int(val_idx[0])
    head = train_idx[:-n_val]
    fit_idx = head[np.asarray(end_pos)[head] < val_start - embargo]
    return fit_idx, val_idx
