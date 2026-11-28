"""quant.ml.labels: 값 정확성 + '확정 시점(end_pos)까지의 데이터로만 결정됨' 검사."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_strategies_contract import make_data, perturb_after

from quant.ml.labels import UNKNOWN_END, direction_labels, triple_barrier_labels


def _series(values):
    return pd.Series(np.asarray(values, dtype=float), index=pd.date_range("2020-01-01", periods=len(values), tz="UTC"))


def test_direction_labels_values():
    close = _series([100, 101, 99, 102, 102, 98])
    lab = direction_labels(close, horizon=2)
    np.testing.assert_array_equal(lab["label"].to_numpy()[:4], [0, 1, 1, 0])
    assert lab["label"].iloc[4:].isna().all()
    np.testing.assert_array_equal(lab["end_pos"].to_numpy()[:4], [2, 3, 4, 5])
    assert (lab["end_pos"].iloc[4:] == UNKNOWN_END).all()
    assert lab["ret"].iloc[0] == pytest.approx(np.log(99 / 100))


def test_triple_barrier_hits_and_vertical():
    # 변동성 창 3, 폭 = 1 × σ × √h. 앞부분은 σ 추정용 잔잔한 구간
    base = [100, 100.5, 100, 100.5, 100]
    close = _series(base + [110, 111, 90, 100, 100.2, 100.1, 100.3])
    lab = triple_barrier_labels(close, horizon=2, pt_mult=1.0, sl_mult=1.0, vol_window=3)
    sigma = np.log(close).diff().rolling(3).std()
    width = sigma * np.sqrt(2)
    # i=4: 다음 바 110 → 익절 (end_pos = 5)
    assert np.log(110 / 100) >= width.iloc[4]
    assert lab["label"].iloc[4] == 1 and lab["end_pos"].iloc[4] == 5
    # i=6: 다음 바 90 → 손절 (end_pos = 7)
    assert lab["label"].iloc[6] == -1 and lab["end_pos"].iloc[6] == 7
    # 처음 vol_window 바는 σ 없음 → NaN
    assert lab["label"].iloc[:3].isna().all()
    # 마지막 바는 미확정
    assert np.isnan(lab["label"].iloc[-1]) and lab["end_pos"].iloc[-1] == UNKNOWN_END
    # end_pos 는 항상 i+1 ~ i+h 범위
    known = lab["end_pos"] != UNKNOWN_END
    off = lab["end_pos"][known].to_numpy() - np.flatnonzero(known.to_numpy())
    assert ((off >= 1) & (off <= 2)).all()


def test_triple_barrier_vertical_label_is_zero():
    close = _series([100, 100.1, 100.0, 100.1, 100.0, 100.05, 100.02, 100.04])
    lab = triple_barrier_labels(close, horizon=2, pt_mult=50, sl_mult=50, vol_window=3)
    known = lab["label"].dropna()
    assert len(known) and (known == 0).all()
    assert (lab["end_pos"][known.index] == np.flatnonzero(lab["label"].notna()) + 2).all()


@pytest.mark.parametrize("kind", ["direction", "triple_barrier"])
def test_label_determined_by_data_up_to_end_pos(kind):
    """t 이후 가격을 바꿔도 end_pos <= t 인 라벨은 그대로 (학습에 쓸 수 있는 라벨은 과거 정보만 반영)."""
    df = make_data("crypto", False)
    fn = (lambda c: direction_labels(c, 7)) if kind == "direction" else (lambda c: triple_barrier_labels(c, 7))
    base = fn(df["close"])
    rng = np.random.default_rng(0)
    for t in (100, 400, 777, 950):
        changed = fn(perturb_after(df, t, rng)["close"])
        cut = fn(df["close"].iloc[: t + 1])
        known = (base["end_pos"] <= t).to_numpy()
        assert known.sum() > 0
        pd.testing.assert_frame_equal(base[known], changed[known])
        pd.testing.assert_frame_equal(base[known], cut[known[: t + 1]])
        # 절단 데이터에서 '확정'으로 나온 라벨 집합 = 원본에서 end_pos <= t 인 집합
        assert ((cut["end_pos"] <= t).to_numpy() == known[: t + 1]).all()


def test_invalid_horizon():
    with pytest.raises(ValueError):
        direction_labels(_series([1, 2, 3]), 0)
    with pytest.raises(ValueError):
        triple_barrier_labels(_series([1, 2, 3]), 0)
