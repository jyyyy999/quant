"""quant.ml.features 룩어헤드 검사.

0단계 계약 테스트와 같은 방식: 랜덤 시점 t 이후 가격(+거래량)을 랜덤하게 바꾸거나 t에서 절단해도
t까지의 피처가 완전히 같아야 한다. 검사 자체의 검출력도 미래를 엿보는 피처로 확인한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_strategies_contract import _seed, make_data, perturb_after

from quant.ml.features import FEATURE_COLUMNS, REQUIRED_COLUMNS, feature_warmup, make_features, valid_rows


def perturb_with_volume(df: pd.DataFrame, t: int, rng: np.random.Generator) -> pd.DataFrame:
    out = perturb_after(df, t, rng)
    if "volume" in out.columns:
        out.iloc[t + 1:, out.columns.get_loc("volume")] *= rng.lognormal(0, 1.0, len(df) - t - 1)
    return out


def assert_features_causal(fn, df: pd.DataFrame, seed: int, n_points: int = 8) -> None:
    rng = np.random.default_rng(seed)
    base = fn(df)
    points = sorted(rng.choice(np.arange(20, len(df) - 2), size=n_points, replace=False))
    for t in points:
        for _ in range(2):
            changed = fn(perturb_with_volume(df, t, rng))
            pd.testing.assert_frame_equal(base.iloc[: t + 1], changed.iloc[: t + 1], obj=f"perturb@{t}")
        cut = df.iloc[: t + 1].copy()
        cut.attrs.update(df.attrs)
        pd.testing.assert_frame_equal(base.iloc[: t + 1], fn(cut), obj=f"truncate@{t}")


@pytest.mark.parametrize("market", ["crypto", "stock"])
def test_features_have_no_lookahead(market):
    df = make_data(market, False)
    assert_features_causal(make_features, df, seed=_seed("features", market))


def test_features_without_volume_or_hl_are_causal_and_nan():
    df = make_data("crypto", False)[["close"]]
    feats = make_features(df)
    assert feats[["range_20", "volume_z_20", "volume_ratio_5_20"]].isna().all().all()
    assert_features_causal(make_features, df, seed=3)


def test_feature_shape_and_warmup():
    df = make_data("crypto", False)
    feats = make_features(df)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats.index.equals(df.index)
    w = feature_warmup()
    assert np.isfinite(feats.iloc[w:].to_numpy()).all(), "워밍업 이후 피처는 모두 유한해야 함"
    valid = valid_rows(feats)
    assert not valid[: w - 1].any() and valid[w:].all()
    assert set(REQUIRED_COLUMNS) < set(FEATURE_COLUMNS)


def test_feature_values_match_definitions():
    df = make_data("crypto", False)
    f = make_features(df)
    logp = np.log(df["close"])
    i = 300
    assert f["ret_5"].iloc[i] == pytest.approx(logp.iloc[i] - logp.iloc[i - 5])
    r = logp.diff()
    assert f["vol_20"].iloc[i] == pytest.approx(r.iloc[i - 19:i + 1].std())
    assert f["dist_ma_20"].iloc[i] == pytest.approx(df["close"].iloc[i] / df["close"].iloc[i - 19:i + 1].mean() - 1)


# ---------------------------------------------------------------------------
# 검출력: 미래를 엿보는 피처는 반드시 걸려야 한다
# ---------------------------------------------------------------------------
def _leaky_next_return(df):
    out = make_features(df)
    out["ret_1"] = np.log(df["close"]).diff().shift(-1)
    return out


def _leaky_full_sample_zscore(df):
    out = make_features(df)
    out["vol_20"] = (out["vol_20"] - out["vol_20"].mean()) / out["vol_20"].std()
    return out


def _leaky_centered_ma(df):
    out = make_features(df)
    out["dist_ma_20"] = df["close"] / df["close"].rolling(21, center=True).mean() - 1
    return out


@pytest.mark.parametrize("fn", [_leaky_next_return, _leaky_full_sample_zscore, _leaky_centered_ma])
def test_causality_check_catches_leaky_features(fn):
    df = make_data("crypto", False)
    with pytest.raises(AssertionError):
        assert_features_causal(fn, df, seed=1)
