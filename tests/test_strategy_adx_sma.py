"""ADX+SMA 전략의 warmup 경계 회귀 테스트."""

from __future__ import annotations

import numpy as np

from quant.data import generate_synthetic
from quant.strategies import get_strategy


def test_warmup_is_first_valid_bar_when_adx_is_late():
    """slow < 2*adx_period이면 ADX가 늦게 유효해 warmup이 slow-1보다 커진다.

    ADX는 2*adx_period-2, slow SMA는 slow-1에서 처음 유효하므로
    warmup_bars는 그 둘 중 늦은 바와 정확히 같아야 한다.
    """
    strat = get_strategy("adx_sma", fast=10, slow=20, adx_period=14, adx_threshold=10.0)
    assert strat.warmup_bars == 26  # max(20-1, 2*14-2)

    df = generate_synthetic(600, market="crypto", seed=17)
    out = strat.generate(df)

    assert out.index.equals(df.index)
    assert np.isfinite(out.to_numpy()).all()
    assert (out.iloc[: strat.warmup_bars] == 0).all()
    assert (out.iloc[strat.warmup_bars:] != 0).any()


def test_high_adx_threshold_blocks_all_entries():
    strat = get_strategy("adx_sma", fast=10, slow=20, adx_period=14, adx_threshold=1000.0)
    out = strat.generate(generate_synthetic(400, market="crypto", seed=17))
    assert (out == 0.0).all()


def test_normal_threshold_still_produces_signals():
    strat = get_strategy("adx_sma", fast=10, slow=20, adx_period=14, adx_threshold=10.0)
    out = strat.generate(generate_synthetic(400, market="crypto", seed=17))
    assert (out != 0.0).any()
