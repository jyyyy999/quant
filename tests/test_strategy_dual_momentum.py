"""이중 모멘텀 전략의 리밸런싱 시점·절대 필터·가중치 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies import get_strategy

IDX = pd.date_range("2020-01-01", periods=120, freq="D")
MONTHS = IDX.month


def _series(returns_by_month: dict[int, float]) -> np.ndarray:
    returns = np.zeros(len(IDX))
    for month, daily in returns_by_month.items():
        returns[MONTHS == month] = daily
    return 100.0 * np.cumprod(1.0 + returns)


def _panel(**returns_by_asset: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({name: _series(returns) for name, returns in returns_by_asset.items()}, index=IDX)


def test_monthly_rebalance_and_relative_ranking():
    panel = _panel(
        A={1: 0.005, 2: -0.005, 3: 0.005, 4: 0.005},
        B={1: -0.005, 2: 0.005, 3: -0.005, 4: -0.005},
        C={1: 0.001, 2: 0.001, 3: 0.001, 4: 0.001},
    )
    strat = get_strategy("dual_momentum", lookback=21, top_n=1, abs_threshold=0.0)
    out = strat.generate(panel)

    assert (out.iloc[: strat.warmup_bars].abs().sum(axis=1) == 0).all()
    assert out.loc["2020-02-01"].to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0}
    assert out.loc["2020-02-15"].to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0}  # 월중 유지
    assert out.loc["2020-03-01"].to_dict() == {"A": 0.0, "B": 1.0, "C": 0.0}
    assert out.loc["2020-04-01"].to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0}

    changed = out.diff().abs().sum(axis=1) > 1e-12
    assert list(changed.index[changed].strftime("%Y-%m-%d")) == [
        "2020-02-01", "2020-03-01", "2020-04-01"]


def test_absolute_momentum_filter_goes_to_cash():
    panel = _panel(
        A={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
        B={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
        C={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
    )
    strat = get_strategy("dual_momentum", lookback=21, top_n=2, abs_threshold=0.0)
    out = strat.generate(panel)
    assert float(out.abs().sum().sum()) == 0.0


def test_below_abs_threshold_goes_to_cash():
    panel = _panel(
        A={1: 0.001, 2: 0.001, 3: 0.001, 4: 0.001},
        B={1: 0.002, 2: 0.002, 3: 0.002, 4: 0.002},
        C={1: 0.003, 2: 0.003, 3: 0.003, 4: 0.003},
    )
    strat = get_strategy("dual_momentum", lookback=21, top_n=2, abs_threshold=0.10)
    out = strat.generate(panel)
    assert float(out.abs().sum().sum()) == 0.0


def test_two_eligible_assets_split_equally():
    panel = _panel(
        A={1: 0.005, 2: 0.005, 3: 0.005, 4: 0.005},
        B={1: 0.003, 2: 0.003, 3: 0.003, 4: 0.003},
        C={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
    )
    strat = get_strategy("dual_momentum", lookback=21, top_n=2, abs_threshold=0.0)
    out = strat.generate(panel)
    assert out.loc["2020-02-01"].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0}


def test_fewer_candidates_than_top_n_leaves_cash():
    panel = _panel(
        A={1: 0.005, 2: 0.005, 3: 0.005, 4: 0.005},
        B={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
        C={1: -0.005, 2: -0.005, 3: -0.005, 4: -0.005},
    )
    strat = get_strategy("dual_momentum", lookback=21, top_n=2, abs_threshold=0.0)
    out = strat.generate(panel)
    row = out.loc["2020-02-01"]
    assert row.to_dict() == {"A": 0.5, "B": 0.0, "C": 0.0}
    assert float(row.sum()) == 0.5
