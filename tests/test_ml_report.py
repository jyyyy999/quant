"""quant.ml.evaluate + 리포트의 피처 중요도 / IS·OOS 섹션."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_strategies_contract import make_data

from quant.engine import BacktestConfig, buy_and_hold
from quant.metrics import result_metrics
from quant.ml.evaluate import auc_score, evaluate_ml_strategy, importance_table
from quant.ml.features import FEATURE_COLUMNS
from quant.report import build_report
from quant.research import run_strategy
from quant.strategies.ml_lgbm import MLStrategy

CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1)


def test_auc_score():
    assert auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc_score(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(auc_score(np.array([1, 1]), np.array([0.2, 0.3])))


def test_importance_table_normalizes_per_fold():
    a = pd.Series([3.0, 1.0], index=["x", "y"])
    b = pd.Series([1.0, 1.0], index=["x", "y"])
    t = importance_table([a, b, pd.Series([0.0, 0.0], index=["x", "y"])])
    assert t.index[0] == "x"
    assert t.loc["x", "gain_share"] == pytest.approx((0.75 + 0.5) / 2)
    assert t["gain_share"].sum() == pytest.approx(1.0)
    assert (t["n_folds"] == 2).all()


@pytest.fixture(scope="module")
def evaluation():
    df = make_data("crypto", False)
    strat = MLStrategy()
    return df, strat, evaluate_ml_strategy(df, strat, CFG)


def test_evaluation_windows_and_importance(evaluation):
    df, strat, ev = evaluation
    w = ev.windows
    assert len(w) == len(range(500, len(df), 100))
    for c in ("is_auc", "val_auc", "oos_auc", "is_accuracy", "oos_accuracy", "is_sharpe", "oos_sharpe", "train_end",
              "n_trees"):
        assert c in w.columns
    assert (w["train_end"] == [df.index[k] for k in range(500, len(df), 100)]).all()
    assert w["is_auc"].mean() > w["oos_auc"].mean(), "인샘플은 보통 OOS 보다 낙관적"
    assert set(ev.importance.index) == set(FEATURE_COLUMNS)
    assert ev.importance["gain_share"].sum() == pytest.approx(1.0)


def test_evaluation_oos_matches_strategy_backtest_with_costs(evaluation):
    """이어붙인 OOS 결과 = run_strategy(전략, 비용 포함)의 같은 구간 결과."""
    df, strat, ev = evaluation
    start = ev.windows["train_end"].iloc[0]
    direct = run_strategy(df, strat, CFG, start=start)
    pd.testing.assert_series_equal(ev.wf.oos.returns, direct.returns)
    assert ev.wf.oos.trading_costs.sum() > 0 and ev.wf.oos.holding_costs.sum() > 0
    free = run_strategy(df, strat, BacktestConfig(), start=start)
    assert result_metrics(free)["total_return"] > result_metrics(ev.wf.oos)["total_return"]
    assert list(ev.fee_df["cost_mult"]) == [1.0, 2.0, 3.0]


def test_report_contains_ml_sections(evaluation, tmp_path):
    df, strat, ev = evaluation
    path = build_report("ml test", ev.wf.oos, buy_and_hold(ev.wf.prices, CFG), {"x": 1}, tmp_path / "r.html",
                        "ml_lgbm (OOS)", fee_df=ev.fee_df, feature_importance=ev.importance,
                        ml_windows=ev.windows)
    text = path.read_text(encoding="utf-8")
    assert "피처 중요도" in text and "ML 워크포워드: 인샘플 vs 아웃오브샘플" in text
    assert 'alt="feature importance"' in text and 'alt="auc is vs oos"' in text and 'alt="sharpe is vs oos"' in text
    assert "vol_60" in text and "비용 민감도" in text


def test_report_without_ml_sections_unchanged(tmp_path):
    df = make_data("crypto", False)
    res = run_strategy(df, MLStrategy(), CFG)
    text = build_report("plain", res, buy_and_hold(df["close"], CFG), {}, tmp_path / "p.html").read_text(
        encoding="utf-8")
    assert "피처 중요도" not in text and "ML 워크포워드" not in text
