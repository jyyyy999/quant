"""MLStrategy 워크포워드 평가: fold 별 IS/OOS 비교 + 피처 중요도 (리포트용).

- IS  = 각 fold 모델이 실제로 적합(fit)한 샘플/구간에서 낸 예측/성과 (낙관적, 과적합 진단용)
- val = 같은 학습 창 안의 early stopping 검증셋 (시간순 마지막 20%)
- OOS = 같은 모델이 다음 검증 구간에서 낸 예측/성과 (전략 generate()의 실제 포지션과 동일)
- 백테스트 성과는 모두 cfg 의 수수료·슬리피지·보유비용 반영
- OOS 정확도/AUC 계산에는 검증 구간 라벨(사후 실현값)을 쓴다. 평가 전용이며 학습에는 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..engine import BacktestConfig, buy_and_hold, run_backtest
from ..metrics import result_metrics
from ..research import WalkForwardResult, effective_config, oos_fee_sensitivity
from ..strategies.ml_lgbm import MLStrategy

__all__ = ["MLEvaluation", "auc_score", "evaluate_ml_strategy", "importance_table"]


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC (Mann-Whitney, 동점은 평균 순위). 한 클래스뿐이면 NaN."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _accuracy(y: np.ndarray, p: np.ndarray) -> float:
    ok = ~(np.isnan(y) | np.isnan(p))
    if not ok.any():
        return float("nan")
    return float(((p[ok] > 0.5) == (y[ok] == 1)).mean())


def importance_table(importances: list[pd.Series]) -> pd.DataFrame:
    """fold 별 gain 중요도 → fold 내 비중으로 정규화 후 평균/표준편차 (내림차순)."""
    shares = []
    for imp in importances:
        tot = imp.sum()
        if tot > 0:
            shares.append(imp / tot)
    if not shares:
        return pd.DataFrame(columns=["gain_share", "gain_share_std", "n_folds"])
    mat = pd.concat(shares, axis=1)
    out = pd.DataFrame({"gain_share": mat.mean(axis=1), "gain_share_std": mat.std(axis=1, ddof=0),
                        "n_folds": mat.shape[1]})
    out.index.name = "feature"
    return out.sort_values("gain_share", ascending=False)


@dataclass
class MLEvaluation:
    windows: pd.DataFrame          # fold 별 IS/OOS 모델·백테스트 지표
    importance: pd.DataFrame       # 피처 중요도 (gain 비중)
    wf: WalkForwardResult          # 이어붙인 OOS 결과 (oos, benchmark, target, prices)
    fee_df: pd.DataFrame           # OOS 비용 민감도 1x/2x/3x


def evaluate_ml_strategy(df: pd.DataFrame, strategy: MLStrategy, cfg: BacktestConfig) -> MLEvaluation:
    """전략의 워크포워드 재학습을 한 번 돌려 IS/OOS 비교표, 피처 중요도, OOS 백테스트를 만든다."""
    pred = strategy.fit_predict(df, in_sample=True)
    y, _ = strategy.make_target(df)
    yv = y.to_numpy(dtype=float)
    close = df["close"].copy()
    close.attrs.update(df.attrs)
    ecfg = effective_config(strategy, cfg)
    end_bound = df.index[-1] + pd.Timedelta(seconds=1)

    rows, imps = [], []
    for ff in pred.folds:
        f = ff.fold
        if not ff.trained:
            continue
        imps.append(ff.importance)
        # IS 백테스트 = fit 구간 [train_lo, 검증셋 시작). 검증셋(early stopping)은 IS 에서 제외
        is_hi = int(ff.val_idx[0]) if len(ff.val_idx) else f.test_start
        is_target = strategy.proba_to_position(ff.is_proba).reindex(close.index[f.train_lo:is_hi], fill_value=0.0)
        is_res = run_backtest(close.iloc[f.train_lo:is_hi], is_target, ecfg)
        oos_p = pred.oos_proba.iloc[f.test_start:f.test_end]
        oos_res = run_backtest(close.iloc[f.test_start:f.test_end],
                               strategy.proba_to_position(oos_p), ecfg)
        is_m, oos_m = result_metrics(is_res), result_metrics(oos_res)
        fit, val = ff.fit_idx, ff.val_idx
        p_fit = ff.is_proba.reindex(close.index[fit]).to_numpy()
        p_val = ff.is_proba.reindex(close.index[val]).to_numpy()
        test_end_ts = df.index[f.test_end] if f.test_end < len(df) else end_bound
        rows.append({
            "train_start": df.index[f.train_lo], "train_end": df.index[f.test_start], "test_end": test_end_ts,
            "n_train": ff.n_train, "n_trees": ff.n_trees,
            "is_auc": auc_score(yv[fit], p_fit), "val_auc": auc_score(yv[val], p_val),
            "oos_auc": auc_score(yv[f.test_idx], oos_p.to_numpy()),
            "is_accuracy": _accuracy(yv[fit], p_fit), "oos_accuracy": _accuracy(yv[f.test_idx], oos_p.to_numpy()),
            "is_sharpe": is_m["sharpe"], "oos_sharpe": oos_m["sharpe"],
            "is_return": is_m["total_return"], "oos_return": oos_m["total_return"],
        })
    if not rows:
        raise ValueError("학습된 fold 가 없습니다: 데이터가 train_bars + retrain_every 보다 짧거나 학습 샘플 부족")
    windows = pd.DataFrame(rows)

    start = windows["train_end"].iloc[0]
    target = strategy.proba_to_position(pred.oos_proba)
    target = target[target.index >= start]
    prices = close[close.index >= start]
    oos = run_backtest(prices, target, ecfg)
    bench = buy_and_hold(prices, cfg)
    wf = WalkForwardResult(windows, oos, bench, target, prices)
    return MLEvaluation(windows, importance_table(imps), wf, oos_fee_sensitivity(wf, cfg))
