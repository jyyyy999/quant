"""리서치 매트릭스 run 하나를 단일 HTML 리포트로 정리한다 (이미지는 base64 내장).

    python run.py research-report --run-id <id> [--cost2x-run-id <id>] --criteria research/criteria.yaml

입력: research/results/<run_id>/ 의 matrix.parquet, oos_returns/*.parquet, errors.json, config.yaml
(형식은 quant.research.matrix 모듈 docstring 참고). 결과: reports/research/<run_id>.html

모든 지표는 매트릭스 실행기가 저장한 비용(수수료·슬리피지·보유비용) 차감 후 OOS 수익률로 계산한다.

- 리더보드: OOS Sharpe/CAGR/MDD/거래 수는 matrix.parquet 값 그대로(엔진 지표, 봉 단위 연율화).
  Sharpe 95% 신뢰구간은 저장된 일 단위 OOS 수익률에 원형 블록 부트스트랩을 적용해 연율화한 값.
  DSR은 일 단위 관측당 Sharpe로 계산하며 n_trials = 이 run에서 시도한 전체 조합 수
  (matrix.parquet 행 + errors.json 실패 조합), sr_variance = 성공 조합 관측당 Sharpe의 표본분산.
- 전략별 PBO: 같은 전략의 (종목 × 봉간격) 조합 OOS 수익률을 날짜 교집합으로 정렬한 행렬에 CSCV 적용.
  파라미터는 각 조합의 워크포워드 창마다 이미 선택되어 있으므로 열 = 매트릭스 조합 하나.
- 선정 기준: YAML(criteria.yaml)의 모든 항목을 만족해야 통과. 값을 계산할 수 없으면(예: 비용 2배 run 없음,
  PBO 계산 불가) 보수적으로 탈락 처리하고 사유에 남긴다.
"""

from __future__ import annotations

import html
import json
import math
import operator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import kurtosis, skew

from ..engine import infer_periods_per_year
from ..report import AXIS, CSS, DIVERGING, INK, REPORT_DIR, _fig_to_b64, _img, _table, plt
from .matrix import DEFAULT_RESULTS_DIR, MATRIX_COLUMNS, read_oos_returns
from .robustness import deflated_sharpe_ratio, probability_of_backtest_overfitting, sharpe_confidence_interval

__all__ = ["DISCLAIMER", "CRITERION_METRICS", "RESEARCH_REPORT_DIR", "RunData", "load_run", "n_trials",
           "leaderboard", "strategy_pbo", "cost_comparison", "load_criteria", "evaluate_criteria",
           "build_research_report"]

DISCLAIMER = "과거 성과 ≠ 미래 수익, 생존편향·다중검정 주의"
RESEARCH_REPORT_DIR = REPORT_DIR / "research"
KEY = ["strategy", "symbol", "interval"]
OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}

# 기준 이름 → 판정 값 설명. 그 밖의 이름은 리더보드 컬럼(oos_sharpe, oos_cagr ...)을 그대로 쓴다.
CRITERION_METRICS = {
    "dsr": "Deflated Sharpe Ratio",
    "pbo": "전략별 PBO (CSCV)",
    "oos_sharpe_cost_2x": "비용 2배 run의 OOS Sharpe",
    "oos_trades": "OOS 거래 수",
    "universe_breadth": "같은 전략 조합 중 metric 조건을 만족하는 비율",
    "oos_mdd": "OOS 최대낙폭 절댓값",
}
PALETTE = ["#257de0", "#f47230", "#2ba571", "#9b59d0", "#e0b100", "#d6457a", "#00a3b4", "#7f7f7f"]


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------
@dataclass
class RunData:
    run_id: str
    run_dir: Path
    matrix: pd.DataFrame                      # MATRIX_COLUMNS, 인덱스 0..n-1
    returns: dict[int, pd.Series]             # matrix 행 인덱스 → 일 단위 OOS 순수익률
    errors: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def market(self) -> str:
        """연율화에 쓰는 시장 구분 (MatrixConfig.asset_market과 같은 규칙)."""
        data = self.config.get("data") or {}
        source = data.get("source", "synthetic")
        if source == "binance":
            return "crypto"
        if source == "yfinance":
            return "stock"
        return str(data.get("market", "crypto"))


def load_run(run_id: str, results_dir: str | Path = DEFAULT_RESULTS_DIR) -> RunData:
    run_dir = Path(results_dir) / run_id
    path = run_dir / "matrix.parquet"
    if not path.exists():
        raise FileNotFoundError(f"matrix.parquet이 없습니다: {path}")
    matrix = pd.read_parquet(path)
    missing = [c for c in MATRIX_COLUMNS if c not in matrix.columns]
    if missing:
        raise ValueError(f"matrix.parquet 컬럼 누락: {missing}")
    matrix = matrix[list(MATRIX_COLUMNS)].reset_index(drop=True)
    returns = {i: read_oos_returns(run_dir, p).astype(float).dropna() for i, p in matrix["oos_returns_path"].items()}
    errors_path, config_path = run_dir / "errors.json", run_dir / "config.yaml"
    errors = json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.exists() else []
    config = (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}) if config_path.exists() else {}
    return RunData(run_id, run_dir, matrix, returns, errors, config)


def n_trials(run: RunData) -> int:
    """이 run에서 시도한 전체 조합 수 = 성공 조합(matrix 행) + 실패 조합(errors.json)."""
    return len(run.matrix) + len(run.errors)


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------
def _per_obs_sharpe(r: pd.Series) -> float:
    sd = r.std(ddof=1) if len(r) > 1 else math.nan
    return float(r.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else math.nan


def leaderboard(run: RunData, *, n_bootstrap: int = 2000, seed: int = 0) -> pd.DataFrame:
    """조합별 OOS 지표 + Sharpe 95% CI(블록 부트스트랩, 연율화) + DSR. OOS Sharpe 내림차순."""
    trials = n_trials(run)
    sr = {i: _per_obs_sharpe(r) for i, r in run.returns.items()}
    finite = np.array([v for v in sr.values() if np.isfinite(v)])
    sr_var = float(finite.var(ddof=1)) if len(finite) > 1 else 0.0
    rows = []
    for i, row in run.matrix.iterrows():
        r = run.returns[i]
        lo = hi = dsr = math.nan
        ci_note = dsr_note = ""
        if len(r) <= 2 or np.ptp(r.to_numpy()) == 0:
            ci_note = dsr_note = f"OOS 수익률 {len(r)}개 또는 변동 없음"
        else:
            ann = math.sqrt(infer_periods_per_year(pd.DatetimeIndex(r.index), run.market, "1d"))
            try:
                lo, hi = (v * ann for v in sharpe_confidence_interval(r.to_numpy(), 0.05, "bootstrap",
                                                                     n_bootstrap=n_bootstrap, seed=seed))
            except ValueError as e:
                ci_note = str(e)
            try:
                dsr = deflated_sharpe_ratio(sr[i], trials, len(r), float(skew(r)),
                                            float(kurtosis(r, fisher=False)), sr_var)
            except ValueError as e:
                dsr_note = str(e)
        rows.append({**{k: row[k] for k in KEY}, "oos_sharpe": row["oos_sharpe"], "sharpe_ci_low": lo,
                     "sharpe_ci_high": hi, "dsr": dsr, "oos_cagr": row["oos_cagr"], "oos_mdd": row["oos_mdd"],
                     "oos_trades": row["oos_trades"], "is_sharpe": row["is_sharpe"], "cost_bps": row["cost_bps"],
                     "n_obs": len(r), "n_trials": trials, "ci_note": ci_note, "dsr_note": dsr_note})
    cols = [*KEY, "oos_sharpe", "sharpe_ci_low", "sharpe_ci_high", "dsr", "oos_cagr", "oos_mdd", "oos_trades",
            "is_sharpe", "cost_bps", "n_obs", "n_trials", "ci_note", "dsr_note"]
    board = pd.DataFrame(rows, columns=cols)
    return board.sort_values("oos_sharpe", ascending=False, na_position="last", kind="stable").reset_index(drop=True)


def strategy_pbo(run: RunData, max_splits: int = 16) -> pd.DataFrame:
    """전략별 CSCV PBO. 열 = 그 전략의 (종목 × 봉간격) 조합, 행 = 공통 OOS 날짜."""
    rows = []
    for strategy, group in run.matrix.groupby("strategy", sort=False):
        cols = {f"{r.symbol}·{r.interval}": run.returns[i] for i, r in group.iterrows()}
        panel = pd.DataFrame(cols).dropna()
        n_obs = len(panel)
        n_splits = min(max_splits, (n_obs // 4) // 2 * 2)  # 블록당 4개 이상 관측
        pbo, note = math.nan, ""
        if len(cols) < 2:
            note = "조합 2개 미만"
        elif n_splits < 2:
            note = f"공통 OOS 관측 부족 ({n_obs})"
        else:
            try:
                pbo, _ = probability_of_backtest_overfitting(panel, n_splits)
            except ValueError as e:
                note = str(e)
        rows.append({"strategy": strategy, "pbo": pbo, "n_combos": len(cols), "n_obs": n_obs,
                     "n_splits": n_splits if np.isfinite(pbo) else math.nan, "note": note})
    return pd.DataFrame(rows, columns=["strategy", "pbo", "n_combos", "n_obs", "n_splits", "note"])


def cost_comparison(run: RunData, run_2x: RunData) -> pd.DataFrame:
    """같은 (전략, 종목, 간격)을 비용 1배/2배 run으로 나란히 비교."""
    cols = ["oos_sharpe", "oos_cagr", "oos_mdd", "oos_trades", "cost_bps"]
    a = run.matrix[KEY + cols]
    b = run_2x.matrix[KEY + cols]
    out = a.merge(b, on=KEY, how="outer", suffixes=("_1x", "_2x"))
    out["sharpe_change"] = out["oos_sharpe_2x"] - out["oos_sharpe_1x"]
    out["cagr_change"] = out["oos_cagr_2x"] - out["oos_cagr_1x"]
    return out.sort_values("oos_sharpe_1x", ascending=False, na_position="last", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 선정 기준
# ---------------------------------------------------------------------------
def load_criteria(path: str | Path) -> dict[str, dict[str, Any]]:
    """criteria.yaml → {이름: 항목}. op/value를 검증한다."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"선정 기준 파일이 없습니다: {p} (예시: tests/fixtures/criteria.yaml)")
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    items = doc.get("criteria") if isinstance(doc, dict) else None
    if not isinstance(items, dict) or not items:
        raise ValueError(f"criteria: 매핑이 필요합니다: {p}")
    for name, c in items.items():
        if not isinstance(c, dict) or c.get("op") not in OPS or not isinstance(c.get("value"), (int, float)):
            raise ValueError(f"기준 {name}: op({', '.join(OPS)})와 숫자 value가 필요합니다")
        if name == "universe_breadth" and c.get("metric_op", ">") not in OPS:
            raise ValueError(f"기준 {name}: metric_op가 올바르지 않습니다")
    return items


def _criterion_values(name: str, c: dict[str, Any], board: pd.DataFrame, pbo: pd.DataFrame,
                      cost: pd.DataFrame | None) -> tuple[pd.Series, str | pd.Series]:
    """기준 하나의 조합별 판정 값과 (값이 없을 때의) 사유 — 사유는 공통 문자열 또는 조합별 Series."""
    if name == "dsr":
        note = board["dsr_note"] if "dsr_note" in board else pd.Series("", index=board.index)
        return board["dsr"], "DSR 계산 불가" + note.map(lambda n: f": {n}" if n else "")
    if name == "pbo":
        p = pbo.set_index("strategy")
        note = board["strategy"].map(p["note"]).fillna("해당 전략 PBO 없음")
        return board["strategy"].map(p["pbo"]), "PBO 계산 불가" + note.map(lambda n: f": {n}" if n else "")
    if name == "oos_sharpe_cost_2x":
        if cost is None:
            return pd.Series(np.nan, index=board.index), "비용 2배 run 없음"
        # 실제로 비용을 cost_multiplier배로 올린 run인지 조합마다 확인한다. 아니면 판정 불가(NaN) → 탈락.
        mult = float(c.get("cost_multiplier", 2.0))
        m = board[KEY].merge(cost[KEY + ["oos_sharpe_2x", "cost_bps_1x", "cost_bps_2x"]], on=KEY, how="left")
        values, why = [], []
        for v, b1, b2 in zip(m["oos_sharpe_2x"], m["cost_bps_1x"], m["cost_bps_2x"]):
            if not np.isfinite(b2):
                values.append(math.nan)
                why.append("비용 2배 run에 해당 조합 없음")
            elif not np.isfinite(b1) or b1 <= 0:
                values.append(math.nan)
                why.append(f"1배 run 비용 {b1:g}bps — 비용 비율 확인 불가")
            elif not math.isclose(b2 / b1, mult, rel_tol=1e-6):
                values.append(math.nan)
                why.append(f"비용 비율 {b2 / b1:g}배 ≠ 기준 {mult:g}배")
            else:
                values.append(v)
                why.append("비용 2배 run의 OOS Sharpe 없음")
        return pd.Series(values, index=board.index, dtype=float), pd.Series(why, index=board.index)
    if name == "oos_mdd":
        return board["oos_mdd"].abs(), "MDD 없음"
    if name == "universe_breadth":
        metric = c.get("metric", "oos_sharpe")
        hit = OPS[c.get("metric_op", ">")](board[metric], float(c.get("metric_value", 0.0)))
        share = hit.groupby(board["strategy"]).mean()
        return board["strategy"].map(share), "breadth 계산 불가"
    col = c.get("metric", name)
    if col not in board.columns:
        raise ValueError(f"알 수 없는 기준 지표: {name} (지원: {', '.join([*CRITERION_METRICS, *board.columns])})")
    return board[col], f"{col} 없음"


def evaluate_criteria(board: pd.DataFrame, pbo: pd.DataFrame, criteria: dict[str, dict[str, Any]],
                      cost: pd.DataFrame | None = None) -> pd.DataFrame:
    """조합별 통과/탈락.

    반환: KEY + 기준별 값 + passed(bool) + failed(탈락 기준 이름 리스트) + reasons(문자열)
    + na_reasons(조합별 dict: 기준 이름 → 값을 계산할 수 없었던 사유).
    """
    out = board[KEY].copy()
    failed: list[list[str]] = [[] for _ in range(len(board))]
    reasons: list[list[str]] = [[] for _ in range(len(board))]
    na_reasons: list[dict[str, str]] = [{} for _ in range(len(board))]
    for name, c in criteria.items():
        values, missing = _criterion_values(name, c, board, pbo, cost)
        missing_list = list(missing) if isinstance(missing, pd.Series) else [missing] * len(board)
        out[name] = values.to_numpy()
        op, threshold = c["op"], float(c["value"])
        for pos, v in enumerate(values.to_numpy(dtype=float)):
            if not np.isfinite(v):
                failed[pos].append(name)
                reasons[pos].append(f"{name}: {missing_list[pos]}")
                na_reasons[pos][name] = missing_list[pos]
            elif not OPS[op](v, threshold):
                failed[pos].append(name)
                reasons[pos].append(f"{name} {v:.3g} (기준 {op} {threshold:g})")
    out["passed"] = [not f for f in failed]
    out["failed"] = failed
    out["reasons"] = ["; ".join(r) for r in reasons]
    out["na_reasons"] = na_reasons
    return out


# ---------------------------------------------------------------------------
# 차트
# ---------------------------------------------------------------------------
def plot_sharpe_heatmap(matrix: pd.DataFrame) -> str:
    m = matrix.copy()
    m["row"] = m["strategy"] if m["interval"].nunique() == 1 else m["strategy"] + " · " + m["interval"]
    pivot = m.pivot_table(index="row", columns="symbol", values="oos_sharpe", aggfunc="mean", sort=False)
    vals = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * pivot.shape[1] + 2.5), max(2.5, 0.5 * pivot.shape[0] + 1.3)))
    finite = vals[np.isfinite(vals)]
    lim = max(np.abs(finite).max() if finite.size else 1.0, 1e-6)
    ax.imshow(vals, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [str(c) for c in pivot.columns], rotation=45 if pivot.shape[1] > 8 else 0)
    ax.set_yticks(range(pivot.shape[0]), [str(r) for r in pivot.index])
    ax.grid(False)
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, "N/A" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if np.isfinite(v) and abs(v) > 0.7 * lim else INK)
    ax.set_title("OOS Sharpe — strategy × symbol")
    return _fig_to_b64(fig)


def plot_is_vs_oos(matrix: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, (strategy, g) in enumerate(matrix.groupby("strategy", sort=False)):
        ax.scatter(g["is_sharpe"], g["oos_sharpe"], s=28, color=PALETTE[k % len(PALETTE)], label=str(strategy),
                   alpha=0.85, edgecolor="white", linewidth=0.5)
    both = matrix[["is_sharpe", "oos_sharpe"]].to_numpy(dtype=float)
    both = both[np.isfinite(both)]
    lo, hi = (float(both.min()), float(both.max())) if both.size else (-1.0, 1.0)
    pad = 0.05 * (hi - lo or 1.0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, lw=1, ls="--", label="OOS = IS")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("in-sample Sharpe (selected params, window mean)")
    ax.set_ylabel("out-of-sample Sharpe")
    ax.set_title("IS vs OOS Sharpe (below the diagonal = decay)")
    ax.legend(loc="best", fontsize=8)
    return _fig_to_b64(fig)


# ---------------------------------------------------------------------------
# 조립
# ---------------------------------------------------------------------------
def _num(v: Any, fmt: str, reason: str = "") -> str:
    """숫자 포맷. 값이 없거나 NaN/inf이면 'N/A (사유)' — 표에 nan이나 0으로 보이지 않게 한다."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = math.nan
    if np.isfinite(f):
        return format(f, fmt)
    return f"N/A ({reason})" if reason else "N/A"


def _pct(v: Any, reason: str = "") -> str:
    return _num(v, ".2%", reason)


def _fmt_board(board: pd.DataFrame) -> pd.DataFrame:
    t = board[KEY].copy()
    na = "matrix.parquet 값 없음"
    t["OOS Sharpe"] = board["oos_sharpe"].map(lambda v: _num(v, ".2f", na))
    t["Sharpe 95% CI"] = [f"[{a:.2f}, {b:.2f}]" if np.isfinite([a, b]).all()
                          else _num(math.nan, "", note or "계산 불가")
                          for a, b, note in zip(board["sharpe_ci_low"], board["sharpe_ci_high"], board["ci_note"])]
    t["DSR"] = [_num(v, ".3f", note or "계산 불가") for v, note in zip(board["dsr"], board["dsr_note"])]
    t["OOS CAGR"] = board["oos_cagr"].map(lambda v: _pct(v, na))
    t["OOS MDD"] = board["oos_mdd"].map(lambda v: _pct(v, na))
    t["거래 수"] = board["oos_trades"].map(lambda v: _num(v, ".0f", na))
    t["IS Sharpe"] = board["is_sharpe"].map(lambda v: _num(v, ".2f", na))
    t["비용(bps)"] = board["cost_bps"].map(lambda v: _num(v, "g", na))
    t["OOS 일수"] = board["n_obs"]
    return t


def _cost_note(run: RunData) -> str:
    costs = run.config.get("costs") or {}
    bps = sorted(set(run.matrix["cost_bps"].dropna().astype(float)))
    parts = [f"편도 {', '.join(f'{b:g}' for b in bps) or '?'}bps (fee+slippage)"]
    if costs:
        parts.append(f"fee {costs.get('fee_bps', '?')}bps + slippage {costs.get('slippage_bps', '?')}bps, "
                     f"보유비용 연 {float(costs.get('holding_cost_annual', 0)) * 100:g}% "
                     f"({costs.get('holding_cost_side', 'both')})")
    if run.config.get("funding"):
        parts.append(f"funding: {run.config.get('funding')}")
    if not costs:
        parts.append("config.yaml 없음 — 보유비용 가정 미상")
    return " · ".join(parts)


def _cost_section(run: RunData, run_2x: RunData | None, cost: pd.DataFrame | None,
                  criteria: dict[str, dict[str, Any]] | None) -> str:
    parts = ["<h2 id='cost'>비용 민감도 (1배 vs 2배)</h2>"]
    if run_2x is None or cost is None:
        parts.append("<p class='sub'>비용 2배 run이 지정되지 않아 비교를 생략했습니다 "
                     "(<code>--cost2x-run-id</code>). 비용 2배 기준은 판정 불가로 탈락 처리됩니다.</p>")
        return "".join(parts)
    b1 = sorted(set(run.matrix["cost_bps"].dropna().astype(float)))
    b2 = sorted(set(run_2x.matrix["cost_bps"].dropna().astype(float)))
    parts.append(f"<p class='sub'>1배 run <code>{html.escape(run.run_id)}</code> (편도 {b1}bps) vs 2배 run "
                 f"<code>{html.escape(run_2x.run_id)}</code> (편도 {b2}bps)</p>")
    expected = float(((criteria or {}).get("oos_sharpe_cost_2x") or {}).get("cost_multiplier", 2.0))
    if len(b1) == 1 and len(b2) == 1 and b1[0] > 0 and not math.isclose(b2[0] / b1[0], expected, rel_tol=1e-6):
        parts.append(f"<div class='warn'>비용 비율이 {b2[0] / b1[0]:.3g}배로 기대값 {expected:g}배와 다릅니다. "
                     "같은 설정의 비용 1배/2배 run인지 확인하세요.</div>")
    unmatched = cost["oos_sharpe_1x"].isna() | cost["oos_sharpe_2x"].isna()
    if unmatched.any():
        parts.append(f"<div class='warn'>한쪽 run에만 있는 조합 {int(unmatched.sum())}개 (표에 '-'로 표시)</div>")
    t = cost[KEY].copy()
    gone = {s: cost[f"cost_bps_{s}"].isna() for s in ("1x", "2x")}  # cost_bps는 matrix 모든 행에 있다
    for col, fmt in (("oos_sharpe", ".2f"), ("oos_cagr", ".2%"), ("oos_mdd", ".2%"), ("oos_trades", ".0f")):
        for s in ("1x", "2x"):
            why = [f"{s} run에 조합 없음" if g else "matrix.parquet 값 없음" for g in gone[s]]
            t[f"{col}_{s}"] = [_num(v, fmt, w) for v, w in zip(cost[f"{col}_{s}"], why)]
    why = ["한쪽 run에 조합 없음" if g else "값 없음" for g in gone["1x"] | gone["2x"]]
    t["Sharpe 변화"] = [_num(v, "+.2f", w) for v, w in zip(cost["sharpe_change"], why)]
    t["CAGR 변화"] = [_num(v, "+.2%", w) for v, w in zip(cost["cagr_change"], why)]
    parts.append(f"<div class='scroll'>{_table(t, index=False)}</div>")
    return "".join(parts)


def _criteria_section(verdict: pd.DataFrame | None, criteria: dict[str, dict[str, Any]] | None,
                      criteria_path: Path | None) -> str:
    parts = ["<h2 id='criteria'>선정 기준 판정</h2>"]
    if verdict is None or criteria is None:
        parts.append("<p class='sub'>선정 기준 파일이 지정되지 않았습니다.</p>")
        return "".join(parts)
    rules = "".join(f"<tr><td>{html.escape(str(n))}</td><td>{html.escape(str(c['op']))} {c['value']:g}</td>"
                    f"<td>{html.escape(str(c.get('description', CRITERION_METRICS.get(n, ''))))}</td></tr>"
                    for n, c in criteria.items())
    parts.append(f"<p class='sub'>기준 파일: <code>{html.escape(str(criteria_path))}</code> · "
                 "모든 항목을 만족해야 통과. 계산할 수 없는 값은 탈락으로 처리한다.</p>")
    parts.append(f"<table class='tbl'><tr><th>기준</th><th>조건</th><th>설명</th></tr>{rules}</table>")
    n_pass = int(verdict["passed"].sum())
    parts.append(f"<p><strong>통과 {n_pass} / {len(verdict)}</strong></p>")
    t = verdict[KEY].copy()
    for name in criteria:
        t[name] = [_num(v, ".3g", na.get(name, "값 없음")) for v, na in zip(verdict[name], verdict["na_reasons"])]
    t["판정"] = verdict["passed"].map(lambda p: "통과" if p else "탈락")
    t["탈락 사유"] = verdict["reasons"].replace("", "-")
    order = np.argsort(~verdict["passed"].to_numpy(), kind="stable")
    parts.append(f"<div class='scroll'>{_table(t.iloc[order], index=False)}</div>")
    return "".join(parts)


def build_research_report(run_id: str, cost2x_run_id: str | None = None, criteria_path: str | Path | None = None,
                          *, results_dir: str | Path = DEFAULT_RESULTS_DIR, out_path: str | Path | None = None,
                          n_bootstrap: int = 2000, seed: int = 0) -> Path:
    """리포트를 만들고 경로를 반환한다 (기본: reports/research/<run_id>.html)."""
    run = load_run(run_id, results_dir)
    run_2x = load_run(cost2x_run_id, results_dir) if cost2x_run_id else None
    criteria = load_criteria(criteria_path) if criteria_path else None

    board = leaderboard(run, n_bootstrap=n_bootstrap, seed=seed)
    pbo = strategy_pbo(run)
    cost = cost_comparison(run, run_2x) if run_2x is not None else None
    verdict = evaluate_criteria(board, pbo, criteria, cost) if criteria else None
    trials = n_trials(run)

    title = f"리서치 리포트 — {run_id}"
    parts = [f"<h1>{html.escape(title)}</h1>",
             f"<p class='sub'>생성 {datetime.now(UTC):%Y-%m-%d %H:%M} UTC · 시도 조합 {trials}개 "
             f"(성공 {len(run.matrix)}, 실패 {len(run.errors)}) · 전략 {run.matrix['strategy'].nunique()}개 × "
             f"종목 {run.matrix['symbol'].nunique()}개 × 간격 {run.matrix['interval'].nunique()}개</p>",
             f"<p class='sub'>비용 가정: {html.escape(_cost_note(run))}. 모든 성과는 비용 차감 후 워크포워드 OOS.</p>"]
    if run.errors:
        parts.append(f"<div class='warn'>실패한 조합 {len(run.errors)}개는 리더보드에서 빠졌지만 DSR의 n_trials에는 "
                     "포함됩니다 (errors.json 참고).</div>")

    parts.append("<h2 id='leaderboard'>리더보드</h2>")
    if board.empty:
        parts.append("<p>성공한 조합이 없습니다.</p>")
    else:
        parts.append(f"<p class='sub'>OOS Sharpe/CAGR/MDD/거래 수는 matrix.parquet(엔진 지표, 봉 단위 연율화). "
                     f"Sharpe 95% CI는 일 단위 OOS 수익률의 원형 블록 부트스트랩({n_bootstrap}회, 연율화). "
                     f"DSR은 n_trials = {trials} (이 run의 전체 시도 조합 수)로 다중검정을 보정한 값.</p>")
        parts.append(f"<div class='scroll'>{_table(_fmt_board(board), index=False)}</div>")

    parts.append("<h2 id='pbo'>전략별 PBO (CSCV)</h2>")
    parts.append("<p class='sub'>같은 전략의 종목·봉간격 조합 OOS 수익률을 공통 날짜로 정렬한 행렬에 CSCV를 적용. "
                 "PBO = 인샘플 최고 조합이 아웃오브샘플에서 중앙값 이하일 확률 (높을수록 선택 과최적화).</p>")
    pt = pbo.copy()
    pt["pbo"] = [_num(v, ".3f", note or "계산 불가") for v, note in zip(pbo["pbo"], pbo["note"])]
    pt["n_splits"] = [_num(v, ".0f", "PBO 미계산") for v in pbo["n_splits"]]
    parts.append(_table(pt.rename(columns={"n_combos": "조합 수", "n_obs": "공통 OOS 일수", "n_splits": "블록 수",
                                           "note": "비고"}), index=False))

    parts.append("<h2 id='heatmap'>히트맵: 전략 × 종목 OOS Sharpe</h2>")
    if not board.empty:
        parts.append(_img(plot_sharpe_heatmap(run.matrix), "OOS Sharpe heatmap"))
    parts.append("<h2 id='is-oos'>IS vs OOS Sharpe</h2>")
    if not board.empty:
        parts.append("<p class='sub'>대각선 아래 = 인샘플 대비 OOS 성과 감소. 인샘플이 높을수록 OOS가 더 떨어지면 "
                     "과최적화 신호.</p>")
        parts.append(_img(plot_is_vs_oos(run.matrix), "IS vs OOS Sharpe"))

    parts.append(_cost_section(run, run_2x, cost, criteria))
    parts.append(_criteria_section(verdict, criteria, Path(criteria_path) if criteria_path else None))

    parts.append(
        "<footer id='disclaimer'><strong>" + html.escape(DISCLAIMER) + "</strong><br/>"
        "리서치용 백테스트 결과이며 투자 권유가 아닙니다. 유니버스는 현재 시점 종목 기준일 수 있어 생존편향이 있고, "
        f"이 run에서만 {trials}개 조합을 시도했으므로 상위 결과는 다중검정으로 부풀려져 있을 수 있습니다.</footer>")

    doc = (f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'/>"
           f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
           f"<body><main>{''.join(parts)}</main></body></html>")
    path = Path(out_path) if out_path else RESEARCH_REPORT_DIR / f"{run_id}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path
