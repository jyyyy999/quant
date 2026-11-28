"""단일 HTML 리포트 생성 (이미지는 base64로 내장 → 파일 하나로 완결)."""

from __future__ import annotations

import base64
import html
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from .engine import BacktestResult  # noqa: E402
from .metrics import METRIC_LABELS, PCT_METRICS, drawdown, format_metric, format_table  # noqa: E402

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
DISCLAIMER = "과거 성과 ≠ 미래 수익, 생존편향·과최적화 주의"

# 색상: 카테고리 1(파랑)=전략, 2(주황)=B&H. 발산형: 빨강(음) ↔ 회색 ↔ 파랑(양)
C_STRAT, C_BENCH = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("rd_gray_bl", ["#c62f30", "#ec4647", "#efefef", "#519ced", "#1b64be"])

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 110, "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img(b64: str, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}"/>'


# ---------------------------------------------------------------------------
# 차트
# ---------------------------------------------------------------------------
def plot_equity(strat: BacktestResult, bench: BacktestResult, label: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(bench.equity.index, bench.equity.values, color=C_BENCH, lw=1.4, label="Buy & Hold")
    ax.plot(strat.equity.index, strat.equity.values, color=C_STRAT, lw=1.8, label=label)
    ax.set_yscale("log")
    ax.set_title("Equity curve (log scale, start = 1.0)")
    ax.legend(loc="upper left")
    for eq in (strat.equity, bench.equity):  # 끝값 직접 라벨
        ax.annotate(f"{eq.iloc[-1]:.2f}x", (eq.index[-1], eq.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK, fontsize=8, va="center")
    return _fig_to_b64(fig)


def plot_drawdown(strat: BacktestResult, bench: BacktestResult, label: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 2.6))
    dd_s, dd_b = drawdown(strat.equity) * 100, drawdown(bench.equity) * 100
    ax.plot(dd_b.index, dd_b.values, color=C_BENCH, lw=1.0, label="Buy & Hold")
    ax.fill_between(dd_s.index, dd_s.values, 0, color=C_STRAT, alpha=0.25, lw=0)
    ax.plot(dd_s.index, dd_s.values, color=C_STRAT, lw=1.2, label=label)
    ax.set_title("Drawdown (%)")
    ax.legend(loc="lower left")
    return _fig_to_b64(fig)


def plot_position(strat: BacktestResult) -> str:
    fig, ax = plt.subplots(figsize=(11, 2.2))
    if strat.positions.shape[1] == 1:
        p = strat.positions.iloc[:, 0]
        ax.step(p.index, p.values, where="post", color=C_STRAT, lw=1.0)
        ax.set_title("Position held (after 1-bar shift)")
    else:
        ax.step(strat.gross_exposure.index, strat.gross_exposure.values, where="post", color=C_STRAT, lw=1.0)
        n_hold = (strat.positions.abs() > 1e-12).sum(axis=1)
        ax.set_title(f"Gross exposure (avg holdings: {n_hold.mean():.1f} names)")
    ax.axhline(0, color=AXIS, lw=0.8)
    return _fig_to_b64(fig)


def monthly_returns(returns: pd.Series) -> pd.DataFrame:
    r = returns.copy()
    if r.index.tz is not None:
        r.index = r.index.tz_localize(None)
    m = (1 + r).resample("ME").prod() - 1
    tbl = pd.DataFrame({"year": m.index.year, "month": m.index.month, "ret": m.values})
    pv = tbl.pivot(index="year", columns="month", values="ret").reindex(columns=range(1, 13))
    yearly = (1 + r).resample("YE").prod() - 1
    pv["Year"] = yearly.values[: len(pv)]
    return pv


def plot_monthly_heatmap(returns: pd.Series) -> str:
    pv = monthly_returns(returns)
    vals = pv.to_numpy(dtype=float) * 100
    fig, ax = plt.subplots(figsize=(11, 0.38 * len(pv) + 1.2))
    lim = np.nanpercentile(np.abs(vals[:, :12]), 95) if np.isfinite(vals[:, :12]).any() else 1.0
    lim = max(lim, 1e-6)
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    ax.imshow(np.clip(vals, -lim, lim), cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(range(13), [*["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                "Nov", "Dec"], "Year"])
    ax.set_yticks(range(len(pv)), [str(y) for y in pv.index])
    ax.grid(False)
    for (i, j), v in np.ndenumerate(vals):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.7 * lim else INK)  # 진한 칸은 흰 글씨
    ax.axvline(11.5, color="white", lw=3)
    ax.set_title("Monthly returns (%) — strategy")
    return _fig_to_b64(fig)


def plot_grid_heatmap(pivot: pd.DataFrame, metric: str) -> str:
    vals = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * pivot.shape[1] + 2), max(2.5, 0.6 * pivot.shape[0] + 1.2)))
    finite = vals[np.isfinite(vals)]
    lim = max(np.abs(finite).max() if finite.size else 1.0, 1e-6)
    ax.imshow(vals, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [str(c) for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), [str(r) for r in pivot.index])
    ax.set_xlabel(str(pivot.columns.name))
    ax.set_ylabel(str(pivot.index.name))
    ax.grid(False)
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, "-" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if np.isfinite(v) and abs(v) > 0.7 * lim else INK)
    ax.set_title(f"Parameter grid — {metric}")
    return _fig_to_b64(fig)


def plot_grid_line(grid_df: pd.DataFrame, x: str, metric: str) -> str:
    g = grid_df.groupby(x)[metric].max().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([str(v) for v in g.index], g.values, color=C_STRAT, marker="o", ms=6)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel(x)
    ax.set_title(f"Parameter sweep — {metric}")
    return _fig_to_b64(fig)


def plot_is_oos(windows: pd.DataFrame, metric: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 3))
    x = np.arange(len(windows))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, windows[f"is_{metric}"], w, color=C_STRAT, label=f"In-sample {metric} (best)")
    ax.bar(x + w / 2 + 0.01, windows[f"oos_{metric}"], w, color=C_BENCH, label=f"Out-of-sample {metric}")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(x, [pd.Timestamp(t).strftime("%Y-%m") for t in windows["train_end"]], rotation=0)
    ax.set_xlabel("test window start")
    ax.set_title("Walk-forward: IS vs OOS")
    ax.legend(loc="upper right", ncols=2)
    return _fig_to_b64(fig)


def plot_ml_is_oos(windows: pd.DataFrame, metric: str, title: str, ref: float = 0.0) -> str:
    """ML fold 별 IS(학습 창) vs OOS(다음 검증 구간) 막대. ref = 기준선 (AUC는 0.5)."""
    fig, ax = plt.subplots(figsize=(11, 2.8))
    x = np.arange(len(windows))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, windows[f"is_{metric}"], w, color=C_STRAT, label=f"In-sample {metric} (train window)")
    ax.bar(x + w / 2 + 0.01, windows[f"oos_{metric}"], w, color=C_BENCH, label=f"Out-of-sample {metric}")
    ax.axhline(ref, color=AXIS, lw=0.8)
    step = max(1, int(np.ceil(len(windows) / 12)))
    labels = [pd.Timestamp(t).strftime("%Y-%m") for t in windows["train_end"]]
    ax.set_xticks(x[::step], labels[::step], rotation=0)
    ax.set_xlabel("test window start")
    ax.set_title(title)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    return _fig_to_b64(fig)


def plot_feature_importance(imp: pd.DataFrame, top: int = 20) -> str:
    """gain 비중 가로 막대 (오차막대 = fold 간 표준편차)."""
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(d) + 0.9))
    ax.barh(d.index.astype(str), d["gain_share"] * 100, xerr=d["gain_share_std"] * 100, color=C_STRAT,
            error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
    ax.set_xlabel("gain share (%) — mean across walk-forward folds")
    ax.set_title("Feature importance (LightGBM gain)")
    ax.grid(axis="y", visible=False)
    return _fig_to_b64(fig)


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------
def _table(df: pd.DataFrame, index: bool = True) -> str:
    return df.to_html(index=index, escape=True, border=0, classes="tbl", na_rep="-")


def _fmt_grid(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in METRIC_LABELS:
            out[col] = [format_metric(col, v) for v in out[col]]
    return out.rename(columns=METRIC_LABELS)


def trades_table(trades: pd.DataFrame, limit: int = 300) -> tuple[str, str]:
    if trades is None or not len(trades):
        return "<p>거래 없음</p>", ""
    t = trades.copy()
    note = ""
    if len(t) > limit:
        note = f"전체 {len(t)}건 중 최근 {limit}건만 표시"
        t = t.tail(limit)
    t["entry_time"] = pd.to_datetime(t["entry_time"]).dt.strftime("%Y-%m-%d %H:%M")
    t["exit_time"] = pd.to_datetime(t["exit_time"]).dt.strftime("%Y-%m-%d %H:%M")
    t["holding_days"] = t["holding_days"].map(lambda v: f"{v:.1f}")
    t["avg_size"] = t["avg_size"].map(lambda v: f"{v:.2f}")
    t["return"] = t["return"].map(lambda v: f"{v * 100:.2f}%")
    t["open"] = t["open"].map(lambda v: "보유중" if v else "")
    if t["symbol"].nunique() == 1:
        t = t.drop(columns=["symbol"])
    t = t.rename(columns={"symbol": "종목", "direction": "방향", "entry_time": "진입", "exit_time": "청산",
                          "bars": "보유 바", "holding_days": "보유일", "avg_size": "평균 크기",
                          "return": "수익률(단위노출)", "open": "상태"})
    return _table(t, index=False), note


def _fmt_pct_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        key = col.replace("is_", "").replace("oos_", "")
        if key in PCT_METRICS or key in ("return",):
            out[col] = out[col].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.2f}%")
        elif key in METRIC_LABELS:
            out[col] = [format_metric(key, v) for v in out[col]]
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    return out


# ---------------------------------------------------------------------------
# 리포트 조립
# ---------------------------------------------------------------------------
CSS = """
body{font-family:-apple-system,'Segoe UI','Malgun Gothic','Apple SD Gothic Neo',sans-serif;color:#191919;
     background:#f9f9f9;margin:0}
main{max-width:1180px;margin:0 auto;padding:24px 28px 40px;background:#fff}
h1{font-size:22px;margin:4px 0 2px} h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #e7e7e7;
padding-bottom:4px} .sub{color:#666;font-size:13px} img{max-width:100%;display:block;margin:6px 0}
.tbl{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
.tbl th,.tbl td{padding:4px 10px;border-bottom:1px solid #eee;text-align:right}
.tbl th{background:#f4f4f4;color:#333} .tbl td:first-child,.tbl th:first-child{text-align:left}
.scroll{max-height:420px;overflow:auto;border:1px solid #eee}
.warn{background:#fff6e5;border-left:4px solid #fbb315;padding:8px 12px;font-size:13px;margin:12px 0}
.kv{font-size:12px;color:#333} .kv td{padding:2px 12px 2px 0;border:0;text-align:left}
footer{margin-top:36px;padding-top:12px;border-top:1px solid #e7e7e7;color:#666;font-size:12px}
footer strong{color:#191919}
"""


def build_report(
    title: str,
    strat: BacktestResult,
    bench: BacktestResult,
    settings: dict[str, Any],
    out_path: str | Path | None = None,
    strategy_label: str = "Strategy",
    grid_df: pd.DataFrame | None = None,
    grid_keys: list[str] | None = None,
    grid_metric: str = "sharpe",
    fee_df: pd.DataFrame | None = None,
    wf_windows: pd.DataFrame | None = None,
    wf_metric: str = "sharpe",
    notes: list[str] | None = None,
    feature_importance: pd.DataFrame | None = None,
    ml_windows: pd.DataFrame | None = None,
) -> Path:
    """리포트 HTML을 만들고 경로를 반환한다."""
    from .metrics import compare_table

    metrics = format_table(compare_table(strat, bench, (strategy_label, "Buy & Hold")))
    parts: list[str] = []
    period = f"{strat.returns.index[0]:%Y-%m-%d} ~ {strat.returns.index[-1]:%Y-%m-%d}"
    parts.append(f"<h1>{html.escape(title)}</h1><div class='sub'>기간 {period} · "
                 f"바 {len(strat.returns):,}개 · 연율화 계수 {strat.periods_per_year:.1f} · "
                 f"생성 {datetime.now(UTC):%Y-%m-%d %H:%M} UTC</div>")
    for n in notes or []:
        parts.append(f"<div class='warn'>{html.escape(n)}</div>")

    kv = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                 for k, v in settings.items())
    parts.append(f"<h2>설정</h2><table class='kv'>{kv}</table>")
    parts.append("<h2>성과 지표 (전략 vs Buy & Hold)</h2>" + _table(metrics))
    parts.append("<p class='sub'>Buy & Hold는 비용 없이 첫 바 종가 진입 기준. Sharpe/Sortino는 무위험이자율 0 가정. "
                 "거래 수익률은 포지션 크기와 무관한 단위 노출 기준이며 진입·청산 비용 포함.</p>")
    parts.append("<h2>자산 곡선</h2>" + _img(plot_equity(strat, bench, strategy_label), "equity"))
    parts.append(_img(plot_drawdown(strat, bench, strategy_label), "drawdown"))
    parts.append(_img(plot_position(strat), "position"))
    parts.append("<h2>월별 수익률</h2>" + _img(plot_monthly_heatmap(strat.returns), "monthly"))

    if grid_df is not None and grid_keys:
        parts.append("<h2>파라미터 그리드 서치 (인샘플)</h2>")
        if len(grid_keys) >= 2:
            pivot = grid_df.pivot_table(index=grid_keys[1], columns=grid_keys[0], values=grid_metric, aggfunc="max")
            parts.append(_img(plot_grid_heatmap(pivot, grid_metric), "grid heatmap"))
            if len(grid_keys) > 2:
                parts.append("<p class='sub'>3개 이상 파라미터: 나머지 파라미터는 최댓값으로 축약.</p>")
        else:
            parts.append(_img(plot_grid_line(grid_df, grid_keys[0], grid_metric), "grid line"))
        parts.append("<p class='sub'>인접 파라미터에서 성과가 급변하면 과최적화 신호. "
                     "넓은 영역에서 고르게 양호해야 견고하다고 볼 수 있다.</p>")
        parts.append("<div class='scroll'>" + _table(_fmt_grid(grid_df.head(50)), index=False) + "</div>")

    if wf_windows is not None and len(wf_windows):
        parts.append("<h2>워크포워드: 인샘플 vs 아웃오브샘플</h2>")
        parts.append(_img(plot_is_oos(wf_windows, wf_metric), "is vs oos"))
        is_mean = wf_windows[f"is_{wf_metric}"].mean()
        oos_mean = wf_windows[f"oos_{wf_metric}"].mean()
        parts.append(f"<p class='sub'>평균 IS {wf_metric} {is_mean:.2f} → 평균 OOS {wf_metric} {oos_mean:.2f}. "
                     "IS 대비 OOS 하락폭이 클수록 파라미터 선택이 노이즈에 맞춰졌을 가능성이 크다.</p>")
        parts.append(_table(_fmt_pct_cols(wf_windows), index=False))

    if ml_windows is not None and len(ml_windows):
        parts.append("<h2>ML 워크포워드: 인샘플 vs 아웃오브샘플</h2>")
        parts.append(_img(plot_ml_is_oos(ml_windows, "auc", "Model AUC: IS vs OOS", ref=0.5), "auc is vs oos"))
        parts.append(_img(plot_ml_is_oos(ml_windows, "sharpe", "Strategy Sharpe (after costs): IS vs OOS"),
                          "sharpe is vs oos"))
        mean = ml_windows.mean(numeric_only=True)
        parts.append(
            f"<p class='sub'>fold {len(ml_windows)}개 평균 — AUC IS {mean['is_auc']:.3f}"
            + (f" / 검증(early stopping) {mean['val_auc']:.3f}" if "val_auc" in mean else "")
            + f" → OOS {mean['oos_auc']:.3f}, "
            f"정확도 IS {mean['is_accuracy'] * 100:.1f}% → OOS {mean['oos_accuracy'] * 100:.1f}%, "
            f"Sharpe IS {mean['is_sharpe']:.2f} → OOS {mean['oos_sharpe']:.2f}. "
            "IS = 각 fold 모델이 자기 학습 창에서 낸 결과(과적합 진단용), OOS = 학습에 쓰지 않은 다음 구간. "
            "모델은 fold마다 그 시점 이전 데이터로만 재학습되며(purge+embargo), 성과는 비용 반영.</p>")
        t = _fmt_pct_cols(ml_windows.drop(columns=[c for c in ml_windows.columns if c.endswith(("auc", "accuracy"))]))
        for c in ml_windows.columns:
            if c.endswith("auc"):
                t[c] = ml_windows[c].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
            elif c.endswith("accuracy"):
                t[c] = ml_windows[c].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.1f}%")
        parts.append(_table(t[list(ml_windows.columns)], index=False))

    if feature_importance is not None and len(feature_importance):
        parts.append("<h2>피처 중요도</h2>")
        parts.append(_img(plot_feature_importance(feature_importance), "feature importance"))
        fi = feature_importance.copy()
        fi["gain_share"] = fi["gain_share"].map(lambda v: f"{v * 100:.1f}%")
        fi["gain_share_std"] = fi["gain_share_std"].map(lambda v: f"{v * 100:.1f}%")
        parts.append("<p class='sub'>각 fold 모델의 gain 중요도를 fold 내 비중으로 정규화한 뒤 평균. "
                     "표준편차가 크면 구간마다 중요 피처가 바뀐다는 뜻(불안정).</p>")
        parts.append(_table(fi.rename(columns={"gain_share": "gain 비중", "gain_share_std": "fold 간 표준편차",
                                               "n_folds": "fold 수"})))

    if fee_df is not None and len(fee_df):
        parts.append("<h2>비용 민감도 (수수료+슬리피지 1x / 2x / 3x)</h2>")
        parts.append(_table(_fmt_pct_cols(fee_df.rename(columns={"cost_mult": "배수"})), index=False))

    tt, note = trades_table(strat.trades)
    parts.append(f"<h2>거래 목록 ({len(strat.trades)}건)</h2>" + (f"<p class='sub'>{note}</p>" if note else "")
                 + f"<div class='scroll'>{tt}</div>")

    parts.append(
        "<footer><strong>면책: " + html.escape(DISCLAIMER) + "</strong><br/>"
        "본 리포트는 리서치용 백테스트 결과이며 투자 권유가 아닙니다. 체결가는 신호 바 종가 + 슬리피지로 단순화했고, "
        "시장 충격·유동성·강제청산·세금은 반영하지 않았습니다.</footer>")

    doc = (f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'/>"
           f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
           f"<body><main>{''.join(parts)}</main></body></html>")
    path = Path(out_path) if out_path else REPORT_DIR / "report.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path
