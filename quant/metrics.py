"""성과 지표. 무위험이자율은 0으로 가정한다.

⚠️ 공개 API — __all__ 의 함수 시그니처, 지표 키 이름(METRIC_LABELS의 키)과 정의 변경 시 리뷰 필수.
   research/report/CLI/테스트가 지표 키(sharpe, cagr, max_drawdown ...)에 의존한다.
   tests/test_public_api.py 가 시그니처와 키 목록을 고정한다.

지표 정의
- total_return : 최종 자산 / 1 − 1
- cagr         : 달력 기간(첫 바~마지막 바, 365.25일/년) 기준 연복리
- annual_vol   : 바 수익률 표준편차(ddof=1) × √periods_per_year
- sharpe       : 평균 / 표준편차 × √periods_per_year (무위험이자율 0)
- sortino      : 평균 / 하방편차(√mean(min(r,0)²)) × √periods_per_year
- max_drawdown : 고점 대비 최대 하락률 (음수)
- mdd_duration_days : 직전 고점을 회복하지 못한 최장 기간 (달력 일, 미회복 구간 포함)
- calmar       : cagr / |max_drawdown|
- exposure     : 포지션이 0이 아닌 바의 비율
- n_trades / win_rate / profit_factor / avg_trade_return : 거래 목록 기준 (단위 노출 수익률)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

__all__ = ["METRIC_LABELS", "PCT_METRICS", "drawdown", "max_drawdown_duration", "compute_metrics",
           "result_metrics", "compare_table", "format_metric", "format_table"]

METRIC_LABELS = {
    "total_return": "총수익률",
    "cagr": "CAGR",
    "annual_vol": "연변동성",
    "sharpe": "Sharpe",
    "sortino": "Sortino",
    "max_drawdown": "MDD",
    "mdd_duration_days": "MDD 기간(일)",
    "calmar": "Calmar",
    "exposure": "노출도",
    "n_trades": "거래 수",
    "win_rate": "승률",
    "profit_factor": "Profit Factor",
    "avg_trade_return": "평균 거래수익률",
}
PCT_METRICS = {"total_return", "cagr", "annual_vol", "max_drawdown", "exposure", "win_rate",
               "avg_trade_return"}


def drawdown(equity: pd.Series) -> pd.Series:
    """고점 대비 하락률 (0 이하)."""
    peak = equity.cummax()
    return equity / peak - 1.0


def max_drawdown_duration(equity: pd.Series) -> tuple[int, float]:
    """직전 고점을 회복하지 못한 최장 구간 (바 수, 달력 일수). 미회복 구간도 포함."""
    if len(equity) == 0:
        return 0, 0.0
    at_peak = equity >= equity.cummax()
    pos = pd.Series(np.arange(len(equity)), index=equity.index)
    # 각 바에서 '마지막 고점 바'의 위치/시각
    last_peak_pos = pos.where(at_peak).ffill().fillna(0).astype(int)
    last_peak_time = pd.Series(equity.index, index=equity.index).where(at_peak).ffill()
    last_peak_time = last_peak_time.fillna(equity.index[0])
    bars = int((pos - last_peak_pos).max())
    days = float(((pd.Series(equity.index, index=equity.index) - last_peak_time)
                  .dt.total_seconds() / 86400).max())
    return bars, days


def compute_metrics(returns: pd.Series, periods_per_year: float,
                    positions: pd.DataFrame | pd.Series | None = None,
                    trades: pd.DataFrame | None = None) -> dict[str, float]:
    """수익률 시계열(+선택: 포지션, 거래 목록)로 지표 dict를 만든다. 키는 METRIC_LABELS의 키와 같다.

    ⚠️ 공개 API — 변경 시 리뷰 필수.
    """
    r = returns.fillna(0.0)
    equity = (1.0 + r).cumprod()
    n = len(r)
    total = float(equity.iloc[-1] - 1.0) if n else np.nan
    span_days = (r.index[-1] - r.index[0]).total_seconds() / 86400 if n > 1 else 0.0
    years = span_days / 365.25
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else (
        -1.0 if n and equity.iloc[-1] <= 0 else np.nan)
    std = r.std(ddof=1)
    vol = float(std * np.sqrt(periods_per_year)) if n > 1 else np.nan
    sharpe = float(r.mean() / std * np.sqrt(periods_per_year)) if n > 1 and std > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2)) if n else 0.0
    sortino = float(r.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else np.nan
    mdd = float(drawdown(equity).min()) if n else np.nan
    _, mdd_days = max_drawdown_duration(equity) if n else (0, 0.0)
    calmar = float(cagr / abs(mdd)) if mdd and mdd < 0 and not np.isnan(cagr) else np.nan

    if positions is not None:
        p = positions if isinstance(positions, pd.Series) else positions.abs().sum(axis=1)
        exposure = float((p.abs() > 1e-12).mean())
    else:
        exposure = np.nan

    if trades is not None and len(trades):
        tr = trades["return"].to_numpy()
        wins, losses = tr[tr > 0], tr[tr < 0]
        n_trades = int(len(tr))
        win_rate = float(len(wins) / len(tr))
        pf = float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.inf if len(wins) else np.nan
        avg_tr = float(tr.mean())
    else:
        n_trades, win_rate, pf, avg_tr = 0, np.nan, np.nan, np.nan

    return {
        "total_return": total, "cagr": cagr, "annual_vol": vol, "sharpe": sharpe,
        "sortino": sortino, "max_drawdown": mdd, "mdd_duration_days": mdd_days,
        "calmar": calmar, "exposure": exposure, "n_trades": n_trades, "win_rate": win_rate,
        "profit_factor": pf, "avg_trade_return": avg_tr,
    }


def result_metrics(res: BacktestResult) -> dict[str, float]:
    """BacktestResult → 지표 dict. ⚠️ 공개 API — 변경 시 리뷰 필수."""
    return compute_metrics(res.returns, res.periods_per_year, res.positions, res.trades)


def compare_table(strategy: BacktestResult, benchmark: BacktestResult,
                  names: tuple[str, str] = ("Strategy", "Buy & Hold")) -> pd.DataFrame:
    """전략 vs B&H 지표를 나란히 놓은 표 (행=지표 키, 열=names). ⚠️ 공개 API — 변경 시 리뷰 필수."""
    df = pd.DataFrame({names[0]: result_metrics(strategy), names[1]: result_metrics(benchmark)})
    return df


def format_metric(key: str, value: float) -> str:
    """지표 하나를 표시용 문자열로 (퍼센트/정수/소수 2자리)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if isinstance(value, float) and np.isinf(value):
        return "∞"
    if key in PCT_METRICS:
        return f"{value * 100:.2f}%"
    if key in ("n_trades",):
        return f"{int(value)}"
    if key == "mdd_duration_days":
        return f"{value:.0f}"
    return f"{value:.2f}"


def format_table(df: pd.DataFrame) -> pd.DataFrame:
    """지표 표를 사람이 읽을 형태로 (행 라벨 한글화 + 포맷)."""
    out = pd.DataFrame(index=[METRIC_LABELS.get(k, k) for k in df.index])
    for col in df.columns:
        out[col] = [format_metric(k, v) for k, v in df[col].items()]
    return out
