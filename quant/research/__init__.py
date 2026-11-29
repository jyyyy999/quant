"""리서치 도구: 그리드 서치, 워크포워드, 과최적화 점검."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from ..engine import BacktestConfig, BacktestResult, buy_and_hold, run_backtest
from ..metrics import result_metrics
from ..strategies import Strategy, get_strategy

Data = pd.DataFrame  # 단일 종목: OHLCV DataFrame / 다종목: 종가 패널


# ---------------------------------------------------------------------------
# 공통
# ---------------------------------------------------------------------------
def slice_time(data: Data, start: pd.Timestamp | None = None,
               end: pd.Timestamp | None = None) -> Data:
    """[start, end) 구간 슬라이스. attrs(market 등)를 유지한다."""
    attrs = dict(data.attrs)
    mask = np.ones(len(data), dtype=bool)
    if start is not None:
        mask &= data.index >= start
    if end is not None:
        mask &= data.index < end
    out = data.loc[mask].copy()
    out.attrs.update(attrs)
    return out


def check_constraint(expr: str | None, params: dict[str, Any]) -> bool:
    """'fast < slow' 같은 제약식을 파라미터 dict로 평가한다 (내장함수 차단)."""
    if not expr:
        return True
    return bool(eval(expr, {"__builtins__": {}}, dict(params)))  # noqa: S307 - 사용자 CLI 입력 전용


def prices_of(data: Data) -> pd.Series | pd.DataFrame:
    return data["close"] if "close" in data.columns else data


def engine_prices(data: Data, cfg: BacktestConfig) -> pd.Series | pd.DataFrame:
    """엔진에 넘길 가격. execution="next_open"이면 시가가 필요하므로 OHLCV 프레임을 그대로 넘긴다.

    종가 패널(다종목)은 시가가 없으므로 그대로 넘기고, 엔진이 next_open에서 ValueError를 낸다.
    execution="close"이면 prices_of(data)와 같다 (기존 결과 유지).
    """
    if cfg.execution == "next_open" and {"open", "close"} <= set(data.columns):
        return data
    return prices_of(data)


def effective_config(strategy: Strategy, cfg: BacktestConfig) -> BacktestConfig:
    """전략이 max_leverage 파라미터를 가지면 엔진 레버리지 상한을 그 값으로 맞춘다."""
    if "max_leverage" in strategy.params:
        return replace(cfg, max_leverage=strategy.max_leverage)
    return cfg


def run_strategy(data: Data, strategy: Strategy, cfg: BacktestConfig,
                 start: pd.Timestamp | None = None,
                 end: pd.Timestamp | None = None,
                 funding: pd.Series | None = None) -> BacktestResult:
    """전략 실행. 평가 구간 [start, end)만 백테스트하되,
    신호는 end 이전의 *모든* 데이터로 계산한다 → 지표 워밍업에 start 이전 데이터 사용 (룩어헤드 아님).
    funding: 펀딩비 시계열 (선택). 엔진이 평가 구간의 정산 시각만 사용하므로 슬라이스하지 않고 그대로 넘긴다.
    """
    hist = slice_time(data, None, end)
    target = strategy.generate(hist)
    if start is not None:
        target = target[target.index >= start]
    prices = engine_prices(slice_time(hist, start, None), cfg)
    prices.attrs.update(data.attrs)
    return run_backtest(prices, target, effective_config(strategy, cfg), funding)


# ---------------------------------------------------------------------------
# 그리드 서치
# ---------------------------------------------------------------------------
def iter_grid(grid: dict[str, list], base: dict[str, Any] | None = None):
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {**(base or {}), **dict(zip(keys, combo))}
        yield params


def grid_search(data: Data, strategy_name: str, grid: dict[str, list], cfg: BacktestConfig,
                constraint: str | None = None, base_params: dict[str, Any] | None = None,
                start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                sort_by: str = "sharpe", funding: pd.Series | None = None) -> pd.DataFrame:
    """파라미터 조합별 지표 표. 제약을 만족하지 않는 조합은 건너뛴다.

    제약식은 전략 기본값까지 합친 전체 파라미터로 평가한다.
    """
    rows = []
    cls_default = get_strategy(strategy_name).params
    for params in iter_grid(grid, base_params):
        full = {**cls_default, **params}
        if not check_constraint(constraint, full):
            continue
        strat = get_strategy(strategy_name, **params)
        res = run_strategy(data, strat, cfg, start, end, funding)
        m = result_metrics(res)
        rows.append({**{k: params[k] for k in grid}, **m})
    if not rows:
        raise ValueError("제약을 만족하는 파라미터 조합이 없습니다")
    df = pd.DataFrame(rows)
    return df.sort_values(sort_by, ascending=False, na_position="last").reset_index(drop=True)


def best_params(grid_df: pd.DataFrame, grid_keys: list[str], metric: str = "sharpe") -> dict[str, Any]:
    valid = grid_df.dropna(subset=[metric])
    label = (valid if len(valid) else grid_df).sort_values(metric, ascending=False).index[0]
    out = {}
    for k in grid_keys:
        v = grid_df[k].loc[label]  # 컬럼별로 꺼내 원래 dtype(int 등) 유지
        out[k] = v.item() if hasattr(v, "item") else v
    return out


def heatmap_table(grid_df: pd.DataFrame, x: str, y: str, metric: str = "sharpe") -> pd.DataFrame:
    """두 파라미터에 대한 지표 피벗 (다른 파라미터는 최댓값으로 축약)."""
    return grid_df.pivot_table(index=y, columns=x, values=metric, aggfunc="max")


# ---------------------------------------------------------------------------
# 워크포워드
# ---------------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    windows: pd.DataFrame          # 창별 학습/검증 구간, 선택 파라미터, IS/OOS 지표
    oos: BacktestResult            # 이어붙인 OOS 결과
    benchmark: BacktestResult      # 같은 OOS 구간의 B&H
    target: pd.Series | pd.DataFrame
    prices: pd.Series | pd.DataFrame  # OOS 구간 가격 (재평가용)
    funding: pd.Series | None = None  # OOS 재평가(oos_fee_sensitivity)에 쓰는 펀딩비 시계열


def walk_forward(data: Data, strategy_name: str, grid: dict[str, list], cfg: BacktestConfig,
                 train_days: float, test_days: float, constraint: str | None = None,
                 base_params: dict[str, Any] | None = None, metric: str = "sharpe",
                 min_train_bars: int = 50, funding: pd.Series | None = None) -> WalkForwardResult:
    """롤링 워크포워드.

    각 창: [train_start, train_end)에서 그리드 서치 → metric 최고 파라미터 선택
           → [train_end, test_end) 검증 구간에만 적용.
    검증 구간 신호는 test_end 이전 전체 데이터로 계산(워밍업)하되, 결과는 검증 구간만 사용.
    창들의 목표 포지션을 시간순으로 이어붙여 OOS 백테스트를 한 번에 돌린다
    (창 경계의 파라미터 교체에 따른 거래비용도 반영됨).
    """
    train = pd.Timedelta(days=train_days)
    test = pd.Timedelta(days=test_days)
    first, last = data.index[0], data.index[-1]
    end_bound = last + pd.Timedelta(seconds=1)

    windows, targets = [], []
    t0 = first
    while t0 + train < end_bound:
        train_end = t0 + train
        test_end = min(train_end + test, end_bound)
        train_slice = slice_time(data, t0, train_end)
        test_slice = slice_time(data, train_end, test_end)
        if len(train_slice) < min_train_bars or len(test_slice) < 2:
            break
        gs = grid_search(data, strategy_name, grid, cfg, constraint, base_params,
                         start=t0, end=train_end, sort_by=metric, funding=funding)
        chosen = best_params(gs, list(grid), metric)
        strat = get_strategy(strategy_name, **{**(base_params or {}), **chosen})

        hist = slice_time(data, None, test_end)
        tgt = strat.generate(hist)
        tgt = tgt[tgt.index >= train_end]
        targets.append(tgt)

        oos_single = result_metrics(run_strategy(data, strat, cfg, train_end, test_end, funding))
        windows.append({
            "train_start": t0, "train_end": train_end, "test_end": test_end,
            **{f"param_{k}": v for k, v in chosen.items()},
            f"is_{metric}": float(gs.dropna(subset=[metric])[metric].max()) if gs[metric].notna().any() else np.nan,
            f"oos_{metric}": oos_single.get(metric, np.nan),
            "oos_return": oos_single["total_return"],
        })
        t0 = t0 + test

    if not windows:
        raise ValueError("워크포워드 창을 만들 수 없습니다: 데이터 기간이 train+test보다 짧습니다")

    target = pd.concat(targets)
    target = target[~target.index.duplicated(keep="first")]
    oos_start = windows[0]["train_end"]
    oos_data = slice_time(data, oos_start, windows[-1]["test_end"])
    prices = engine_prices(oos_data, cfg)
    prices.attrs.update(data.attrs)
    # 레버리지 상한은 그리드/기본값 중 최댓값 기준 (전략이 스스로 크기를 제한함)
    lev_values = grid.get("max_leverage") or [(base_params or {}).get(
        "max_leverage", get_strategy(strategy_name).params.get("max_leverage", cfg.max_leverage))]
    lev_cfg = replace(cfg, max_leverage=float(max(lev_values)))
    oos = run_backtest(prices, target, lev_cfg, funding)
    bench_prices = prices_of(oos_data)  # B&H는 체결 시점과 무관하게 종가 기준
    bench_prices.attrs.update(data.attrs)
    bench = buy_and_hold(bench_prices, cfg)  # 비교 기준 B&H는 비용(펀딩 포함) 없음
    return WalkForwardResult(pd.DataFrame(windows), oos, bench, target, prices, funding)


# ---------------------------------------------------------------------------
# 과최적화 점검
# ---------------------------------------------------------------------------
def fee_sensitivity(data: Data, strategy: Strategy, cfg: BacktestConfig,
                    multipliers: tuple[float, ...] = (1.0, 2.0, 3.0),
                    funding: pd.Series | None = None) -> pd.DataFrame:
    """수수료+슬리피지를 1x/2x/3x로 늘렸을 때 성과 변화 (펀딩비는 배수 적용 없이 그대로 반영)."""
    rows = []
    for m in multipliers:
        res = run_strategy(data, strategy, cfg.scaled(m), funding=funding)
        met = result_metrics(res)
        rows.append({"cost_mult": m, "fee_bps": cfg.fee_bps * m, "slippage_bps": cfg.slippage_bps * m,
                     "total_return": met["total_return"], "cagr": met["cagr"],
                     "sharpe": met["sharpe"], "max_drawdown": met["max_drawdown"]})
    return pd.DataFrame(rows)


def oos_fee_sensitivity(wf: WalkForwardResult, cfg: BacktestConfig,
                        multipliers: tuple[float, ...] = (1.0, 2.0, 3.0)) -> pd.DataFrame:
    """워크포워드 OOS 목표 포지션을 고정한 채 수수료+슬리피지만 1x/2x/3x로 바꿔 재평가."""
    rows = []
    for m in multipliers:
        c = replace(wf.oos.config, fee_bps=cfg.fee_bps * m, slippage_bps=cfg.slippage_bps * m)
        met = result_metrics(run_backtest(wf.prices, wf.target, c, wf.funding))
        rows.append({"cost_mult": m, "fee_bps": cfg.fee_bps * m, "slippage_bps": cfg.slippage_bps * m,
                     "total_return": met["total_return"], "cagr": met["cagr"],
                     "sharpe": met["sharpe"], "max_drawdown": met["max_drawdown"]})
    return pd.DataFrame(rows)
