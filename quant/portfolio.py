"""포트폴리오 백테스트: 여러 종목 × 여러 전략(sleeve)을 하나의 계좌로 합친다.

입력은 종가 패널 DataFrame(인덱스=시간, 컬럼=종목)이다. `xsec_momentum`과 같은 방식으로 동작한다:
전략이 *목표 비중* DataFrame을 내고, 그 비중을 `engine.run_backtest(종가 패널, 비중, cfg)`에 넘긴다.
→ shift(1) 체결, 수수료·슬리피지·보유비용(펀딩/대차), 레버리지 상한은 모두 엔진이 처리한다
   (이 모듈은 비용을 따로 계산하지 않으며 engine.py / metrics.py를 수정하지 않고 import만 한다).
   cfg.execution="next_open"이면 `run_portfolio(opens=시가 패널)`을 함께 넘겨 바 t+1 시가 체결로 계산한다.
   체결 시점은 최종 합산 목표 비중을 *평가*할 때만 쓴다. 목표 비중 자체(배분 σ·공분산, sleeve 드리프트,
   리밸런싱 비중)는 execution과 무관하게 항상 종가 체결 기준 sleeve 수익률로 정한다 (아래 '배분 규칙과 체결 시점').

구성
----
sleeve   : (전략, 종목) 한 쌍. 단일 종목 전략은 종목마다 sleeve 하나, multi_asset 전략은 sleeve 하나.
           sleeve의 목표 비중 P_k[t, 종목] 은 그 전략이 낸 값 그대로다 (sleeve 자본 100% 기준).
배분     : 포트폴리오 목표 비중 W[t] = Σ_k share_k[t] · P_k[t].  share_k는 sleeve에 배정된 자본 비중.
           - equal        : 1/K
           - inv_vol      : σ_k 의 역수에 비례
           - risk_parity  : 위험기여도가 같도록 (ERC, 공분산 기반)
           σ와 공분산은 sleeve의 *총수익(비용 차감 전)* 수익률의 직전 `vol_window`개 바(현재 바 포함)로 추정한다.
리밸런싱 : daily / weekly / monthly. 달력 구간이 바뀐 첫 바 t의 종가 정보로 배분을 새로 정하고,
           다음 리밸런싱까지는 각 sleeve가 자기 수익률대로 자본이 불어나거나 줄도록 둔다(드리프트).
           판단에 다음 바의 타임스탬프를 쓰지 않는다 (바 t와 t-1의 달력 구간만 비교).

배분 규칙과 체결 시점
---------------------
sleeve 수익률을 시가 체결 기준으로 계산하면, 최근 청산한 sleeve는 추정 창 안에 밤사이 갭 수익률 한두 개만 남아
σ가 0에 가까워진다 → inv_vol/risk_parity가 신호 0인 그 sleeve에 자본 대부분을 배정해 총노출이 급감한다
(실데이터 H1 2026-12-03: 신호 0인 IEF sleeve 83%, 합산 총노출 4.9% vs 종가 기준 30.0%). 종가 체결 기준이면 같은
sleeve의 창 수익률은 전부 0이라 σ=0 → 배정 0으로 처리된다. 그래서 목표 비중은 execution과 무관하게 같고
(execution="close" 결과와 비트 단위 동일), next_open은 그 비중을 다음 바 시가에 체결하는 평가에만 영향을 준다.

룩어헤드
--------
바 t의 목표 비중은 바 t 종가까지의 정보로만 계산한다 (전략 신호, 변동성 추정, 드리프트 모두).
체결 지연(shift 1)은 엔진이 한다. tests/test_portfolio.py 가 미래 교란/절단 불변성을 검사한다.

단순화 가정
-----------
- sleeve 자본의 드리프트와 배분용 변동성은 비용 차감 전 수익률로 계산한다 (실제 비용은 최종 합산 포지션에
  엔진이 부과하므로 결과 성과에는 비용이 모두 반영된다). 서로 다른 sleeve의 반대 포지션은 합산되어
  상쇄되고, 비용은 상쇄 후 순 회전율에 부과된다.
- 단일 종목 전략은 종가 패널만 받으므로 open/high/low를 종가로 채운 프레임에서 실행한다.
  종가만 쓰는 전략(sma_cross, rsi_reversion, bollinger, ts_momentum)은 영향이 없고,
  고가/저가를 쓰는 donchian은 '종가 채널' 변형으로 동작한다 → 해당 전략은 실행 시 CloseOnlyWarning을 내고
  PortfolioResult.close_only_strategies 에 기록된다 (감지는 high/low를 바꿔 신호가 달라지는지 보는 프로브).
- 레버리지: sleeve는 전략의 max_leverage 파라미터(없으면 cfg.max_leverage)를 상한으로 계산하고, 합산 포지션의
  상한은 그중 최댓값(book_config)이다. 그래서 엔진이 합산 포지션을 비례 축소하지 않고, 집행 비중이 shares와 일치한다.
- 변동성이 0이거나 이력이 부족한 sleeve는 inv_vol / risk_parity 에서 배정 0 (나머지가 100%로 재정규화).
  활성 sleeve가 하나도 없으면 그 구간은 현금.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import result_metrics
from .research import effective_config
from .strategies import Strategy, get_strategy

__all__ = ["ALLOCATIONS", "REBALANCES", "CloseOnlyWarning", "PortfolioResult", "uses_high_low", "build_sleeves",
           "book_config", "rebalance_flags", "risk_parity_weights", "allocation_weights", "run_portfolio",
           "portfolio_fee_sensitivity"]

ALLOCATIONS = ("equal", "inv_vol", "risk_parity")
REBALANCES = {"daily": "D", "weekly": "W", "monthly": "M"}
_VOL_EPS = 1e-12


class CloseOnlyWarning(UserWarning):
    """high/low가 필요한 전략을 종가 패널로 실행했음을 알리는 경고."""


@dataclass
class PortfolioResult:
    """포트폴리오 백테스트 결과."""

    result: BacktestResult          # 합산 목표 비중을 엔진에 넣은 결과 (비용 반영)
    shares: pd.DataFrame            # sleeve별 자본 비중 (바 t 종가 기준, 드리프트 반영). 합 ≤ 1
    sleeve_returns: pd.DataFrame    # sleeve별 총수익률(비용 전, 항상 종가 체결 기준) — 배분/드리프트 계산에 사용
    rebalance_dates: pd.DatetimeIndex  # 배분을 새로 정한 바
    allocation: str
    rebalance: str
    close_only_strategies: list[str] = field(default_factory=list)  # high/low 대신 종가로 돌린 전략 (종가 채널 변형)


# ---------------------------------------------------------------------------
# sleeve
# ---------------------------------------------------------------------------
def _resolve(strategies: Sequence[Strategy | str]) -> list[Strategy]:
    out = [get_strategy(s) if isinstance(s, str) else s for s in strategies]
    if not out:
        raise ValueError("전략이 하나 이상 필요합니다")
    return out


def _symbol_frame(close: pd.Series) -> pd.DataFrame:
    """종가 Series → 단일 종목 전략이 받는 OHLCV 형태 (open/high/low = close)."""
    f = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    f.attrs.update(close.attrs)
    return f


def uses_high_low(strat: Strategy, close: pd.Series) -> bool:
    """단일 종목 전략이 high/low를 쓰는지 프로브한다: high/low만 ±5% 바꿨을 때 신호가 달라지면 True."""
    if strat.multi_asset:
        return False
    flat = _symbol_frame(close)
    wide = flat.assign(high=close * 1.05, low=close * 0.95)
    return not np.allclose(np.asarray(strat.generate(flat), dtype=float), np.asarray(strat.generate(wide), dtype=float))


def build_sleeves(closes: pd.DataFrame, strategies: Sequence[Strategy | str],
                  market: str | None = None) -> dict[str, tuple[Strategy, pd.DataFrame]]:
    """전략 × 종목 → {sleeve 이름: (전략, 목표 비중 패널)}.

    목표 비중 패널은 closes와 같은 인덱스/컬럼이고 NaN이 없다. 단일 종목 전략은 종목별로 상장 이후
    (NaN이 아닌) 구간에서만 실행하고, 그 밖은 0이다.
    """
    sleeves: dict[str, tuple[Strategy, pd.DataFrame]] = {}
    for strat in _resolve(strategies):
        if market is not None and market not in strat.markets:
            raise ValueError(f"{strat.name}은(는) {market} 시장을 지원하지 않습니다 (지원: {strat.markets})")
        base = strat.name
        if strat.multi_asset:
            panel = strat.generate(closes).reindex(index=closes.index, columns=closes.columns)
            sleeves[_unique(base, sleeves)] = (strat, panel.astype(float).fillna(0.0))
            continue
        for sym in closes.columns:
            c = closes[sym].dropna()
            panel = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
            if len(c):
                panel[sym] = strat.generate(_symbol_frame(c)).reindex(closes.index).astype(float).fillna(0.0)
            sleeves[_unique(f"{base}@{sym}", sleeves)] = (strat, panel)
    return sleeves


def _unique(name: str, taken: dict) -> str:
    if name not in taken:
        return name
    n = 2
    while f"{name}#{n}" in taken:
        n += 1
    return f"{name}#{n}"


def book_config(cfg: BacktestConfig, strategies: Sequence[Strategy | str]) -> BacktestConfig:
    """합산 포지션에 적용할 설정: 레버리지 상한 = max(cfg 상한, max_leverage 파라미터를 가진 전략들의 상한).

    sleeve는 research.effective_config 규칙(전략의 max_leverage 파라미터 우선)으로 계산되므로, 합산 포지션도
    같은 상한을 써야 엔진이 sleeve를 비례 축소하지 않는다. Σ share ≤ 1 이고 각 sleeve는 자기 상한 안이므로
    합산 총노출은 이 값을 넘지 않는다 → 집행 비중 = shares × sleeve 목표 비중.
    """
    caps = [cfg.max_leverage] + [s.max_leverage for s in _resolve(strategies) if "max_leverage" in s.params]
    return replace(cfg, max_leverage=max(caps))


def _sleeve_gross_returns(closes: pd.DataFrame, sleeves: dict[str, tuple[Strategy, pd.DataFrame]],
                          cfg: BacktestConfig) -> pd.DataFrame:
    """sleeve별 총수익률(비용 0, cfg의 체결 규칙). 엔진을 그대로 호출해 shift(1)/레버리지 규칙이 동일하다.

    run_portfolio는 항상 execution="close" 설정으로 호출한다 (배분 규칙은 체결 시점과 무관).
    """
    free = replace(cfg, fee_bps=0.0, slippage_bps=0.0, holding_cost_annual=0.0)
    cols = {}
    for name, (strat, panel) in sleeves.items():
        used = [c for c in panel.columns if (panel[c] != 0).any()] or [panel.columns[0]]
        res = run_backtest(closes[used], panel[used], effective_config(strat, free))
        cols[name] = res.gross_returns
    return pd.DataFrame(cols, index=closes.index)


# ---------------------------------------------------------------------------
# 리밸런싱 / 배분
# ---------------------------------------------------------------------------
def rebalance_flags(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """달력 구간(일/주/월)이 바뀐 첫 바에서 True. 바 t와 t-1의 타임스탬프만 비교한다 (미래 정보 없음)."""
    if freq not in REBALANCES:
        raise ValueError(f"리밸런싱은 {sorted(REBALANCES)} 중 하나여야 합니다: {freq}")
    idx = index.tz_localize(None) if index.tz is not None else index
    periods = pd.Series(idx.to_period(REBALANCES[freq]), index=index)
    flags = periods != periods.shift(1)
    flags.iloc[0] = True
    return flags


def risk_parity_weights(cov: np.ndarray, tol: float = 1e-10, max_iter: int = 2000) -> np.ndarray:
    """위험기여도 동일(ERC) 롱온리 비중, 합 = 1.

    min ½ w'Σw − (1/K) Σ log wᵢ 를 좌표하강으로 푼다 (Σ 대각이 양수여야 함). 해는 위험기여가 같고,
    합이 1이 되도록 정규화한다.
    """
    cov = np.asarray(cov, dtype=float)
    k = len(cov)
    diag = np.diag(cov)
    if k == 0:
        return np.array([])
    if (diag <= 0).any():
        raise ValueError("공분산 대각이 양수여야 합니다")
    w = 1.0 / np.sqrt(diag)
    w = w / w.sum()
    b = 1.0 / k
    for _ in range(max_iter):
        prev = w.copy()
        for i in range(k):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * b)) / (2.0 * cov[i, i])
        if np.max(np.abs(w - prev)) < tol * max(1.0, w.max()):
            break
    return w / w.sum()


def allocation_weights(window: pd.DataFrame, method: str) -> np.ndarray | None:
    """sleeve 수익률 창(마지막 행 = 현재 바) → 자본 비중 벡터(합 1 또는 활성 sleeve 없으면 합 0).

    창이 비었거나 방법이 vol 기반인데 활성(σ>0) sleeve가 없으면 전부 0. equal은 창과 무관하게 1/K.
    """
    k = window.shape[1]
    if method == "equal":
        return np.full(k, 1.0 / k)
    if method not in ALLOCATIONS:
        raise ValueError(f"알 수 없는 배분 방식 '{method}'. 사용 가능: {ALLOCATIONS}")
    sigma = window.std(ddof=1).to_numpy()
    active = np.isfinite(sigma) & (sigma > _VOL_EPS)
    w = np.zeros(k)
    if not active.any():
        return w
    if method == "inv_vol":
        w[active] = 1.0 / sigma[active]
    else:
        cov = window.loc[:, active].cov().to_numpy()
        w[active] = risk_parity_weights(np.atleast_2d(cov))
    return w / w.sum()


def _shares_and_dates(rets: pd.DataFrame, method: str, freq: str,
                      window: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    flags = rebalance_flags(rets.index, freq).to_numpy()
    r = rets.to_numpy()
    growth = (1.0 + rets).cumprod().to_numpy()  # sleeve 자본 지수 (바 t 종가까지)
    n, k = r.shape
    shares = np.zeros((n, k))
    base_w: np.ndarray | None = None
    base_g = growth[0]
    dates = []
    need_vol = method != "equal"
    for i in range(n):
        ready = (i + 1 >= window) if need_vol else True
        unset = base_w is None or base_w.sum() <= 0  # 배분이 없으면(이력 부족/활성 sleeve 없음) 매 바 재시도
        if ready and (flags[i] or unset):
            base_w = allocation_weights(rets.iloc[max(0, i + 1 - window):i + 1], method)
            base_g = growth[i]
            if base_w.sum() > 0:
                dates.append(rets.index[i])
        if base_w is not None:
            v = base_w * growth[i] / base_g  # 마지막 리밸런싱 이후 sleeve별 자본 드리프트
            tot = v.sum()
            if base_w.sum() > 0 and tot > 0:
                shares[i] = v / tot
    return pd.DataFrame(shares, index=rets.index, columns=rets.columns), pd.DatetimeIndex(dates)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run_portfolio(closes: pd.DataFrame, strategies: Sequence[Strategy | str], cfg: BacktestConfig,
                  allocation: str = "equal", rebalance: str = "monthly",
                  vol_window: int = 60, opens: pd.DataFrame | None = None) -> PortfolioResult:
    """종가 패널 × 전략들 → 포트폴리오 백테스트.

    closes   : 종가 패널 (인덱스=시간, 컬럼=종목). 상장 전 구간은 NaN.
    strategies: Strategy 인스턴스 또는 레지스트리 이름의 목록
    cfg      : 비용/레버리지 설정 (최종 합산 포지션에 적용 → 반환 성과는 비용 차감 후)
    allocation: 'equal' | 'inv_vol' | 'risk_parity'
    rebalance: 'daily' | 'weekly' | 'monthly'
    vol_window: inv_vol / risk_parity 의 변동성·공분산 추정 창 (바 개수, ≥ 2)
    opens    : 시가 패널 (closes와 같은 인덱스/컬럼). cfg.execution="next_open"에 필요하며
               (없으면 ValueError), 최종 합산 목표 비중의 엔진 평가(result)만 시가 체결로 계산한다.
               배분·드리프트용 sleeve 수익률은 항상 종가 체결 기준이라 목표 비중·shares는 execution과 무관하다
               (모듈 docstring '배분 규칙과 체결 시점'). execution="close"이면 무시한다.
    """
    if not isinstance(closes, pd.DataFrame) or closes.shape[1] < 1:
        raise ValueError("closes는 열이 하나 이상인 종가 패널 DataFrame이어야 합니다")
    if allocation not in ALLOCATIONS:
        raise ValueError(f"알 수 없는 배분 방식 '{allocation}'. 사용 가능: {ALLOCATIONS}")
    if rebalance not in REBALANCES:
        raise ValueError(f"리밸런싱은 {sorted(REBALANCES)} 중 하나여야 합니다: {rebalance}")
    if vol_window < 2:
        raise ValueError("vol_window는 2 이상이어야 합니다")

    market = closes.attrs.get("market", cfg.market)
    sleeves = build_sleeves(closes, strategies, market)
    probe = closes[closes.count().idxmax()].dropna()
    close_only = [] if probe.empty else [s.name for s in _resolve(strategies) if uses_high_low(s, probe)]
    if close_only:
        warnings.warn(f"{', '.join(close_only)}: high/low가 필요한 전략을 종가 패널로 실행합니다 "
                      "(open/high/low = close, '종가 채널' 변형 — 실제 고가/저가 기준 결과와 다릅니다)",
                      CloseOnlyWarning, stacklevel=2)
    if cfg.execution == "close":
        opens = None
    elif opens is None:
        raise ValueError("execution='next_open' 포트폴리오에는 시가 패널(opens)이 필요합니다")
    else:
        opens = opens.reindex(index=closes.index, columns=closes.columns)
    # 배분 규칙은 체결 시점과 분리한다: sleeve 수익률은 항상 종가 체결 기준 (opens 없음)
    rets = _sleeve_gross_returns(closes, sleeves, replace(cfg, execution="close"))
    shares, dates = _shares_and_dates(rets, allocation, rebalance, vol_window)

    target = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for name, (_, panel) in sleeves.items():
        target = target + panel.mul(shares[name], axis=0)

    prices = closes.copy()
    prices.attrs.update(closes.attrs)
    res = run_backtest(prices, target, book_config(cfg, strategies), opens=opens)
    return PortfolioResult(res, shares, rets, dates, allocation, rebalance, close_only)


def portfolio_fee_sensitivity(closes: pd.DataFrame, pr: PortfolioResult, cfg: BacktestConfig,
                              multipliers: tuple[float, ...] = (1.0, 2.0, 3.0),
                              opens: pd.DataFrame | None = None) -> pd.DataFrame:
    """합산 목표 비중을 고정한 채 수수료+슬리피지만 1x/2x/3x로 바꿔 재평가 (research.fee_sensitivity와 같은 열).

    레버리지 상한·체결 시점은 결과에 저장된 설정(book_config)을 써서 합산 비중이 다시 클리핑되지 않는다.
    opens: execution="next_open"으로 돌린 결과라면 run_portfolio에 준 것과 같은 시가 패널.
    """
    rows = []
    for m in multipliers:
        met = result_metrics(run_backtest(closes, pr.result.targets, pr.result.config.scaled(m), opens=opens))
        rows.append({"cost_mult": m, "fee_bps": cfg.fee_bps * m, "slippage_bps": cfg.slippage_bps * m,
                     "total_return": met["total_return"], "cagr": met["cagr"],
                     "sharpe": met["sharpe"], "max_drawdown": met["max_drawdown"]})
    return pd.DataFrame(rows)
