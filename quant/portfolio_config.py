"""포트폴리오 실행 설정 YAML — 백테스트(`run.py portfolio --portfolio`)와 라이브(`run.py live --portfolio`)가
같은 파일을 읽어 같은 목표 비중을 계산하도록 한다.

형식 (모든 최상위 키 필수, `live`만 선택):

    name: h1_etf_trend
    market: stock                # 현재 stock만 지원 (라이브가 미국 주식 페이퍼 전용)
    interval: 1d
    universe: [SPY, QQQ, ...]
    strategies:
      - name: ts_momentum
        params: {lookback: 252, ...}
    allocation: inv_vol          # quant.portfolio.ALLOCATIONS
    rebalance: monthly           # quant.portfolio.REBALANCES
    vol_window: 60
    execution: next_open         # engine.EXECUTIONS. 라이브는 next_open만 허용 (장 마감 후 신호 → 다음 날 시가)
    max_leverage: 1.0
    costs: {fee_bps: 1.0, slippage_bps: 2.0, holding_cost_annual: 0.01, holding_cost_side: short}
    live:
      fractional: false          # 목표 비중 → 주식 수 변환 시 소수점 주식 사용 여부

목표 비중은 `target_weights()` 하나로만 계산한다: 종목별 OHLCV → 종가 패널 → `run_portfolio`(종가 체결 규칙)
→ `result.targets` (바 t 종가까지의 정보로 정한 비중). 라이브는 마지막 행만 쓴다.

목표 비중 규칙과 체결 시점은 분리한다
---------------------------------------
`execution`은 정해진 목표 비중을 *언제 체결하느냐*만 바꾼다. 배분(inv_vol/risk_parity의 σ·공분산, sleeve 드리프트)은
`execution`과 무관하게 항상 종가 체결 기준 sleeve 수익률로 계산한다 (h1_etf_trend.md §5 스크립트와 같은 규칙).
`run_portfolio`에 next_open을 그대로 주면 sleeve 수익률이 시가 체결 기준이 되어, 최근 청산한 sleeve는 창 안에
밤사이 갭 수익률 몇 개만 남아 σ가 거의 0 → 1/σ 배분이 그 (현금) sleeve로 쏠려 총노출이 급감한다
(실데이터 2026-12-03: §5 규칙 29.95% vs next_open 배분 4.91%, IEF sleeve가 신호 0인데 자본 83%).
그래서 next_open이면 종가 규칙으로 정한 목표 비중을 엔진에 시가 체결로 넣어 평가한다 (`run_spec`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .data import closes_panel
from .engine import EXECUTIONS, BacktestConfig, infer_periods_per_year, run_backtest
from .portfolio import ALLOCATIONS, REBALANCES, PortfolioResult, book_config, run_portfolio
from .strategies import Strategy, get_strategy

__all__ = ["PortfolioSpec", "load_portfolio_spec", "panels", "run_spec", "target_weights", "leverage_cap"]

SYMBOL_RE = re.compile(r"[A-Z][A-Z0-9.-]*")
_KEYS = {"name", "market", "interval", "universe", "strategies", "allocation", "rebalance", "vol_window",
         "execution", "max_leverage", "costs", "live"}
_COST_KEYS = {"fee_bps", "slippage_bps", "holding_cost_annual", "holding_cost_side"}
_LIVE_KEYS = {"fractional"}


@dataclass(frozen=True)
class PortfolioSpec:
    """YAML 한 파일에 담긴 포트폴리오 실행 설정."""

    name: str
    symbols: tuple[str, ...]
    strategies: tuple[tuple[str, dict[str, Any]], ...]
    allocation: str
    rebalance: str
    vol_window: int
    execution: str
    max_leverage: float
    costs: dict[str, Any]
    market: str = "stock"
    interval: str = "1d"
    fractional: bool = False
    path: Path | None = field(default=None, compare=False)

    def build_strategies(self) -> list[Strategy]:
        return [get_strategy(name, **params) for name, params in self.strategies]

    def backtest_config(self, index: pd.DatetimeIndex | None = None) -> BacktestConfig:
        """비용·레버리지·체결 설정. 연율화 계수는 interval 기준이라 데이터 길이와 무관하다 (주식 1d = 252)."""
        ppy = infer_periods_per_year(index if index is not None else pd.DatetimeIndex([]), self.market,
                                     self.interval)
        return BacktestConfig(**self.costs, max_leverage=self.max_leverage, periods_per_year=ppy,
                              market=self.market, execution=self.execution)

    @property
    def warmup_bars(self) -> int:
        """첫 배분이 가능해지기까지 필요한 최소 바 수 (전략 워밍업 + 배분 변동성 창)."""
        return max(s.warmup_bars for s in self.build_strategies()) + self.vol_window


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def load_portfolio_spec(path: str | Path) -> PortfolioSpec:
    """YAML을 읽어 검증한다. 모르는 키·빠진 키·잘못된 값은 ValueError."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(raw, dict), f"{path}: 최상위가 매핑이어야 합니다")
    unknown = set(raw) - _KEYS
    missing = _KEYS - {"live"} - set(raw)
    _require(not unknown, f"{path}: 알 수 없는 키 {sorted(unknown)}")
    _require(not missing, f"{path}: 빠진 키 {sorted(missing)}")

    _require(raw["market"] == "stock", f"{path}: market은 stock만 지원합니다")
    symbols = tuple(str(s).strip().upper() for s in raw["universe"] or [])
    _require(bool(symbols) and len(set(symbols)) == len(symbols),
             f"{path}: universe는 중복 없는 티커 목록이어야 합니다")
    bad = [s for s in symbols if not SYMBOL_RE.fullmatch(s)]
    _require(not bad, f"{path}: 잘못된 티커 {bad}")

    strategies = []
    for item in raw["strategies"] or []:
        _require(isinstance(item, dict) and set(item) <= {"name", "params"} and "name" in item,
                 f"{path}: strategies 항목은 {{name, params}} 매핑이어야 합니다")
        params = dict(item.get("params") or {})
        get_strategy(item["name"], **params)  # 알 수 없는 전략·파라미터는 여기서 실패
        strategies.append((item["name"], params))
    _require(bool(strategies), f"{path}: strategies가 비어 있습니다")

    _require(raw["allocation"] in ALLOCATIONS, f"{path}: allocation은 {ALLOCATIONS} 중 하나")
    _require(raw["rebalance"] in REBALANCES, f"{path}: rebalance는 {sorted(REBALANCES)} 중 하나")
    _require(raw["execution"] in EXECUTIONS, f"{path}: execution은 {EXECUTIONS} 중 하나")
    _require(isinstance(raw["vol_window"], int) and raw["vol_window"] >= 2, f"{path}: vol_window는 2 이상의 정수")
    costs = dict(raw["costs"] or {})
    _require(set(costs) == _COST_KEYS, f"{path}: costs 키는 {sorted(_COST_KEYS)} 전부여야 합니다")
    live = dict(raw.get("live") or {})
    _require(set(live) <= _LIVE_KEYS, f"{path}: live 키는 {sorted(_LIVE_KEYS)}만 허용")
    _require(isinstance(live.get("fractional", False), bool), f"{path}: live.fractional은 true/false")

    spec = PortfolioSpec(
        name=str(raw["name"]), symbols=symbols, strategies=tuple(strategies), allocation=raw["allocation"],
        rebalance=raw["rebalance"], vol_window=raw["vol_window"], execution=raw["execution"],
        max_leverage=float(raw["max_leverage"]), costs=costs, market=raw["market"], interval=str(raw["interval"]),
        fractional=live.get("fractional", False), path=path,
    )
    spec.backtest_config()  # 비용 값 검증 (BacktestConfig)
    return spec


def panels(spec: PortfolioSpec, frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """종목별 OHLCV → (종가 패널, 시가 패널 | None). 컬럼 순서 = spec.symbols. 시가는 next_open일 때만."""
    missing = [s for s in spec.symbols if s not in frames]
    _require(not missing, f"데이터 없는 종목: {missing}")
    frames = {s: frames[s] for s in spec.symbols}
    closes = closes_panel(frames)[list(spec.symbols)]
    closes.attrs.update(market=spec.market,
                        periods_per_year=infer_periods_per_year(closes.index, spec.market, spec.interval))
    opens = None
    if spec.execution == "next_open":
        opens = pd.DataFrame({s: f["open"] for s, f in frames.items()}).reindex(index=closes.index,
                                                                                 columns=closes.columns)
    return closes, opens


def _signal_portfolio(spec: PortfolioSpec, closes: pd.DataFrame) -> PortfolioResult:
    """목표 비중 규칙: execution과 무관하게 종가 체결 기준 sleeve 수익률로 배분한다 (모듈 docstring)."""
    cfg = replace(spec.backtest_config(closes.index), execution="close")
    return run_portfolio(closes, spec.build_strategies(), cfg, spec.allocation, spec.rebalance, spec.vol_window)


def run_spec(spec: PortfolioSpec, frames: dict[str, pd.DataFrame],
             closes: pd.DataFrame | None = None, opens: pd.DataFrame | None = None) -> PortfolioResult:
    """설정 그대로 포트폴리오 백테스트 (비용 반영). 패널을 이미 만들었으면 closes/opens로 넘긴다.

    목표 비중은 `target_weights`와 같고, `result`는 그 비중을 spec.execution 시점에 체결한 엔진 결과다.
    shares / sleeve_returns / rebalance_dates는 목표 비중을 정한 종가 규칙 기준이다.
    """
    if closes is None:
        closes, opens = panels(spec, frames)
    signal = _signal_portfolio(spec, closes)
    if spec.execution == "close":
        return signal
    cfg = replace(signal.result.config, execution=spec.execution)  # book_config 레버리지 상한 유지
    return replace(signal, result=run_backtest(closes, signal.result.targets, cfg, opens=opens))


def target_weights(spec: PortfolioSpec, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """바별 포트폴리오 목표 비중 (shift 전). 행 t는 바 t 종가까지의 정보만 쓴다. 체결 시점(execution)과 무관."""
    closes, _ = panels(spec, frames)
    return _signal_portfolio(spec, closes).result.targets


def leverage_cap(spec: PortfolioSpec) -> float:
    """합산 목표 비중의 총노출 상한 (run_portfolio가 쓰는 book_config와 같다)."""
    return book_config(spec.backtest_config(), spec.build_strategies()).max_leverage
