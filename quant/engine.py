"""벡터화 백테스트 엔진.

핵심 규약 (룩어헤드 방지)
------------------------
전략은 각 바 t의 *종가까지* 정보로 목표 포지션 target[t]를 낸다.
엔진은 이를 한 바 뒤로 민다:  position[t] = target[t-1]   (shift(1))
즉 바 t 종가에 계산된 신호는 바 t 종가에 체결되어 바 t+1의 수익률부터 적용된다.
바 t의 수익률 r[t] = close[t]/close[t-1] - 1 은 position[t] (= target[t-1])만 곱해지므로
target[t] 이후 값이 과거 수익률에 영향을 줄 수 없다. (tests/test_lookahead.py 참고)

비용
----
- 거래비용: 회전율 |position[t] - position[t-1]| × (fee_bps + slippage_bps) / 1e4
- 보유비용: 연율 rate를 바 단위로 나눠 |position| 에 부과 (크립토 펀딩 / 주식 공매도 대차비용)

단순화 가정 (README에도 명시)
- 목표 비중이 변하지 않으면 거래가 없다고 본다 (가격 드리프트로 인한 비중 변화의 리밸런싱 비용 무시).
- 체결가는 신호 바의 종가 + 슬리피지(bps). 시장 충격, 부분 체결, 강제청산은 모델링하지 않는다.
- 거래비용은 해당 바 수익률에서 가산적으로 차감한다: net[t] = pos[t]·r[t] − 비용[t] − 보유비용[t].
  따라서 Σ거래비용 = Σ회전율 × 편도비용 이 정확히 성립하고, 복리 자산곡선에서의 비용 효과는
  (1 − 편도비용)^회전율 과 2차 항(비용×수익률) 차이만 난다.

⚠️ 공개 API — 아래 __all__ 의 시그니처/의미 변경 시 리뷰 필수.
   다른 모듈(research, report, 전략, 테스트)이 모두 의존한다. tests/test_public_api.py 가 시그니처를 고정한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import interval_to_timedelta

__all__ = ["BacktestConfig", "BacktestResult", "run_backtest", "buy_and_hold",
           "infer_periods_per_year", "extract_trades", "DAYS_PER_YEAR"]

DAYS_PER_YEAR = {"crypto": 365.0, "stock": 252.0}
STOCK_HOURS_PER_DAY = 6.5


def infer_periods_per_year(index: pd.DatetimeIndex, market: str = "crypto",
                           interval: str | None = None) -> float:
    """연율화 계수(연간 바 개수)를 계산한다. ⚠️ 공개 API — 변경 시 리뷰 필수.

    - 크립토: 365일 × (하루 바 수)  — 24/7 시장. 1h=8760, 4h=2190, 1d=365
    - 주식 일봉: 252
    - 주식 장중: 252 × (실제 거래일당 바 수의 중앙값). 인덱스가 2거래일 미만이면 6.5시간 / 바 간격.
      (예: yfinance 1h 바는 09:30~15:30 시작 7개/일 → 1764. 6.5h/1h=1638로 계산하면 약 7% 과소)
    - 주봉 이상: 달력 기준 365.25일 / 바 간격
    interval이 주어지면 바 간격은 interval 문자열을 따르고, 없으면 인덱스 간격의 중앙값을 쓴다.
    """
    if interval:
        step = interval_to_timedelta(interval)
    else:
        if len(index) < 2:
            return DAYS_PER_YEAR.get(market, 365.0)
        # 중앙값을 써서 주말/휴장 갭의 영향을 줄인다
        step = pd.Series(index).diff().dropna().median()
    days = step.total_seconds() / 86400
    if days >= 6.5:
        return 365.25 / days
    if market == "stock":
        if days >= 1:  # 일봉(주말 제외 → 중앙값 1일)
            return 252.0 / round(days)
        # 장중: 실제 거래일당 바 수를 센다 (정규장 6.5시간이 바 간격으로 나누어떨어지지 않음)
        if len(index) >= 2:
            per_day = pd.Series(1, index=pd.DatetimeIndex(index).normalize()).groupby(level=0).size()
            if len(per_day) >= 2:
                return 252.0 * float(per_day.median())
        return 252.0 * STOCK_HOURS_PER_DAY * 3600 / step.total_seconds()
    return 365.0 * 86400 / step.total_seconds()


@dataclass
class BacktestConfig:
    """백테스트 비용/제약 설정. ⚠️ 공개 API — 필드 변경 시 리뷰 필수."""

    fee_bps: float = 0.0            # 편도 수수료 (bps)
    slippage_bps: float = 0.0       # 편도 슬리피지 (bps)
    holding_cost_annual: float = 0.0  # 연율 보유비용 (예: 0.1 = 연 10%)
    holding_cost_side: str = "both"   # "both" | "long" | "short" — 어느 쪽 포지션에 부과할지
    max_leverage: float = 1.0       # |포지션| 상한 (종목 합계 기준)
    periods_per_year: float | None = None
    market: str = "crypto"

    @property
    def cost_rate(self) -> float:
        """편도 거래비용 비율 (예: 4bps+1bps → 0.0005)."""
        return (self.fee_bps + self.slippage_bps) / 1e4

    def scaled(self, mult: float) -> BacktestConfig:
        """수수료·슬리피지를 mult배 한 설정 (비용 민감도 분석용)."""
        return BacktestConfig(self.fee_bps * mult, self.slippage_bps * mult, self.holding_cost_annual,
                              self.holding_cost_side, self.max_leverage, self.periods_per_year, self.market)


@dataclass
class BacktestResult:
    """백테스트 결과 컨테이너. 모든 시계열은 입력 가격과 같은 인덱스. ⚠️ 공개 API — 필드 변경 시 리뷰 필수."""

    returns: pd.Series          # 순수익률 (비용 차감 후)
    gross_returns: pd.Series    # 비용 차감 전
    trading_costs: pd.Series    # 바별 거래비용 (수익률 단위)
    holding_costs: pd.Series    # 바별 보유비용 (수익률 단위)
    equity: pd.Series           # 1.0에서 시작하는 자산곡선
    positions: pd.DataFrame     # 실제 보유 포지션 (shift 적용 후), 컬럼=종목
    targets: pd.DataFrame       # 전략이 낸 목표 포지션 (shift 전)
    turnover: pd.Series
    trades: pd.DataFrame
    periods_per_year: float
    config: BacktestConfig = field(repr=False, default_factory=BacktestConfig)

    @property
    def net_position(self) -> pd.Series:
        return self.positions.sum(axis=1)

    @property
    def gross_exposure(self) -> pd.Series:
        return self.positions.abs().sum(axis=1)


def _is_ohlcv(x: object) -> bool:
    return isinstance(x, pd.DataFrame) and {"open", "high", "low", "close"} <= set(x.columns)


def _as_frame(x: pd.Series | pd.DataFrame, name: str = "asset") -> pd.DataFrame:
    if isinstance(x, pd.Series):
        return x.to_frame(name if x.name is None else str(x.name))
    return x


def run_backtest(
    prices: pd.Series | pd.DataFrame,
    target: pd.Series | pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """목표 포지션 시계열로 백테스트를 실행한다. ⚠️ 공개 API — 변경 시 리뷰 필수.

    prices : 종가 Series(단일 종목) / 종가 DataFrame(다종목, 컬럼=종목) / OHLCV DataFrame(close만 사용)
    target : 목표 포지션 (shift 전, 바 t 종가 기준). 단일 종목은 Series, 다종목은 종목별 비중 DataFrame.
             인덱스가 prices와 다르면 prices 인덱스로 맞추고 빈 곳은 0.
    config : 비용/레버리지 설정. 연율화 계수는 config.periods_per_year → 없으면 인덱스로 추론.
    반환   : BacktestResult (position = target.shift(1) 적용 후 결과)
    """
    cfg = config or BacktestConfig()
    market = getattr(prices, "attrs", {}).get("market", cfg.market)
    if _is_ohlcv(prices):
        # OHLCV 프레임은 target 형태와 무관하게 항상 close만 쓴다
        # (이전 버전: DataFrame target이면 open/high/low/volume까지 '종목'으로 취급하던 버그)
        prices = prices["close"]
        if isinstance(target, pd.DataFrame):
            if target.shape[1] != 1:
                raise ValueError("OHLCV 단일 종목에는 Series 또는 1열 DataFrame target만 허용됩니다")
            target = target.iloc[:, 0]
    close = _as_frame(prices, "asset").astype(float)
    tgt = _as_frame(target, close.columns[0]).reindex(close.index)
    if isinstance(target, pd.Series):
        tgt.columns = close.columns
    tgt = tgt.reindex(columns=close.columns).astype(float).fillna(0.0)

    # 가격이 없는(상장 전/결측) 종목은 보유 불가
    tgt = tgt.where(close.notna(), 0.0)

    # 레버리지 상한: 종목 합계 |비중|이 max_leverage를 넘으면 비례 축소
    gross = tgt.abs().sum(axis=1)
    scale = (cfg.max_leverage / gross).where(gross > cfg.max_leverage, 1.0)
    tgt = tgt.mul(scale, axis=0)

    ppy = cfg.periods_per_year or infer_periods_per_year(close.index, market)

    # ---- 룩어헤드 방지의 핵심 ------------------------------------------------
    # 바 t 종가 신호(target[t]) → 바 t+1부터 보유. 첫 바는 포지션 0.
    pos = tgt.shift(1).fillna(0.0)
    # -------------------------------------------------------------------------

    asset_ret = close.pct_change(fill_method=None).fillna(0.0)
    gross_ret = (pos * asset_ret).sum(axis=1)

    # 회전율: 포지션 변화량. 바 t의 포지션 변화는 바 t-1 종가에 체결된 거래이며
    # 그 비용은 바 t 수익률에서 차감한다.
    turnover = pos.diff().abs().sum(axis=1)
    turnover.iloc[0] = pos.iloc[0].abs().sum()
    trading_cost = turnover * cfg.cost_rate

    if cfg.holding_cost_side == "long":
        exposure = pos.clip(lower=0).sum(axis=1)
    elif cfg.holding_cost_side == "short":
        exposure = (-pos.clip(upper=0)).sum(axis=1)
    else:
        exposure = pos.abs().sum(axis=1)
    holding_cost = exposure * cfg.holding_cost_annual / ppy

    net = gross_ret - trading_cost - holding_cost
    equity = (1.0 + net).cumprod()
    # 파산(자본 ≤ 0) 이후는 0으로 고정
    if (equity <= 0).any():
        first = equity.index[np.argmax((equity <= 0).values)]
        equity.loc[first:] = 0.0
        net.loc[first:] = 0.0
        net.loc[first] = -1.0

    trades = extract_trades(pos, asset_ret, cfg, ppy)
    return BacktestResult(net, gross_ret, trading_cost, holding_cost, equity, pos, tgt,
                          turnover, trades, ppy, cfg)


def extract_trades(pos: pd.DataFrame, asset_ret: pd.DataFrame, cfg: BacktestConfig,
                   ppy: float) -> pd.DataFrame:
    """보유 포지션에서 트레이드 목록을 추출한다. ⚠️ 공개 API — 컬럼 변경 시 리뷰 필수.

    트레이드 = 같은 방향(부호)의 0이 아닌 포지션이 연속된 구간.
    - entry_time: 진입 체결 바 (첫 보유 바의 직전 바 종가)
    - exit_time : 청산 체결 바 (마지막 보유 바의 종가). 데이터 끝까지 보유 중이면 open=True
    - return    : 포지션 크기와 무관한 '단위 노출' 기준 수익률
                  = Π(1 + 방향×r − 보유비용 − [첫 바]진입비용) × (1 − 청산비용) − 1
    """
    records = []
    c = cfg.cost_rate
    idx = pos.index
    for col in pos.columns:
        p = pos[col].to_numpy()
        r = asset_ret[col].to_numpy()
        sign = np.sign(np.where(np.abs(p) < 1e-12, 0.0, p))
        n = len(sign)
        i = 0
        while i < n:
            if sign[i] == 0:
                i += 1
                continue
            s = sign[i]
            j = i
            while j + 1 < n and sign[j + 1] == s:
                j += 1
            seg = s * r[i:j + 1]
            side_charged = (cfg.holding_cost_side == "both"
                            or (cfg.holding_cost_side == "long" and s > 0)
                            or (cfg.holding_cost_side == "short" and s < 0))
            h = cfg.holding_cost_annual / ppy if side_charged else 0.0
            factors = 1.0 + seg - h
            factors[0] -= c
            is_open = j == n - 1
            ret = float(np.prod(factors) * (1.0 if is_open else (1.0 - c)) - 1.0)
            records.append({
                "symbol": col,
                "direction": "long" if s > 0 else "short",
                "entry_time": idx[i - 1] if i > 0 else idx[i],
                "exit_time": idx[j],
                "bars": j - i + 1,
                "holding_days": (idx[j] - (idx[i - 1] if i > 0 else idx[i])).total_seconds() / 86400,
                "avg_size": float(np.mean(np.abs(p[i:j + 1]))),
                "return": ret,
                "open": is_open,
            })
            i = j + 1
    cols = ["symbol", "direction", "entry_time", "exit_time", "bars", "holding_days",
            "avg_size", "return", "open"]
    df = pd.DataFrame(records, columns=cols)
    return df.sort_values("entry_time").reset_index(drop=True) if len(df) else df


def buy_and_hold(prices: pd.Series | pd.DataFrame, config: BacktestConfig | None = None) -> BacktestResult:
    """비교 기준 Buy & Hold. 비용 없음, 첫 바 종가 진입. ⚠️ 공개 API — 변경 시 리뷰 필수.

    단일 종목: 항상 100% 롱.  다종목: 가용 종목 동일비중(매 바 리밸런싱 가정).
    """
    cfg = config or BacktestConfig()
    if _is_ohlcv(prices):
        close = prices[["close"]]
        market = prices.attrs.get("market", cfg.market)
    else:
        close = _as_frame(prices)
        market = getattr(prices, "attrs", {}).get("market", cfg.market)
    avail = close.notna().astype(float)
    w = avail.div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    bh_cfg = BacktestConfig(market=market, periods_per_year=cfg.periods_per_year, max_leverage=1.0)
    # 목표 비중을 첫 바부터 1로 두면 shift(1)에 의해 첫 바 종가 진입 → 두 번째 바부터 수익.
    # 따라서 B&H 자산곡선 = close / close[0].
    return run_backtest(close, w, bh_cfg)
