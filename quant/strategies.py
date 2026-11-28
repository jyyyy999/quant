"""전략 모음.

규칙
----
- 모든 전략은 `generate(df)`에서 바 t의 *종가까지*의 정보만으로 target[t]를 만든다.
  (rolling/ewm 같은 인과적 연산만 사용, 전체 표본 통계 사용 금지)
- 실제 체결 시점 이동(shift(1))은 엔진이 담당한다 → 전략에서 미리 shift하지 말 것.
  단, 'N일 신고가 돌파'처럼 *오늘을 제외한* 과거 채널이 필요하면 채널 자체를 shift한다.

새 전략 추가 방법
----------------
    @register
    class MyStrategy(Strategy):
        name = "my_strategy"
        default_params = {"window": 20}
        default_grid = {"window": [10, 20, 50]}

        def generate(self, df):
            return (df["close"] > df["close"].rolling(self.p("window")).mean()).astype(float)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .engine import infer_periods_per_year

REGISTRY: dict[str, type["Strategy"]] = {}


def register(cls: type["Strategy"]) -> type["Strategy"]:
    """클래스 데코레이터: 이름 기반 레지스트리에 전략 등록."""
    if not getattr(cls, "name", None):
        raise ValueError("전략 클래스에 name이 필요합니다")
    REGISTRY[cls.name] = cls
    return cls


def get_strategy(name: str, **params: Any) -> "Strategy":
    if name not in REGISTRY:
        raise KeyError(f"알 수 없는 전략 '{name}'. 사용 가능: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](**params)


def list_strategies() -> list[str]:
    return sorted(REGISTRY)


class Strategy(ABC):
    name: ClassVar[str] = ""
    default_params: ClassVar[dict[str, Any]] = {}
    default_grid: ClassVar[dict[str, list]] = {}
    default_constraint: ClassVar[str | None] = None  # 그리드 서치 제약식 (예: "fast < slow")
    multi_asset: ClassVar[bool] = False              # True면 generate(종가 패널) → 비중 DataFrame
    markets: ClassVar[tuple[str, ...]] = ("crypto", "stock")

    def __init__(self, **params: Any) -> None:
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: 알 수 없는 파라미터 {sorted(unknown)}; "
                             f"허용: {sorted(self.default_params)}")
        self.params: dict[str, Any] = {**self.default_params, **params}

    def p(self, key: str) -> Any:
        return self.params[key]

    @property
    def max_leverage(self) -> float:
        return float(self.params.get("max_leverage", 1.0))

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.Series | pd.DataFrame:
        """목표 포지션 반환 (단일 종목: Series, 다종목: DataFrame)."""

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"


def _hold_state(enter_long: np.ndarray, exit_long: np.ndarray,
                enter_short: np.ndarray | None = None,
                exit_short: np.ndarray | None = None) -> np.ndarray:
    """진입/청산 신호 배열로 상태기계 포지션(1/0/-1)을 만든다. 순차적이므로 룩어헤드 없음."""
    n = len(enter_long)
    out = np.zeros(n)
    state = 0.0
    for i in range(n):
        if state == 1 and exit_long[i]:
            state = 0.0
        elif state == -1 and exit_short is not None and exit_short[i]:
            state = 0.0
        if state == 0:
            if enter_long[i]:
                state = 1.0
            elif enter_short is not None and enter_short[i]:
                state = -1.0
        out[i] = state
    return out


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI (ewm alpha=1/period, adjust=False → 인과적)."""
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(down != 0, 100.0).where(up.notna())


# ---------------------------------------------------------------------------
# 단일 종목 전략
# ---------------------------------------------------------------------------
@register
class SMACross(Strategy):
    """단·장기 이동평균 교차. fast > slow면 롱, 아니면 숏(allow_short) 또는 현금."""
    name = "sma_cross"
    default_params = {"fast": 20, "slow": 100, "allow_short": False}
    default_grid = {"fast": [10, 20, 50], "slow": [50, 100, 200]}
    default_constraint = "fast < slow"

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        fast = c.rolling(int(self.p("fast"))).mean()
        slow = c.rolling(int(self.p("slow"))).mean()
        short_val = -1.0 if self.p("allow_short") else 0.0
        pos = pd.Series(np.where(fast > slow, 1.0, short_val), index=df.index)
        return pos.where(slow.notna(), 0.0)  # 워밍업 구간은 0


@register
class Donchian(Strategy):
    """돈치안(터틀) 돌파: 종가가 직전 entry일 고가 돌파 시 진입, 직전 exit일 저가 이탈 시 청산."""
    name = "donchian"
    default_params = {"entry": 55, "exit": 20, "allow_short": False}
    default_grid = {"entry": [20, 55, 100], "exit": [10, 20, 50]}
    default_constraint = "exit < entry"

    def generate(self, df: pd.DataFrame) -> pd.Series:
        e, x = int(self.p("entry")), int(self.p("exit"))
        # 채널은 오늘을 제외한 과거 구간 → shift(1). 오늘 종가와 비교하므로 룩어헤드 없음.
        upper = df["high"].rolling(e).max().shift(1)
        lower = df["low"].rolling(e).min().shift(1)
        exit_low = df["low"].rolling(x).min().shift(1)
        exit_high = df["high"].rolling(x).max().shift(1)
        c = df["close"]
        short = bool(self.p("allow_short"))
        pos = _hold_state((c > upper).to_numpy(), (c < exit_low).to_numpy(),
                          (c < lower).to_numpy() if short else None,
                          (c > exit_high).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)


@register
class RSIReversion(Strategy):
    """RSI 평균회귀: RSI < lower 롱 진입, RSI > exit_level 청산 (숏은 대칭)."""
    name = "rsi_reversion"
    default_params = {"period": 14, "lower": 30, "upper": 70, "exit_level": 50, "allow_short": False}
    default_grid = {"period": [7, 14, 21], "lower": [20, 25, 30]}
    default_constraint = "lower < exit_level < upper"

    def generate(self, df: pd.DataFrame) -> pd.Series:
        r = rsi(df["close"], int(self.p("period")))
        lo, hi, ex = self.p("lower"), self.p("upper"), self.p("exit_level")
        short = bool(self.p("allow_short"))
        pos = _hold_state((r < lo).to_numpy(), (r > ex).to_numpy(),
                          (r > hi).to_numpy() if short else None,
                          (r < ex).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)


@register
class BollingerReversion(Strategy):
    """볼린저 밴드 평균회귀: 하단 밴드 이탈 시 롱, 중심선 회복 시 청산 (숏은 대칭)."""
    name = "bollinger"
    default_params = {"period": 20, "k": 2.0, "allow_short": False}
    default_grid = {"period": [10, 20, 50], "k": [1.5, 2.0, 2.5]}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        n, k = int(self.p("period")), float(self.p("k"))
        mid = c.rolling(n).mean()
        sd = c.rolling(n).std(ddof=0)
        upper, lower = mid + k * sd, mid - k * sd
        short = bool(self.p("allow_short"))
        pos = _hold_state((c < lower).to_numpy(), (c >= mid).to_numpy(),
                          (c > upper).to_numpy() if short else None,
                          (c <= mid).to_numpy() if short else None)
        return pd.Series(pos, index=df.index)


@register
class TSMomentum(Strategy):
    """시계열 모멘텀 + 변동성 타기팅.

    방향 = sign(lookback 바 수익률), 크기 = target_vol / 실현변동성(vol_window), 상한 max_leverage.
    """
    name = "ts_momentum"
    default_params = {"lookback": 90, "target_vol": 0.4, "max_leverage": 2.0,
                      "vol_window": 30, "allow_short": False}
    default_grid = {"lookback": [30, 60, 90, 180], "target_vol": [0.2, 0.4, 0.6]}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"]
        ppy = df.attrs.get("periods_per_year") or infer_periods_per_year(
            df.index, df.attrs.get("market", "crypto"))
        mom = c / c.shift(int(self.p("lookback"))) - 1.0
        direction = np.sign(mom)
        if not self.p("allow_short"):
            direction = direction.clip(lower=0)
        vol = np.log(c).diff().rolling(int(self.p("vol_window"))).std() * np.sqrt(ppy)
        size = (float(self.p("target_vol")) / vol).clip(upper=float(self.p("max_leverage")))
        pos = (direction * size).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return pos


# ---------------------------------------------------------------------------
# 다종목 전략 (주식 전용)
# ---------------------------------------------------------------------------
@register
class CrossSectionalMomentum(Strategy):
    """크로스섹션 모멘텀: 매월 첫 거래일 종가 기준, (lookback, skip) 모멘텀 상위 top_n 동일비중 롱.

    - 월 첫 바(t)의 종가까지 정보로 순위를 매기고, 엔진의 shift(1)로 t+1부터 보유.
    - 리밸런싱 판단에 '다음 바의 날짜'를 쓰지 않으므로 데이터를 잘라도 결과가 같다.
    - 종목 리스트는 사용자가 지정 → 현재 살아남은 종목만 고르면 생존편향이 생긴다.
    """
    name = "xsec_momentum"
    multi_asset = True
    markets = ("stock",)
    default_params = {"lookback": 252, "skip": 21, "top_n": 3, "abs_filter": False}
    default_grid = {"lookback": [126, 252], "top_n": [2, 3, 5]}

    def generate(self, closes: pd.DataFrame) -> pd.DataFrame:
        lb, sk, n = int(self.p("lookback")), int(self.p("skip")), int(self.p("top_n"))
        mom = closes.shift(sk) / closes.shift(lb) - 1.0
        months = closes.index.tz_localize(None).to_period("M") if closes.index.tz is not None \
            else closes.index.to_period("M")
        months = pd.Series(months, index=closes.index)
        is_rebal = months != months.shift(1)
        is_rebal.iloc[0] = False  # 첫 바는 이력이 없으므로 제외

        weights = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        for t in closes.index[is_rebal.to_numpy()]:
            m = mom.loc[t].dropna()
            if self.p("abs_filter"):
                m = m[m > 0]
            row = pd.Series(0.0, index=closes.columns)
            if len(m):
                top = m.sort_values(ascending=False).index[:n]
                row[top] = 1.0 / n  # 후보가 n보다 적으면 나머지는 현금
            weights.loc[t] = row
        return weights.ffill().fillna(0.0)
