"""크로스섹션 모멘텀 (주식 전용, 다종목)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, register


@register
class CrossSectionalMomentum(Strategy):
    """매월 첫 거래일 종가 기준, (lookback, skip) 모멘텀 상위 top_n 동일비중 롱.

    - 월 첫 바(t)의 종가까지 정보로 순위를 매기고, 엔진의 shift(1)로 t+1부터 보유.
    - 리밸런싱 판단에 다음 바의 날짜를 쓰지 않으므로 데이터를 잘라도 결과가 같다.
    - 종목 리스트는 사용자가 지정 → 현재 살아남은 종목만 고르면 생존편향이 생긴다.
    """

    name = "xsec_momentum"
    multi_asset = True
    markets = ("stock",)
    default_params = {"lookback": 252, "skip": 21, "top_n": 3, "abs_filter": False}
    param_grid = {"lookback": [126, 252], "top_n": [2, 3, 5]}
    param_constraint = "skip < lookback"

    @property
    def warmup_bars(self) -> int:
        return int(self.p("lookback"))

    def generate(self, closes: pd.DataFrame) -> pd.DataFrame:
        lb, sk, n = int(self.p("lookback")), int(self.p("skip")), int(self.p("top_n"))
        mom = closes.shift(sk) / closes.shift(lb) - 1.0
        idx = closes.index.tz_localize(None) if closes.index.tz is not None else closes.index
        months = pd.Series(idx.to_period("M"), index=closes.index)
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
