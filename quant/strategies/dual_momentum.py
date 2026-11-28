"""이중 모멘텀(절대 + 상대) 전략."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, register


@register
class DualMomentum(Strategy):
    """절대 모멘텀을 통과한 종목 중 상대 모멘텀 상위 top_n에 동일비중으로 롱.

    - 상대 모멘텀: lookback 바 수익률이 높은 종목을 고른다.
    - 절대 모멘텀: 수익률이 abs_threshold를 넘는 종목만 후보로 남긴다 (전부 미달이면 전액 현금).
    - 월 첫 거래일 종가까지의 정보로 순위를 매기고, 엔진의 shift(1)로 다음 바부터 보유한다.
    - 후보가 top_n보다 적으면 남은 비중은 현금으로 둔다.
    """

    name = "dual_momentum"
    multi_asset = True
    default_params = {"lookback": 90, "top_n": 1, "abs_threshold": 0.0}
    param_grid = {"lookback": [30, 90, 180], "top_n": [1, 2, 3]}
    param_constraint = None

    @property
    def warmup_bars(self) -> int:
        return int(self.p("lookback"))

    def generate(self, closes: pd.DataFrame) -> pd.DataFrame:
        lb, n = int(self.p("lookback")), int(self.p("top_n"))
        threshold = float(self.p("abs_threshold"))
        mom = closes / closes.shift(lb) - 1.0
        idx = closes.index.tz_localize(None) if closes.index.tz is not None else closes.index
        months = pd.Series(idx.to_period("M"), index=closes.index)
        is_rebal = months != months.shift(1)
        is_rebal.iloc[0] = False  # 첫 바는 이력이 없으므로 제외

        weights = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        for t in closes.index[is_rebal.to_numpy()]:
            m = mom.loc[t].dropna()
            m = m[m > threshold]  # 절대 모멘텀 필터
            row = pd.Series(0.0, index=closes.columns)
            if len(m):
                top = m.sort_values(ascending=False).index[:n]  # 상대 모멘텀 상위
                row[top] = 1.0 / n
            weights.loc[t] = row
        return weights.ffill().fillna(0.0)
