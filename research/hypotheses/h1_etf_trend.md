# H1 — 미국 멀티에셋 ETF 추세추종 포트폴리오 (사전 등록)

등록 2026-11-29 (Asia/Seoul). **이 문서는 실행 전에 단독 커밋한다.** 실행 결과는 [`h1_result.md`](h1_result.md)에 따로 기록하고,
이 문서의 가설·설정·판정 기준은 결과를 본 뒤 고치지 않는다.

## 1. 가설

미국 멀티에셋 ETF(`research/universes/us_etf.yaml` 유니버스 21종 **전체**)에 똑같은 추세추종 규칙을 적용한다.
규칙은 `ts_momentum` 12개월 룩백에 변동성 타기팅을 붙이고, 파라미터를 고정한다(최적화 없음).
이 규칙을 역변동성(inv_vol) 포트폴리오로 합치면 **비용 2배에서도 OOS Sharpe > 0.5**다.

## 2. ⚠️ 데이터 스누핑 위험

이 가설은 [`research/findings.md`](../findings.md)(v1 매트릭스 결과)를 **본 뒤에** 세웠다. 그래서 진짜 사전 가설이 아니다.

- v1에서 ETF 추세추종 롱 편향(sma_cross·adx_sma·ts_momentum·macd)이 "약하게, 넓게 통한다"(breadth 86~95%)는 결과를 봤다.
  분산을 늘려 Sharpe를 키운다는 아이디어는 그 관찰에서 나왔다.
- 평가에 쓰는 가격 데이터(1993~2026-11)는 v1에서 이미 본 데이터와 같은 기간이다. 사전 등록 이후 새로 생긴 데이터(진짜 OOS)는 없다.
- 그래서 여기서 말하는 "OOS"는 **파라미터를 이 데이터로 고르지 않았다**는 뜻일 뿐이다. 연구자가 결과를 보고 가설을 고른 선택 편향은 남는다.
  v1에서 시도한 189개 조합을 고려하면 실제 다중검정 부담은 n_trials=1보다 크다. 아래 판정을 통과해도 이 편향을 감안해야 하고,
  채택하려면 등록 이후 새 데이터로 재검증해야 한다.

## 3. 고정 설정 (실행 전 확정, 변경 금지)

| 항목 | 값 | 근거 |
|---|---|---|
| 유니버스 | `us_etf.yaml` 21종 전체 (SPY QQQ IWM EFA EEM TLT IEF GLD DBC VNQ XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC) | 종목 선별 없음 |
| 데이터 | yfinance 1d, 배당·분할 수정 종가, 시작 = 종목별 상장일, 종료 `2026-11-27`(미포함) | v1 `us_etf_1d.yaml`과 같은 종료일 |
| 전략 | `ts_momentum` 단일 규칙을 모든 종목에 동일 적용 | |
| `lookback` | **252** 바 (12개월) | 가설 정의 |
| `target_vol` | **0.10** (연율) | 아래 레버리지 상한이 1이면 기본값 0.4는 거의 항상 상한에 걸려 변동성 타기팅이 무의미하다. 그래서 ETF 변동성보다 낮은 관용적 값을 고정했다 |
| `max_leverage` | **1.0** (sleeve·합산 모두) | 레버리지를 쓰지 않는다. 엔진은 롱 레버리지 차입비용을 부과하지 않으므로, 레버리지를 쓰면 반영되지 않는 비용이 생긴다 |
| `vol_window` | 30 (전략 기본값) | |
| `allow_short` | False (전략 기본값, 롱/현금) | |
| 포트폴리오 | `quant.portfolio.run_portfolio`, `allocation="inv_vol"`, `rebalance="monthly"`, `vol_window=60` | CLI 기본 리밸런싱·창 |
| 비용 1배 | fee 1bps + slippage 2bps (편도), 숏 대차 연 1% (롱 온리라 미발생) | v1 `us_etf_1d.yaml`과 동일 |
| 비용 2배 | fee 2bps + slippage 4bps | v1 `us_etf_1d_2x.yaml`과 동일. 같은 목표 비중을 2배 비용으로 재평가 (`BacktestConfig.scaled(2.0)`) |
| 현금 수익 | 0 (엔진 무위험이자율 0) | 보수적 |

**평가(OOS) 구간**: 합산 실제 포지션(shift 1 적용 후)이 처음으로 0이 아닌 바부터 데이터 마지막 바까지다.
파라미터를 추정하지 않으므로 학습 구간이 따로 없고, 워밍업(룩백·변동성 창)만 뺀다.
같은 구간의 일 단위 비용 차감 후 수익률로 모든 지표를 계산한다.

참고(판정에 쓰지 않음): 초기 구간은 상장 종목이 적어 사실상 SPY 위주다. 참고용으로 2008-01-01 이후 구간 지표도 함께 기록한다.
2008-01-01은 DBC 상장(2006-02)에 12개월 룩백과 여유를 더한 고정일이다.

## 4. 판정 기준 (criteria.yaml v1 적용, n_trials = 1)

[`research/criteria.yaml`](../criteria.yaml) v1(2026-11-28 고정)의 아래 세 기준을 **그대로** 쓴다. 세 기준을 모두 만족하면 통과다.

| 기준 | 정의 | 통과 조건 |
|---|---|---|
| `dsr` | 비용 1배 평가 구간 일수익률의 Deflated Sharpe Ratio. `quant.research.robustness.deflated_sharpe_ratio`, **n_trials = 1** (→ SR0 = 0), 관측당 Sharpe, 왜도·Pearson 첨도는 v1 리포트와 같은 `scipy.stats.skew` / `kurtosis(fisher=False)` | **> 0.95** |
| `oos_sharpe_cost_2x` | 비용 2배 평가 구간 연율 Sharpe (`quant.metrics.compute_metrics`, ppy = 252) | **> 0.5** |
| `oos_mdd` | 비용 1배 평가 구간 최대낙폭 절댓값 | **< 0.40** |

- `pbo`, `universe_breadth`, `oos_trades`는 이 가설의 판정에 쓰지 않는다. PBO는 시도가 하나뿐이라 정의되지 않는다.
  breadth와 거래 수는 단일 포트폴리오 가설에 맞지 않는다. 거래 수는 참고값으로만 기록한다.
- **결과와 무관하게 기준·설정·평가 구간을 바꾸지 않는다.** 통과하지 못해도 [`h1_result.md`](h1_result.md)에 그대로 기록한다.
  재실행, 파라미터 변경, 다른 배분·리밸런싱 시도는 하지 않는다. 하게 되면 새 가설(H2…)로 따로 등록하고 n_trials에 합산한다.
- 실행은 **한 번만** 한다. 데이터 다운로드 실패 같은 기술적 오류로 결과가 아예 나오지 않은 경우에만 같은 스크립트를 다시 돌린다.

## 5. 실행 스크립트 (고정)

저장소에 새 로직을 추가하지 않는다. 기존 공개 함수만 호출하는 아래 스크립트를 저장소 루트에서 `python`으로 한 번 실행한다.

```python
import json

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kurtosis, skew

from quant import data as qd
from quant.engine import BacktestConfig, infer_periods_per_year, run_backtest
from quant.metrics import compute_metrics
from quant.portfolio import run_portfolio
from quant.research.robustness import deflated_sharpe_ratio
from quant.strategies import get_strategy

END = "2026-11-27"
with open("research/universes/us_etf.yaml", encoding="utf-8") as f:
    symbols = yaml.safe_load(f)["symbols"]
frames = {s: qd.load_yfinance(s, "1d", None, END) for s in symbols}
closes = qd.closes_panel(frames)
ppy = infer_periods_per_year(closes.index, "stock", "1d")
closes.attrs.update(market="stock", periods_per_year=ppy)

cfg = BacktestConfig(fee_bps=1.0, slippage_bps=2.0, holding_cost_annual=0.01, holding_cost_side="short",
                     max_leverage=1.0, periods_per_year=ppy, market="stock")
strat = get_strategy("ts_momentum", lookback=252, target_vol=0.10, max_leverage=1.0, vol_window=30,
                     allow_short=False)
pr = run_portfolio(closes, [strat], cfg, allocation="inv_vol", rebalance="monthly", vol_window=60)
res1 = pr.result
res2 = run_backtest(closes, res1.targets, res1.config.scaled(2.0))

gross = res1.positions.abs().sum(axis=1)
start = gross[gross > 1e-12].index[0]


def evaluate(res, since):
    r = res.returns[res.returns.index >= since]
    pos = res.positions.loc[r.index]
    tr = res.trades[res.trades["entry_time"] >= since] if len(res.trades) else res.trades
    m = compute_metrics(r, ppy, pos, tr)
    sr = float(r.mean() / r.std(ddof=1))
    m["dsr_n1"] = deflated_sharpe_ratio(sr, 1, len(r), float(skew(r)), float(kurtosis(r, fisher=False)), 0.0)
    m.update(n_obs=len(r), start=str(r.index[0].date()), end=str(r.index[-1].date()),
             avg_gross_exposure=float(pos.abs().sum(axis=1).mean()),
             cost_drag_annual=float((res.trading_costs + res.holding_costs).loc[r.index].mean() * ppy))
    return m


out = {"eval_start": str(start.date()), "ppy": ppy,
       "first_dates": {s: str(closes[s].first_valid_index().date()) for s in symbols},
       "primary_1x": evaluate(res1, start), "primary_2x": evaluate(res2, start),
       "ref2008_1x": evaluate(res1, max(start, pd.Timestamp("2008-01-01", tz=start.tz))),
       "ref2008_2x": evaluate(res2, max(start, pd.Timestamp("2008-01-01", tz=start.tz))),
       "avg_share_top": pr.shares.loc[pr.shares.index >= start].mean().sort_values(ascending=False)
                          .head(21).round(4).to_dict()}
p1, p2 = out["primary_1x"], out["primary_2x"]
out["verdict"] = {"dsr": p1["dsr_n1"] > 0.95, "oos_sharpe_cost_2x": p2["sharpe"] > 0.5,
                  "oos_mdd": abs(p1["max_drawdown"]) < 0.40}
out["verdict"]["pass"] = all(out["verdict"].values())
print(json.dumps(out, indent=2, ensure_ascii=False, default=lambda v: None if pd.isna(v) else float(v)))
```

## 6. 한계 (사전 인지)

- 유니버스는 현재 시점 ETF라서 생존편향이 있다. 다만 상장 폐지된 대형 자산군 ETF는 드물다.
- yfinance 수정 종가는 다운로드 시점마다 배당 조정이 조금씩 달라질 수 있다.
- 슬리피지는 고정 bps 가정이다. 시장 충격은 모형화하지 않았다.
- 과거 성과 ≠ 미래 수익. 리서치용 백테스트이며 투자 권유가 아니다.
