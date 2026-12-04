# quant-lab

크립토(Binance)와 미국 주식(yfinance)을 대상으로 하는 **백테스트 & 전략 리서치** 프로젝트입니다.
주문 기능은 가상 자금을 사용하는 Alpaca 페이퍼 계정으로 제한됩니다.

> ⚠️ 과거 성과 ≠ 미래 수익. 백테스트 결과는 생존편향·과최적화·비용 가정에 크게 좌우됩니다.
> 이 저장소의 어떤 수치도 투자 권유가 아닙니다.

## 설치

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /  macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 이상을 권장합니다 (3.12에서 테스트됨).

## 페이퍼 트레이딩

> **인프라 테스트용, 검증된 전략 아님.** 주문은 Alpaca 페이퍼 계정의 가상 자금으로만 실행됩니다.

Alpaca **페이퍼** 키를 `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` 환경변수에 설정합니다.
주문 및 계좌 API 주소는 `https://paper-api.alpaca.markets`로 고정됩니다.
`.env`의 `APCA_API_BASE_URL`에 `/v2`를 붙이지 마세요.

현재 서버 구성과 업데이트 절차는 [배포 문서](docs/deploy.md)를 참고하세요.

```bash
python run.py live --strategy sma_cross --symbols SPY --dry-run
python run.py live --strategy sma_cross --symbols SPY
```

CLI는 한 번 실행한 뒤 종료합니다. 매일 실행하려면 저장소를 작업 디렉터리로 지정하고 태스크 스케줄러를
`America/New_York` 기준 17:00에 설정하세요. Alpaca 거래 달력으로 휴장일과 조기 마감을 처리합니다.
당일 일봉이 조회되지 않으면 주문을 보류하며, 같은 거래일에 다시 실행할 수 있습니다.

전략별 목표 비중을 계좌 순자산과 yfinance 일봉 종가를 기준으로 정수 주식 수로 환산합니다.
단일 종목 전략에 여러 종목을 지정하면 자본을 균등 배분합니다. 전용 페이퍼 계정에서 한 전략과 티커 묶음으로
운영하세요. 종목별 미체결 주문이 있으면 신규 주문을 보류합니다. 페이퍼 시장가는 이후 정규장에서 체결될 수 있습니다.

`live.db`에 신호와 주문, 이후 실행에서 확인한 개별 체결을 기록합니다. 장 마감 후 넣은 시장가 주문은 다음 거래일
시가 무렵 체결되므로 체결 비용을 두 부분으로 나눠 기록합니다 (모두 매수·매도 공통으로 양수 = 불리, 분모 = 신호일 종가).

| 컬럼 | 의미 |
|---|---|
| `slippage_bps` | 신호일 종가 대비 총 괴리 (밤사이 갭 포함). 기존 정의 그대로 |
| `reference_open` | 체결일의 실제(비수정) 시가. Alpaca 일봉(`adjustment=raw`) 우선, 실패 시 yfinance `auto_adjust=False` |
| `gap_bps` | 신호일 종가 → 체결일 시가 |
| `execution_slippage_bps` | 체결가 vs 체결일 시가 (실제 체결 비용) |

`slippage_bps = gap_bps + execution_slippage_bps`가 정확히 성립합니다. `reference_open`은 체결을 기록한 뒤
다음 실행에서 채우고, 아직 구할 수 없으면 NULL로 두었다가 그다음 실행에서 다시 시도합니다 (일일 요약의
`reference_open_missing`). 기존 `live.db`는 처음 열 때 컬럼이 자동으로 추가되며 기존 행은 그대로 유지됩니다.
일일 요약은 콘솔과 미국 동부 거래일 기준 `logs/live/YYYY-MM-DD.log`에만 남깁니다.
일일 손익은 계좌의 `equity - last_equity`입니다. `--dry-run`은 거래 달력과 시세로 신호만 계산해 저장합니다.

### 포트폴리오 설정 파일로 실행 (백테스트와 같은 설정)

```bash
python run.py portfolio --source yfinance --portfolio research/hypotheses/h1_etf_trend.yaml   # 백테스트
python run.py live --portfolio research/hypotheses/h1_etf_trend.yaml --dry-run                 # 오늘 마감 세션
python run.py live --portfolio research/hypotheses/h1_etf_trend.yaml --dry-run --as-of 2026-11-27
```

포트폴리오 YAML(형식은 `quant/portfolio_config.py` docstring)에 유니버스, 전략·파라미터, 배분(`allocation`),
리밸런싱 주기, 체결(`execution`), 비용을 적습니다. 백테스트와 live가 같은 함수(`portfolio_config.target_weights`)로
목표 비중을 계산하며, live는 신호 세션까지의 완료된 일봉으로 계산한 마지막 행을 씁니다. live 주문은 장 마감 후
넣어 다음 세션 시가에 체결되므로 YAML의 `execution`은 `next_open`이어야 합니다. `portfolio --portfolio`에
YAML이 정하는 값(`--strategies`, `--allocation`, 비용 등)을 다르게 주면 오류입니다. 기간(`--start/--end`)만 CLI로 정합니다.

- `--as-of YYYY-MM-DD`: 과거의 마감된 세션 기준으로 신호를 계산합니다. `--dry-run`에서만 허용합니다.
- `--fractional / --no-fractional`: 목표 비중을 주식 수로 바꿀 때 소수점 주식(소수 6자리, 롱만)을 씁니다.
  생략하면 YAML의 `live.fractional`(기본 false, 정수 주식)을 따릅니다. $1 미만 소수점 주문은 생략합니다.
- 배당: Alpaca 페이퍼 계좌는 현금 배당을 지급하지 않지만 백테스트는 배당 수정 종가를 씁니다. 그래서 주문 실행마다
  `position_snapshots`에 세션 마감 후 보유 수량을 저장하고, 최근 14일 안의 배당락일(yfinance)마다
  `expected_dividends`에 받았어야 할 배당(배당락 전 세션 스냅샷 + 그 사이 체결 수량 × 주당 배당)을 기록합니다.
  일일 요약의 `expected_dividends_total`과 `equity_with_dividends`(= equity + 누적 배당 예상분)를 백테스트와 비교하세요.

## 구조

```
quant/
  data.py          데이터 로더 (Binance 선물/현물·펀딩비, yfinance, CSV, 합성 데이터) + parquet 캐시
  engine.py        벡터화 백테스트 엔진 (shift(1) 체결, 수수료·슬리피지·보유비용, 거래 목록)  ⚠️ 공개 API
  metrics.py       성과 지표 (CAGR, Sharpe, Sortino, MDD, Calmar, 승률, PF ...)              ⚠️ 공개 API
  indicators.py    전략 공유 지표 (RSI, 상태기계)
  strategies/
    base.py        Strategy 인터페이스 + @register + 레지스트리                              ⚠️ 공개 API
    __init__.py    폴더 내 전략 모듈 자동 import (pkgutil)
    sma_cross.py, donchian.py, rsi_reversion.py, bollinger.py, ts_momentum.py, xsec_momentum.py
  research.py      그리드 서치, 워크포워드, 비용 민감도
  report.py        단일 HTML 리포트 (이미지 base64 내장)
research/universes/ 유니버스 YAML (crypto_major, us_etf, us_largecap)
scripts/
  fetch_universe.py  유니버스 YAML → parquet 캐시 수집 (OHLCV 1d/4h, 크립토 펀딩비)
  data_report.py     캐시 품질 요약 (기간·결측·이상치)
run.py             CLI (backtest / optimize / walkforward)
tests/             pytest (계약, 룩어헤드, 비용, 연율화, 공개 API, 실제 데이터[network])
data/              다운로드 캐시 (git 제외)
reports/           생성된 리포트
```

병렬 작업 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md), 변경 이력과 엔진 검증 결과는 [CHANGELOG.md](CHANGELOG.md) 참고.

## 사용법

```bash
# 1) 단일 백테스트: BTCUSDT 4시간봉, SMA 교차
python run.py backtest --source binance --symbol BTCUSDT --interval 4h --strategy sma_cross --param fast=20 --param slow=100 --fee-bps 4

# 2) 그리드 서치(인샘플): SPY 돈치안 돌파
python run.py optimize --source yfinance --symbol SPY --strategy donchian --grid entry=20,55,100 --grid exit=10,20

# 3) 워크포워드: SOLUSDT 시계열 모멘텀 (학습 730일 / 검증 180일)
python run.py walkforward --source binance --symbol SOLUSDT --strategy ts_momentum --train 730 --test 180

# 오프라인: 합성 데이터 / CSV
python run.py backtest --source synthetic --strategy bollinger --param period=20 --param k=2
python run.py backtest --source csv --csv-path my.csv --asset-class stock --strategy rsi_reversion

# 크로스섹션 모멘텀 (주식 전용, 다종목)
python run.py backtest --source yfinance --strategy xsec_momentum --symbols XLK,XLF,XLE,XLV,XLI,XLY,XLP,XLU,XLB --param top_n=3
```

리포트는 기본적으로 `reports/<명령>_<소스>_<심볼>_<간격>_<전략>.html`에 저장됩니다 (`--out`으로 변경).

### 데이터 로더 (Python)

```python
import quant.data as qd

# 여러 종목을 한 번에 종가 패널로 로드 (Binance 선물/현물, yfinance)
panel = qd.load_universe(["BTCUSDT", "ETHUSDT"], interval="4h", market="futures")

# Binance USDT-M 펀딩비 히스토리
funding = qd.load_binance_funding("BTCUSDT")

# 엔진에 펀딩비 시계열을 넘기면 각 정산 시각의 포지션 × 펀딩비가 반영된다 (롱 지불 / 숏 수취)
from quant.engine import run_backtest
res = run_backtest(prices, target, cfg, funding=funding["funding_rate"])
```

OHLCV 캐시는 `data/*.parquet`에 저장되며, 마지막 봉 이후분만 증분 갱신합니다.

### 유니버스 데이터 수집 (`research/universes/`)

`research/universes/*.yaml`에 종목 목록과 수집할 간격을 정의합니다.
`crypto_major`(Binance USDT-M 선물 10종, 1d·4h+펀딩비), `us_etf`(미국 ETF 10종+섹터 ETF 11종),
`us_largecap`(현재 대형주 30종)이 들어 있습니다. `us_largecap`은 **현재 구성종목 기준이라 생존편향이 있습니다**
(파일 상단 주석 참고).

```bash
# 전체 유니버스 수집 (기존 캐시는 증분 갱신)
python scripts/fetch_universe.py

# 특정 유니버스만, 캐시를 무시하고 전체 이력 다시 받기
python scripts/fetch_universe.py research/universes/crypto_major.yaml --refresh

# 다른 캐시 디렉터리에 받기
python scripts/fetch_universe.py --data-dir /tmp/quant-cache

# 수집한 캐시 품질 요약: 기간·결측·일간 ±50% 초과 이상치
python scripts/data_report.py
python scripts/data_report.py --threshold 0.3 --max-details 10
```

수집 결과는 기존 로더와 같은 `data/*.parquet` 캐시에 저장됩니다(심볼·데이터셋별 1파일).
네트워크가 필요한 테스트는 `tests/test_universe_fetch_network.py`에 `@pytest.mark.network`로 분리되어 있습니다.

### 주요 옵션

| 옵션 | 설명 |
|---|---|
| `--source` | `binance` / `yfinance` / `csv` / `synthetic` |
| `--binance-market` | `futures`(USDT-M, 기본) / `spot` |
| `--interval` | `1h`, `4h`, `1d`, `1w` … (yfinance는 4h 미지원) |
| `--start`, `--end` | 기간 필터 (UTC, end 미포함) |
| `--param k=v` | 전략 파라미터 (반복) |
| `--grid k=v1,v2` | 그리드 값 (optimize / walkforward) |
| `--constraint "fast < slow"` | 그리드 제약식 (생략 시 전략 기본 제약) |
| `--metric` | 파라미터 선택 기준 (기본 `sharpe`) |
| `--fee-bps`, `--slippage-bps` | 편도 수수료 / 슬리피지 |
| `--holding-cost`, `--holding-side` | 연율 보유비용(펀딩·대차)과 부과 방향(both/long/short) |
| `--funding auto` | Binance 선물이면 실제 펀딩비를 자동 로드해 반영 (backtest / optimize / walkforward). 고정 연율 보유비용 기본값(10%)은 이중 계상 방지를 위해 0이 됨 |
| `--leverage` | \|포지션\| 상한 (기본 1). `max_leverage` 파라미터가 있는 전략은 그 값 사용 |
| `--refresh` / `--no-cache` | 캐시 무시 재다운로드 / 캐시 미사용 |

### 기본 비용 가정 (CLI 인자로 변경 가능)

| 시장 | 수수료 | 슬리피지 | 보유비용 |
|---|---|---|---|
| Binance 선물 | 4 bps | 1 bps | 연 10% × \|포지션\| (평균 펀딩 근사, 롱·숏 모두 부과 — 보수적 가정) |
| Binance 현물 | 10 bps | 1 bps | 없음 |
| 미국 주식 | 1 bps | 1 bps | 숏 포지션에만 연 1% (대차비용) |

## 설계 원칙

### 룩어헤드 방지
- 전략은 바 t **종가까지**의 정보로 목표 포지션 `target[t]`를 낸다.
- 엔진이 `position = target.shift(1)` 처리 → 바 t 종가에 체결, **바 t+1 수익부터** 반영.
- `BacktestConfig(execution="next_open")` (CLI `--execution next_open`, 매트릭스 `execution: next_open`)이면
  바 t 종가 신호를 **바 t+1 시가**에 체결한다. 바 t+1 수익률 = (1 + 직전 비중 × 밤사이 갭) × (1 + 새 비중 × 장중 수익률) − 1,
  거래비용은 시가 체결 바에 부과. 시가가 필요하므로 OHLCV(또는 `run_backtest(opens=...)`, `run_portfolio(opens=...)`)가 없으면 오류.
  기본값은 `"close"`이며 기존 결과와 비트 단위로 같다.
- 전략 코드는 인과적 연산(rolling, ewm(adjust=False), 순차 상태기계)만 사용한다.
- `tests/test_strategies_contract.py`(모든 등록 전략에 자동 적용)와 `tests/test_lookahead.py`(엔진)가 다음을 검증한다:
  - 바 k 이후 가격을 (위/아래로) 바꿔도 바 k까지의 포지션·수익률·자산곡선이 동일
  - 데이터를 여러 지점에서 잘라도 그 지점까지의 신호가 동일
  - 엔진 단위: `target[t]` 변경은 `t+1` 이후 수익률에만 영향
  - 테스트 자체의 검출력 확인: `shift(-1)`·전체 표본 z-score를 쓰는 누수 전략을 검사가 잡아내는지 자동 테스트

### 비용
- 거래비용 = 회전율 `|Δposition|` × (수수료 + 슬리피지). 0→1→0 왕복은 정확히 2×(수수료+슬리피지) (테스트로 검증).
- 보유비용 = 연율 / 연간 바 수 × |포지션| (방향 선택 가능).
- 펀딩비 시계열(선택) = 정산 시각마다 position × 펀딩비 (롱 지불 / 숏 수취). 바 안의 정산은 합산하고,
  바 종가와 같은 시각의 정산은 그 바에서 청산되는 포지션이 낸다 (같은 종가에 진입한 포지션은 내지 않음). `holding_costs`에 포함된다.

### 연율화
- 크립토 365일(24/7): 1h=8760, 4h=2190, 1d=365. 주식 일봉 252.
- 주식 장중은 252 × 실제 거래일당 바 수 (yfinance 1h는 하루 7개 → 1764). 바 간격/인덱스에서 자동 계산.

### 단순화 가정 (결과 해석 시 유의)
- 체결가 = 신호 바 종가(`execution="next_open"`이면 다음 바 시가) + 슬리피지. 시장 충격, 부분 체결, 호가 공백, 강제청산, 세금은 미반영.
- 목표 비중이 그대로면 거래가 없다고 본다 (가격 변동에 따른 비중 드리프트 재조정 비용 무시).
  레버리지 >1 또는 다종목 동일비중 전략에서는 이 가정이 성과를 약간 낙관적으로 만든다.
- Buy & Hold는 비용 없이 첫 바 종가 진입. 다종목은 가용 종목 동일비중(매 바 리밸런싱).
- 거래별 수익률은 포지션 크기와 무관한 '단위 노출' 기준 (진입·청산 비용 포함).
- Binance 선물 데이터는 상장 이후만 존재 (BTCUSDT 선물 2019-09~). 현물이 더 길다(`--binance-market spot`).
- 크로스섹션 모멘텀의 종목 리스트를 *현재 살아있는* 종목으로 고르면 생존편향이 생긴다.

## 전략

| 이름 | 파라미터 (기본값) | 설명 |
|---|---|---|
| `sma_cross` | fast=20, slow=100, allow_short=False | 단기 SMA > 장기 SMA면 롱 |
| `donchian` | entry=55, exit=20, allow_short=False | 직전 entry일 고가 돌파 진입, 직전 exit일 저가 이탈 청산 (터틀) |
| `rsi_reversion` | period=14, lower=30, upper=70, exit_level=50 | RSI 과매도 진입, 중립 복귀 청산 |
| `bollinger` | period=20, k=2.0 | 하단 밴드 이탈 진입, 중심선 회복 청산 |
| `ts_momentum` | lookback=90, target_vol=0.4, max_leverage=2.0, vol_window=30 | 시계열 모멘텀 방향 × 변동성 타기팅 크기 |
| `xsec_momentum` | lookback=252, skip=21, top_n=3 | (주식 전용) 매월 첫 거래일 모멘텀 상위 N 동일비중 |

### 새 전략 추가

`quant/strategies/<name>.py` **파일 하나만** 추가하면 된다. `__init__.py`가 자동으로 import 하므로 다른 파일은 수정하지 않는다.

```python
from __future__ import annotations

import pandas as pd

from .base import Strategy, register


@register
class MyStrategy(Strategy):
    name = "my_strategy"
    default_params = {"window": 20}
    param_grid = {"window": [10, 20, 50]}        # 선택: optimize/walkforward 기본 그리드
    param_constraint = None                      # 선택: 예 "fast < slow"

    @property
    def warmup_bars(self) -> int:                # 처음 몇 바는 이력 부족으로 0
        return int(self.p("window")) - 1

    def generate(self, df: pd.DataFrame) -> pd.Series:
        # 바 t 종가까지의 정보만 사용! shift(1)은 엔진이 한다.
        ma = df["close"].rolling(int(self.p("window"))).mean()
        return (df["close"] > ma).astype(float).where(ma.notna(), 0.0)
```

추가 즉시 CLI `--strategy my_strategy`에서 쓸 수 있고, `tests/test_strategies_contract.py`가 자동으로
인덱스·NaN·값 범위·워밍업·룩어헤드(랜덤 미래 가격 교란/절단)·엔진 실행을 검사한다. 자세한 계약은 `quant/strategies/base.py`.

## 리서치 도구

- **그리드 서치** (`optimize`): 조합별 지표 표, 제약식 지원. 결과는 *인샘플*이라 낙관적이다.
- **워크포워드** (`walkforward`): 롤링 학습/검증 창. 학습 구간에서 최고 파라미터 선택 → 검증 구간에만 적용 →
  OOS 구간을 이어붙여 평가. 검증 구간 지표 워밍업에는 그 이전 데이터를 사용한다(미래 데이터 아님).
- **과최적화 점검**: 파라미터 히트맵, 창별 IS vs OOS Sharpe 비교, 수수료+슬리피지 2배·3배 민감도.

## 리포트

단일 HTML 파일(외부 의존 없음): 로그 자산곡선 vs B&H, 드로다운, 포지션, 월별 수익률 히트맵,
지표 비교표, 거래 목록, (optimize) 그리드 히트맵, (walkforward) IS vs OOS 차트, 비용 민감도.

### 예시 리포트 (reports/)

조정하지 않은 교과서적 기본 파라미터로 생성한 예시입니다. 최적화하지 않았으며, 특정 전략의 우월성을 보여주려는 것이 아닙니다.
수치는 생성 시점(2026-11-28) 데이터 기준이며 재실행 시 달라질 수 있습니다.

- `reports/backtest_binance_BTCUSDT_1d_sma_cross.html` — BTCUSDT 선물 일봉, SMA 20/100, 2019-09 ~ 2026-11
- `reports/backtest_yfinance_SPY_1d_donchian.html` — SPY 일봉(배당 수정), 돈치안 55/20, 1993-01 ~ 2026-11

| | BTCUSDT SMA 20/100 | BTC B&H | SPY 돈치안 55/20 | SPY B&H |
|---|---|---|---|---|
| CAGR | 16.7% | 27.5% | 2.4% | 10.6% |
| 연변동성 | 44.0% | 60.0% | 9.0% | 18.6% |
| Sharpe | 0.58 | 0.71 | 0.31 | 0.64 |
| MDD | -57.7% | -76.7% | -37.4% | -55.2% |
| 노출도 | 55% | 100% | 49% | 100% |
| 거래 수 | 14 | 1 | 84 | 1 |

두 예시 모두 비용 차감 후 Sharpe·CAGR이 Buy & Hold보다 낮았고, 대신 노출도·변동성·MDD가 작았습니다.

## 테스트 / 린트

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q                    # 전체 (실제 데이터 검증 포함, 네트워크 또는 data/ 캐시 필요)
python -m pytest -q -m "not network"   # CI와 동일: 합성 데이터만, 오프라인
```

네트워크가 필요한 테스트는 `@pytest.mark.network`로 표시되어 있고, 다운로드가 안 되면 skip 된다.
CI(`.github/workflows/ci.yml`)는 Python 3.11/3.12에서 ruff와 `pytest -m "not network"`를 실행한다.
