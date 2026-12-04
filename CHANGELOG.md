# CHANGELOG

## Unreleased

### 버그 수정: `run_portfolio(execution="next_open")`이 목표 비중(배분)까지 바꾸던 문제
- 증상: `live --portfolio research/hypotheses/h1_etf_trend.yaml`의 2026-12-03 목표 비중 합계가 4.91%로,
  h1_etf_trend.md §5 경로(29.95%)와 달랐다. 이중 스케일링이 아니라 `quant/portfolio.py`의 `run_portfolio`가
  next_open이면 inv_vol/risk_parity의 σ·공분산과 sleeve 드리프트를 *시가 체결 기준* sleeve 수익률로 계산한 것이 원인이다.
  최근 청산한 sleeve는 추정 창에 밤사이 갭 수익률 몇 개만 남아 σ≈0 → 1/σ 배분이 신호 0인 sleeve(IEF 83%)로 쏠려
  자본이 현금으로 남았다. YAML 경로뿐 아니라 `run.py portfolio --strategies ... --execution next_open`도 같은 문제였다.
- 수정(`quant/portfolio.py`): 배분용 sleeve 수익률(σ·공분산, 드리프트, 리밸런싱 비중)은 execution과 무관하게 항상
  종가 체결 기준으로 계산하고, execution/opens는 최종 합산 목표 비중을 `run_backtest`로 평가할 때만 쓴다.
  → next_open의 `targets`/`shares`/`sleeve_returns`/`rebalance_dates`는 같은 입력의 close 결과와 같다.
  **execution="close" 결과는 비트 단위로 동일** (배분 3종 × 리밸런싱 3종 × 전략 조합 2종 = 18개 조합 확인).
  `portfolio_fee_sensitivity(opens=)`는 그대로이며 next_open 결과와 일치한다. 내부 함수 `_sleeve_gross_returns`의
  `opens` 인자는 제거(비공개).
- `quant/portfolio_config.py`는 다시 `run_portfolio`를 그대로 호출한다 (`target_weights` 결과는 동일).
- 실데이터 H1 2026-12-03 총노출: §5 / live / CLI next_open 모두 29.953% (수정 전 next_open 4.910%).
- 회귀 테스트: `tests/test_portfolio_next_open_allocation.py`(직접 run_portfolio next_open, 청산 직후 flat sleeve,
  inv_vol·risk_parity, fee sensitivity 일관성), `tests/test_live_allocation_rule.py`(§5 규칙 일치, 실데이터 network).
  둘 다 main 코드에서 실패함을 확인. `tests/test_live_portfolio.py`의 일치 테스트는 기준값을 §5 경로로 바로잡았다.

### 라이브 러너: 포트폴리오 설정 파일 실행 (`live --portfolio`)
- 새 모듈 `quant/portfolio_config.py`: 포트폴리오 YAML 로더(`load_portfolio_spec`, 모르는 키·잘못된 값은 `ValueError`)와
  백테스트·라이브 공용 목표 비중 계산(`target_weights` = `run_portfolio(...).result.targets`, next_open이면 시가 패널 포함).
- `research/hypotheses/h1_etf_trend.yaml`: H1 §3 고정 설정(us_etf 21종, ts_momentum 252/0.10/1.0/30, inv_vol·monthly·창 60,
  비용 1배)을 옮겼다. 체결은 라이브와 맞춰 `next_open` (사전 등록 평가는 close였으므로 h1_result.md의 판정과는 별개).
- `run.py live --portfolio FILE`: 백테스트 목표 비중의 마지막 행으로 주문 (`quant.live.runner.run_portfolio_session`).
  YAML `execution`이 `next_open`이 아니면 거부. `--as-of YYYY-MM-DD`(dry-run 전용, 과거 마감 세션),
  `--fractional/--no-fractional`(기본 YAML `live.fractional`, `--strategy` 모드는 정수 주식) 추가.
- `run.py portfolio --portfolio FILE`: 같은 YAML로 백테스트. YAML이 정하는 값을 CLI로 다르게 주면 오류.
  이를 위해 portfolio의 `--allocation/--rebalance/--vol-window/--execution` 파서 기본값이 None이 되고
  실행 시 기존 기본값(equal/monthly/60/close)으로 채운다 (동작 동일).
- `live.db`: `position_snapshots`(세션별 보유 수량), `expected_dividends`(배당락일별 받았어야 할 배당) 테이블 추가.
  페이퍼 계좌는 배당을 지급하지 않으므로 백테스트(배당 수정 종가)와 비교용으로만 기록한다. 기존 DB에는 처음 열 때 생성.
- `--strategy` 모드도 주문 실행 시 `position_snapshots`를 기록한다 (주문 동작은 그대로).
- 테스트: `tests/test_live_portfolio.py` (같은 날짜의 백테스트 목표 비중 = live 목표 비중, as-of 규칙, 소수점 주식,
  배당 예상분, CLI).

### ⚠️ 공개 API 변경 (리뷰 필수): 백테스트 체결 시점 옵션 `execution`
- **`BacktestConfig.execution: "close" | "next_open"`** 필드 추가 (마지막 필드, 기본 `"close"`). 잘못된 값은 `ValueError`.
  `engine.EXECUTIONS = ("close", "next_open")`를 `__all__`에 추가.
  - `"close"`(기본): 기존과 동일 — 바 t 종가 신호를 바 t 종가에 체결. **기존 결과와 비트 단위로 같다**
    (`tests/test_engine_next_open.py::test_close_execution_default_is_bit_identical`).
  - `"next_open"`: 바 t 종가 신호 → 바 t+1 시가 체결. 직전 비중이 close[t]→open[t+1], 새 비중이 open[t+1]→close[t+1]
    구간을 받고 두 구간을 복리로 합친다. 수수료·슬리피지는 시가 체결 바에 회전율 기준으로 부과, 보유비용·펀딩비는 기존 방식 그대로.
    거래 목록(trades)은 시가 진입·시가 청산 기준 (entry_time = 첫 보유 바, exit_time = 청산 시가 바).
- **`run_backtest(..., opens=None)`** 키워드 추가: 종가 Series/패널에 next_open을 쓸 때 같은 모양의 시가. OHLCV 입력은 open 열을 쓴다.
  시가가 없는 입력(종가 Series/패널)에 next_open을 주면 `ValueError`. execution="close"에서는 무시.
- `BacktestConfig.scaled()`가 `execution`을 포함한 나머지 필드를 유지하도록 `dataclasses.replace`로 바뀌었다 (값은 동일).
- 전달: `research.run_strategy`/`walk_forward`/`fee_sensitivity`/`oos_fee_sensitivity`는 next_open이면 OHLCV를 엔진에 넘긴다
  (`research.engine_prices`). `run_portfolio(..., opens=)`, `portfolio_fee_sensitivity(..., opens=)` 추가.
  CLI `--execution {close,next_open}` (backtest/optimize/walkforward/portfolio, 기본 close; ml은 미지원),
  리서치 매트릭스 최상위 키 `execution` (기본 close, 생략 시 설정 지문 불변). next_open 실행은 `results.db` source에 `+next_open`.
- 기존 연구 결과(`research/hypotheses/h1_result.md`)는 다시 돌리지 않았다. next_open 평가는 새 가설로 사전 등록 후 진행한다.
- 테스트: `tests/test_engine_next_open.py`(손계산: 진입·부분 축소·전량 청산·리밸런싱·비용 시점, 복리 결합, 기본값 동일성,
  research/portfolio/CLI/matrix 전달), `tests/test_lookahead_next_open.py`(next_open 룩어헤드), `tests/test_public_api.py` 갱신.

### 라이브 저널: 체결 비용을 밤사이 갭과 실제 체결 슬리피지로 분리
- `fills`에 `reference_open`(체결일의 실제 비수정 시가), `gap_bps`(신호 종가 → 체결일 시가),
  `execution_slippage_bps`(체결가 vs 체결일 시가) 컬럼 추가. 매수·매도 모두 양수 = 불리, 분모는 신호 종가로 통일해
  `slippage_bps = gap_bps + execution_slippage_bps`가 정확히 성립한다. 기존 `slippage`/`slippage_bps`는 "신호 종가 대비 총 괴리"로
  이름·값 그대로 (정의를 `quant/live/journal.py` docstring에 명시).
- `reference_open`은 다음 실행의 `_sync_pending`에서 채운다: Alpaca 시세 API 일봉(`adjustment=raw`, 읽기 전용) 우선,
  실패 시 yfinance `auto_adjust=False`. 못 구하면 NULL로 두고 다음 실행에서 재시도 (일일 요약 `reference_open_missing`).
  주문은 여전히 고정된 페이퍼 엔드포인트로만 나간다 (`broker.py` 변경 없음).
- **마이그레이션**: 기존 `live.db`를 열면 없는 컬럼만 `ALTER TABLE ADD COLUMN`으로 추가하고 기존 행은 보존한다.
- 테스트: `tests/test_live_fill_costs.py`.

- **페이퍼 트레이딩 인프라 추가** (`python run.py live`): 미국 주식 전략을 장 마감 후 평가하고
  Alpaca 페이퍼 계정으로만 주문한다. `live.db`에 신호·주문·개별 체결과 슬리피지를 기록하며,
  일일 요약은 콘솔과 `logs/live/`에 남긴다. `--dry-run`은 신호만 저장한다.

- **리서치 리포트 추가** (`quant/research/report.py`,
  `python run.py research-report --run-id <id> [--cost2x-run-id <id>] --criteria research/criteria.yaml`):
  매트릭스 run의 `matrix.parquet`와 조합별 OOS 순수익률로 단일 HTML(`reports/research/<run_id>.html`, 이미지 base64 내장)을 만든다.
  - 리더보드: OOS Sharpe(+블록 부트스트랩 95% CI, 연율화), DSR(`n_trials` = run에서 시도한 전체 조합 수, 실패 조합 포함),
    OOS CAGR/MDD/거래 수. 전략별 PBO(같은 전략의 종목·봉간격 조합 OOS 수익률 행렬에 CSCV).
  - 전략 × 종목 OOS Sharpe 히트맵, IS vs OOS Sharpe 산점도, 비용 1배/2배 run 비교(비용 비율 불일치 경고).
  - 선정 기준 YAML로 조합별 통과/탈락과 탈락 사유 표시. 계산할 수 없는 기준(예: 비용 2배 run 없음, 조합별 비용 비율이 기준 `cost_multiplier`와 다름)은 탈락 처리.
    예시 기준 파일: `tests/fixtures/criteria.yaml`.
- `quant.research.robustness`에 DSR, CSCV 기반 PBO, Sharpe 신뢰구간, 거래 순서 셔플, 국면별 성과 지표를 추가했다.
  `quant.research`를 패키지로 전환했으며 기존 리서치 함수는 같은 경로에서 import할 수 있다.
- **리서치 매트릭스 실행기 추가** (`quant/research/matrix.py`, `python run.py research --config research/configs/example.yaml`):
  YAML 설정(유니버스 파일, 전략·param_grid, interval 목록, train/test 일수, 비용)으로 전략 × 종목 × 봉간격 전체 조합에
  워크포워드(sharpe 기준 파라미터 선택)를 `multiprocessing`(spawn)으로 병렬 실행한다. 실패한 조합은 건너뛰고 `errors.json`에 기록.
  - 결과: `research/results/<run_id>/matrix.parquet` (고정 스키마 `MATRIX_COLUMNS`), 조합별 OOS 순수익률 parquet, 설정 사본.
    각 성공 조합은 `results.db`에 `walkforward` 행으로 기록(`params.matrix_run_id`).
  - 비용(fee/slippage/holding)은 설정에 명시해야 하며, 0비용은 `allow_zero_cost: true` 없이는 거부한다.
- 의존성 `pyyaml>=6.0` 추가, `research/results/`는 `.gitignore` 대상.

### 리서치 기준선: 채택 기준 사전 등록 · 매트릭스 펀딩비 · 유니버스별 설정
- **`research/criteria.yaml`** (결과 확인 전 단독 커밋): DSR > 0.95, 전략별 PBO < 0.3, 비용 2배 OOS Sharpe > 0.5,
  OOS 거래 수 ≥ 30, 유니버스 종목 30% 이상에서 OOS Sharpe > 0, OOS MDD < 40%.
  **이후 기준을 바꾸려면 이 CHANGELOG에 변경 내용과 사유를 기록해야 한다.**
- **리서치 매트릭스 `funding: auto`** (`quant/research/matrix.py`, 기본 `off`): Binance 선물 설정에서 종목별 실제 펀딩비를
  메인 프로세스에서 (종목, 간격)당 한 번 로드해 `walk_forward(..., funding=)`로 엔진에 넘긴다 (학습 구간 그리드 서치와 OOS 모두).
  - Binance 선물이 아닌 소스에 `funding: auto`를 주면 설정 오류. 펀딩비 로드 실패/구간 내 펀딩비 없음은 해당 (종목, 간격) 조합 전체의
    `data` 단계 실패로 `errors.json`에 기록. `results.db`의 source에 `+funding` 표시. `matrix.parquet` 스키마는 변경 없음.
  - 고정 연율 보유비용(`costs.holding_cost_annual`)은 별도로 함께 부과되므로 펀딩비를 쓰는 설정은 0으로 둔다.
- **`research/configs/`**: `crypto_1d`, `crypto_4h`, `us_etf_1d`, `us_largecap_1d`, `ml_core_crypto`, `ml_core_etf` 및 각 `_2x`(수수료·슬리피지 2배).
  ml_lgbm은 계산비용 때문에 `ml_core_*`(BTC, ETH / SPY, QQQ, 1d)에만. 매트릭스 설정 하나는 데이터 소스·비용이 하나라 크립토/ETF로 나눴다.
  다종목 전략(dual_momentum, xsec_momentum)은 종목별 매트릭스가 지원하지 않아 제외.
- **`scripts/summarize_matrix.py`**: `research/results/<run_id>/` → `research/summary/<run_id>.csv` (커밋용 요약, 실패 조합 포함).
  실행 로그는 `research/logs/`에 커밋한다.
- 테스트: `tests/test_research_matrix_funding.py`, `tests/test_research_configs.py`, `tests/test_summarize_matrix.py`.

### 리서치 매트릭스: --jobs · 이어하기 · 데이터 1회 로드 · 진행 로그
- **`--jobs N`** (`python run.py research ... --jobs 4` 또는 `python -m quant.research.matrix --config ... --jobs 4`):
  병렬 프로세스 수. **기본값이 CPU 코어 수 → CPU 코어 수 - 2(최소 1)로 바뀌었다** (`default_jobs()`). 우선순위: `--jobs` → 설정의 `workers` → 기본값.
  기존 `--workers`는 같은 옵션의 별칭으로 계속 동작. `run_matrix(..., jobs=)` 키워드 추가 (`workers=`도 유지).
- **이어하기 (CLI 기본 동작)**: 조합이 끝날 때마다 `combos/<idx>_….json`(원자적 쓰기)과 `status.json`을 남긴다. 같은 설정으로 다시 실행하면
  같은 이름·같은 `config.yaml`(workers 제외)의 미완료 run을 찾아 완료 조합은 건너뛰고 나머지만 실행한 뒤 `matrix.parquet`/`errors.json`을 다시 만든다.
  `--resume RUN_ID`로 지정, `--fresh`로 새 run 강제. 설정이 다른 run은 이어하지 않는다 (지정 시 설정 오류).
  walkforward 단계 실패는 완료로 기록(재실행해도 같음), data/worker 단계 실패는 남아 있으면 `status=incomplete`로 두고 다음 실행 때 재시도.
  조합 실행 중 `MemoryError`·`OSError`(메모리/디스크 부족, 파일 잠금 등)는 `stage=resource`로 기록해 walkforward 실패로 영구 기록하지 않고 같은 방식으로 재시도한다.
  `run_matrix()`의 기본값은 `resume=None`(항상 새 run)으로 기존 API 동작 유지.
  - `results.db` 기록이 실행 끝 일괄 → **조합 완료 시점**으로 바뀌었다 (이어하기 때 중복 기록 없음).
- **데이터 1회 로드**: (종목, 간격) 데이터와 펀딩비를 메인 프로세스에서 한 번만 로드하고(이어하기 땐 남은 조합의 것만),
  워커에는 프로세스 풀 initializer로 **워커당 한 번만** 전달한다. 이전에는 조합(task)마다 DataFrame을 직렬화해 보냈다.
- **진행 로그**: 조합마다 `[진행] 완료/전체 (%) · ok|실패 전략 · 종목 · 간격 · 경과 · 남은 시간 약 …`을 출력하고(즉시 flush),
  run 디렉터리의 `run.log`에 시각과 함께 덧붙인다.
- 결과(`matrix.parquet` 스키마·값)는 변경 없음. 테스트: `tests/test_research_matrix_resume.py`
  (중단 후 이어하기 = 중단 없는 실행과 동일, 순차/병렬, 설정 불일치 거부, 재시도 규칙, 데이터 1회 로드, 진행 로그, CLI).

### 엔진: 펀딩비 시계열 반영 (공개 API 변경 — 리뷰 필수)
- **`run_backtest(prices, target, config=None, funding=None)`**: `funding: pd.Series | None` 인자 추가.
  `data.load_binance_funding(...)["funding_rate"]` 형식(정산 시각 인덱스, 값 = 정산당 펀딩비)을 받는다.
  - 각 정산 시각에 보유 중인 `position × funding_rate`를 부과한다. **롱은 양의 펀딩비를 지불, 숏은 수취** (음의 펀딩비는 반대).
  - 봉 간격(1d/4h/1h …)과 무관하게 한 바의 수익률 구간 `(close[t-1], close[t]]` 안의 정산 시각들을 합산한다.
    **경계**: 바 종가와 같은 시각의 정산은 그 바에서 청산되는 포지션이 내고, 같은 종가에 진입한 포지션은 내지 않는다.
  - 결과는 `BacktestResult.holding_costs`에 합산된다 (필드 변경 없음; 숏이 펀딩을 받으면 음수). 고정 연율 보유비용과 함께 주면 둘 다 부과된다.
  - 룩어헤드 없음: 바 t의 펀딩 비용은 `position[t]`(= `target[t-1]`)와 바 t 구간의 정산만 사용하고, 펀딩비는 신호에 쓰이지 않는다.
  - **`funding=None`이면 기존 결과와 완전히 동일** (기존 테스트 전부 변경 없이 통과). 단일 종목 전용 (다종목 패널은 `ValueError`).
  - 펀딩 데이터가 보유 구간을 덮지 않으면 `UserWarning` (해당 바는 펀딩 0으로 계산됨).
  - 단순화: 부과액은 자본 대비 포지션 비중 × 펀딩비 (정산 시점 마크가격 기준 명목가치 변동은 무시).
- **`extract_trades(..., funding_rate=None)`**: 선택 인자 추가. 트레이드 수익률(승률·평균 트레이드 수익 등)에도 펀딩비가 반영된다.
- `research.run_strategy` / `grid_search` / `fee_sensitivity` / `walk_forward`에 선택 인자 `funding` 추가, `WalkForwardResult.funding`(기본 None) 추가
  (OOS 비용 민감도 재평가에 사용). 기존 호출은 영향 없음.
- **CLI `--funding auto`** (`backtest` / `optimize` / `walkforward`): Binance 선물이면 데이터 구간의 펀딩비를 자동 로드해 반영한다.
  - 실제 펀딩비를 쓰므로 선물 기본 보유비용(연 10%, 펀딩 근사)은 **이중 계상 방지를 위해 0**이 된다. `--holding-cost`를 명시하면 추가로 부과된다.
  - 선물이 아닌 소스(현물/주식/csv/synthetic)에서는 경고 후 펀딩비 없이 실행한다. `ml` / `portfolio`에는 옵션이 없다.
  - 리포트 설정 표에 펀딩 가정을 표시하고, 실행 이력(`results.db`)의 `source`에 `+funding`을 붙인다 (예: `binance-futures+funding`).
  - 비교 기준 Buy & Hold는 기존대로 비용(펀딩 포함) 없음.
- `tests/test_engine_funding.py` 추가 (손계산 합계, 롱/숏 부호, 정산 시각 경계, 봉 간격 무관성, 룩어헤드, `funding=None` 동일성, CLI).
  `tests/test_public_api.py`는 `run_backtest` / `extract_trades` 새 인자를 반영해 갱신.

### 유니버스 정의와 캐시 수집 도구

- **유니버스 YAML** (`research/universes/`): `crypto_major`(Binance USDT-M 선물 메이저 10종, 1d·4h+펀딩비),
  `us_etf`(미국 광범위·자산군 ETF 10종 + GICS 섹터 ETF 11종), `us_largecap`(현재 대형주 30종).
  `us_largecap`은 현재 구성종목 기준이라 생존편향이 있음을 파일 상단 주석과 `survivorship_bias: true`로 명시했다.
  `scripts/universes.py`가 YAML 스키마를 검증하고 수집 작업(job)을 만든다 (네트워크 없음).
- **`scripts/fetch_universe.py`**: 유니버스 YAML을 받아 기존 로더(`quant.data`)로 1d, 크립토 4h OHLCV와
  크립토 USDT-M 펀딩비를 `data/*.parquet` 캐시에 채운다. 작업별 진행률을 표시하고, 실패는 모아서 마지막에
  `심볼 간격: 오류` 목록으로 출력한다(실패해도 나머지는 계속). `--refresh`, `--data-dir`, `--no-progress` 지원.
  - 로더가 네트워크 실패 후 오래된 캐시를 반환하며 `[data] ... 캐시 사용` 경고를 출력하는 경우를
    **실패**로 처리한다(exit code 1, 실패 목록 포함). `quant/data.py`의 폴백 동작은 그대로 둔다.
- **`scripts/data_report.py`**: `data/*.parquet`를 스캔해 종목·데이터셋별 기간, NaN, 크립토 고정 간격 대비
  빠진 봉 수, 일간 종가 수익률 ±50% 초과 이상치(4h는 일별 마지막 종가로 리샘플)를 표로 출력한다.
  읽기 실패 파일은 별도로 모아 보고한다.
- `quant/` 코드는 수정하지 않았다.
- 테스트: 유니버스 스키마/내용, 작업 생성/중복 제거, 수집 성공·부분 실패·CLI, 리포트 통계·표·실패 처리.
  실제 네트워크 경로는 `tests/test_universe_fetch_network.py` (`@pytest.mark.network`, CI 제외).

## 0.4.0 — 1단계: 전략·데이터·포트폴리오·ML 확장 (2026-11-28)

(버전 0.3.0은 별도로 배포하지 않았고, 0.2.0 이후의 1단계 작업 전체가 0.4.0에 포함된다.)

- **전략 5종 추가**: `macd`, `adx_sma`, `keltner`, `stochastic`, `dual_momentum` (각각 `quant/strategies/<name>.py`, 전용 테스트 포함).
- **공유 지표 정리** (`quant/indicators.py`): 전략 파일에 중복돼 있던 Wilder ATR(`keltner`), ADX(`adx_sma`), 스토캐스틱(`stochastic`)을
  `atr` / `adx` / `stochastic`(+ `true_range`)으로 옮겼다. **동작 변경 없음** — 이동 전 구현을 기준으로 한 비트 단위 동치 테스트
  (`tests/test_indicators_shared.py`)와 전략 계약 테스트 통과. ADX는 내부에서 공유 `atr`를 재사용한다 (계산식 동일).
- **실데이터 스모크 실행** (BTCUSDT 1d Binance 선물 / SPY 1d yfinance, 기본 비용: 크립토 4bps+1bps·보유비용 연 10%, 주식 1bps+1bps·보유비용 연 1%(숏만)):
  `backtest`(sma_cross)·`ml`(ml_lgbm)·`portfolio`(sma_cross+ts_momentum+donchian, risk_parity/monthly) 각각 리포트 생성 성공.
  `backtest`/`ml`은 `results.db` history에 기록됨을 확인. **`portfolio`는 아직 history에 기록되지 않는다** (`tracking.RUN_COMMANDS`에 없음, 후속 작업 필요).
- **CONTRIBUTING.md**: 작업 종료 시 테스트 확인 → 커밋 → 푸시 → PR까지 진행, `pyproject.toml` 버전은 릴리스 작업이 아닌 한 수정하지 않는다는 규칙 추가.
- **포트폴리오 백테스트 추가** (`quant/portfolio.py`, `python run.py portfolio`): 종가 패널 × 여러 전략을 균등/역변동성/리스크 패리티 배분과 일/주/월 리밸런싱으로 합쳐 엔진(비용 반영)에서 실행. high/low가 필요한 전략(donchian)은 종가 채널 변형으로 실행되며 경고/리포트에 표시.
- **데이터 계층 개선** (`quant/data.py`): parquet 캐시(증분 갱신), `load_universe`, Binance 펀딩비 로더 추가.

### 데이터 (`quant/data.py`)
- **캐시 포맷 CSV → parquet**: `data/*.parquet`에 저장하며 `pyarrow`를 사용한다. 기존 로더 공개 시그니처는 그대로 유지.
  - `load_binance`는 캐시의 마지막 봉 + 1바부터만 요청하는 증분 갱신을 유지하고, 미마감 봉은 계속 제외한다.
  - `load_yfinance`도 parquet 캐시를 사용한다.
- **`load_universe(symbols, ...)` 추가**: 여러 심볼을 한 번에 로드해 종가 패널(컬럼=심볼)로 반환.
  - `market="futures"|"spot"` → Binance, `market="stock"` → yfinance. 심볼 정규화·중복 제거, 상장 전 구간 NaN 유지.
- **Binance 펀딩비 로더 추가**: `fetch_binance_funding` / `load_binance_funding` (`fapi/v1/fundingRate`).
  - 정산 시각 UTC 인덱스, `funding_rate`(0.0001 = 0.01%), `mark_price`(있을 때) 컬럼. `start`가 없으면 가장 이른 시점부터 전체 이력을 페이지네이션한다.
  - 로더와 테스트만 추가했고 엔진/성과 계산에는 연동하지 않았다.

### 테스트 / 문서
- `tests/test_data_cache.py`: parquet 왕복, yfinance 캐시, Binance 증분 요청 시작점, 미마감 봉 제외.
- `tests/test_data_universe.py`: Binance/yfinance 유니버스 패널, 입력 검증, 캐시 파일 생성.
- `tests/test_funding.py`: 정규화·중복 제거, 순방향 페이지네이션, 증분 캐시, 기간 필터 (`network` 마커 1건).
- `requirements.txt`에 `pyarrow>=14.0` 추가, README 캐시/로더 설명 갱신.

### 추가
- **실행 이력 저장 (`quant/tracking.py`)**: `backtest` / `optimize` / `walkforward` 실행마다
  전략·파라미터·데이터 소스·종목·구간·비용 가정(수수료/슬리피지/보유비용)·주요 지표·리포트 경로를
  `results.db`(SQLite, 저장소 루트, `.gitignore` 대상)에 한 행씩 기록. 경로는 `QUANT_RESULTS_DB` 환경변수로 바꿀 수 있다.
  - optimize는 선택된 파라미터의 **인샘플** 지표, walkforward는 **OOS** 지표가 저장된다 (`command` 컬럼으로 구분).
- **`python run.py history --top N --sort KEY [--command backtest,walkforward]`**: 저장된 이력을 KEY 내림차순으로 상위 N건 출력
  (KEY: total_return, cagr, annual_vol, sharpe, sortino, max_drawdown, calmar, exposure, n_trades, created_at).
  - 기본 조회는 인샘플 optimize 행을 제외합니다 (`--command`에 optimize를 명시하면 포함되고 경고가 출력됨).
  - `basis` 컬럼으로 고정(전체기간)/IS/OOS를 구분합니다.
- 테스트: `tests/test_tracking.py` (임시 DB 사용).

### ML 전략 (LightGBM)
- `quant/ml/` 패키지
  - `features.py`: 수익률(1/5/20/60), 변동성(20/60, 비율), RSI(14), 이동평균 괴리, 고저 범위, 거래량 z-score 등 13개 인과적 피처
    (trailing window만 사용, 전체 표본 정규화 없음)
  - `labels.py`: N봉 뒤 방향 라벨, 트리플 배리어 라벨 (각 라벨의 확정 위치 `end_pos` 포함)
  - `cv.py`: purge + embargo 워크포워드 분할 (학습 라벨 확정 위치 < 검증 시작 − embargo, 데이터 시작에 고정된 격자)
  - `model.py`: LightGBM 네이티브 학습/예측 (단일 스레드·deterministic), fold 루프. 전체 기간 모델 저장 API 없음
    - 과최적화 억제 기본값: num_leaves 15, min_child_samples 50, learning_rate 0.05, feature_fraction 0.8,
      bagging_fraction 0.8 (bagging_freq 1), n_estimators 500(상한)
    - 각 학습 창 안의 시간순 마지막 20%를 검증셋으로 떼어 early stopping (30 라운드). 검증셋은 학습 창 밖으로
      나가지 않고, fit 셋은 검증셋 시작 기준으로 다시 purge + embargo (`cv.chronological_holdout`)
  - `evaluate.py`: fold별 IS(fit 샘플)/검증/OOS (AUC·정확도·비용 반영 Sharpe/수익률), 트리 수, 피처 중요도(gain 비중), OOS 비용 민감도
- `quant/strategies/ml_lgbm.py`: `MLStrategy` (`ml_lgbm`). `generate()` 안에서 `retrain_every` 바마다 직전 `train_bars`
  바(purge+embargo)로 재학습 → 예측 확률을 임계값으로 포지션 변환
- `report.build_report`: 선택 인자 `feature_importance`, `ml_windows` → 피처 중요도 / ML IS·OOS 비교 섹션 (기존 호출 영향 없음)
- `run.py ml` 서브커맨드: ML 전략 워크포워드 리포트. 실행 이력(`results.db`)에 `command=ml`, 이어붙인 **OOS** 지표·OOS 구간으로 기록
  (`tracking.RUN_COMMANDS`/`BASIS`에 `ml` 추가, `history` 기본 조회에 포함)
- 의존성: `lightgbm>=4.0` (scikit-learn 불필요)
- 테스트: 피처 룩어헤드(랜덤 미래 교란/절단 + 누수 피처 검출력), 라벨, CV purge/embargo, 모델, 전략 재학습 인과성, 리포트

## 0.2.0 — 0단계: 엔진 검증 & 인터페이스 고정 (2026-11-28)

### 엔진 검증 결과 (실제 데이터)
- BTCUSDT 1d (Binance USDT-M 선물, 2019-09-08 ~ 2026-11-27, 2,638 바),
  SPY 1d (yfinance 배당 수정, 1993-01-29 ~ 2026-11-27, 8,516 바)
  - 상시 롱(포지션=1, 비용 0) 총수익률 = 마지막 종가/첫 종가 − 1: 상대오차 ≤ 1e-14 (부동소수점 수준 일치)
    - BTC 4.763600128180 vs 4.763600128180, SPY 29.279151427619 vs 29.279151427618
  - SMA 20/100, 수수료 0 vs 10bps: 가격 손익(gross) 완전 동일, Σ거래비용 = 거래 수 × 왕복비용 정확히 일치
    - BTC 14건 × 20bps = 0.0280, SPY 48건 × 20bps = 0.0960
    - 복리 최종자산 비율은 (1−c)^회전율과 2차 항 수준만 차이 (BTC 0.972251 vs 0.972375, SPY 0.908482 vs 0.908420)
  - 데이터 무결성: 중복 인덱스·NaN·비양수 가격·OHLC 모순 없음
  - 위 검증은 `tests/test_real_data.py` (`@pytest.mark.network`)로 재현 가능

### 버그 수정
- **주식 장중 연율화 계수 오류** (`engine.infer_periods_per_year`)
  - 기존: 252 × 6.5시간 / 바 간격 → 1h = 1638
  - 실제 yfinance 1h 바는 09:30~15:30 시작 7개/일이라 연 1764개. 연율 변동성·Sharpe가 약 3.8%(√(1764/1638)≈1.038) 과소 추정됨
  - 수정: 인덱스의 거래일당 실제 바 수 중앙값 × 252 (2거래일 미만이면 기존 방식으로 대체)
  - 회귀 테스트: `tests/test_annualization.py::test_stock_hourly_counts_actual_bars_per_day`
- **OHLCV 프레임 + DataFrame target 오처리** (`engine.run_backtest`)
  - 기존: target이 DataFrame이면 open/high/low/close/volume 5개 열을 모두 '종목'으로 취급 (거래·비용·수익 왜곡)
  - 수정: OHLCV 프레임이면 target 형태와 무관하게 close만 사용, 다열 target은 명시적 오류
  - 회귀 테스트: `tests/test_buyhold.py::test_ohlcv_frame_with_dataframe_target_uses_close_only`
- **RSI 무변동 구간 값 오류** (`indicators.rsi`)
  - 기존: 평균 상승·하락폭이 모두 0이면(가격 완전 정체) RSI=100 → 과매수로 오인해 숏 신호 가능
  - 수정: 둘 다 0이면 50(중립), 하락폭만 0이면 100
  - 회귀 테스트: `tests/test_indicators.py`
- 룩어헤드 테스트 검출력 부족 (0.1.0 개발 중 발견·수정): 단일 랜덤 교란/단일 절단점은 미래를 엿보는 전략도
  약 50% 확률로 통과 → 점프 방향 랜덤화 + 다중 시점 + 절단 검사로 강화, 누수 전략 검출 자체 테스트 추가

### 구조 변경 (병렬 작업 충돌 방지)
- `quant/strategies.py` → `quant/strategies/` 패키지
  - `base.py`: `Strategy` 베이스, `@register`, `REGISTRY`, `get_strategy`, `list_strategies`
  - 전략당 파일 하나: `sma_cross.py`, `donchian.py`, `rsi_reversion.py`, `bollinger.py`, `ts_momentum.py`, `xsec_momentum.py`
  - `__init__.py`가 pkgutil로 폴더 내 모듈 자동 import → 새 전략 추가 시 다른 파일 수정 불필요
  - 공유 헬퍼(`hold_state`, `rsi`)는 `quant/indicators.py`로 이동
- Strategy 인터페이스 고정: `default_grid` → `param_grid`, `default_constraint` → `param_constraint` 로 이름 변경,
  `warmup_bars` 프로퍼티 추가, 이름 중복 등록 시 오류
- `engine.py` / `metrics.py`: `__all__` 정의, 공개 함수 docstring에 "변경 시 리뷰 필수" 명시, 지표 정의 문서화

### 테스트 / 도구
- `tests/test_strategies_contract.py`: 레지스트리 전체 자동 계약 테스트 (인덱스·NaN·범위·워밍업·랜덤 미래 교란·절단·엔진 실행)
  + 누수 전략(`shift(-1)`, 전체 표본 z-score)을 검사가 실제로 잡아내는지 자체 검증
- `tests/test_annualization.py`: 코인 1h/4h/1d/15m, 주식 1d/1h, 주봉
- `tests/test_public_api.py`: 공개 함수 시그니처·데이터클래스 필드·지표 키·거래 목록 컬럼 고정
- `tests/test_real_data.py`: 실제 데이터 검증 (`network` 마커)
- `pyproject.toml` (pytest 마커, ruff 설정), `requirements-dev.txt`, `.github/workflows/ci.yml` (3.11/3.12, ruff, pytest -m "not network")
- `CONTRIBUTING.md`: 에이전트용 작업 규칙

## 0.1.0 — 초기 버전 (2026-11-28)
- 데이터 로더, 백테스트 엔진, 지표, 전략 6종, 그리드 서치/워크포워드, HTML 리포트, CLI, 테스트
