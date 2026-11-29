# CONTRIBUTING — 에이전트/기여자 규칙

quant-lab은 여러 에이전트가 **동시에** 작업한다. 아래 규칙의 목적은 (1) 같은 파일을 동시에 고치는 충돌을 막고,
(2) 백테스트 결과의 신뢰성(룩어헤드 없음, 비용 반영)을 지키는 것이다.

## 1. 파일 소유권

| 경로 | 규칙 |
|---|---|
| `quant/strategies/<name>.py` | **새 전략은 이 파일 하나만 추가한다.** 다른 파일은 수정하지 않는다. |
| `quant/strategies/__init__.py`, `base.py` | 수정 금지 (전략 인터페이스 변경 작업일 때만, 리뷰 필수) |
| `quant/engine.py`, `quant/metrics.py` | **해당 모듈 자체가 작업 대상이 아니면 수정 금지.** 공개 API 변경은 리뷰 필수 |
| `quant/indicators.py` | 여러 전략이 공유. 기존 함수 동작 변경 금지. 새 헬퍼는 우선 자기 전략 파일 안에 둔다 |
| `quant/data.py`, `research.py`, `report.py`, `run.py` | 해당 기능 작업일 때만 수정 |
| `quant/live/*` | 페이퍼 트레이딩 인프라 작업일 때만 수정. 주문 실행은 §4의 제한을 따른다. |
| `tests/test_public_api.py` | 공개 API 변경을 *의도한* 경우에만 갱신하고 PR 설명에 명시 |
| `tests/test_<내 작업>.py` | 새 테스트는 새 파일로 추가 (기존 테스트 파일 동시 수정 충돌 방지) |

전략 하나 = 파일 하나 = 브랜치/PR 하나가 원칙이다.

## 2. 새 전략 추가 절차

1. `quant/strategies/<name>.py` 생성 (`name` 속성 = 파일명 권장, 전역 유일)
2. 아래 계약을 지킨다 (`quant/strategies/base.py` docstring이 원본):

```python
"""내 전략 한 줄 설명."""

from __future__ import annotations

import pandas as pd

from .base import Strategy, register


@register
class MyStrategy(Strategy):
    name = "my_strategy"                         # 레지스트리 키
    default_params = {"window": 20}              # 모든 파라미터와 기본값 (필수)
    param_grid = {"window": [10, 20, 50]}        # 선택: optimize/walkforward 기본 그리드
    param_constraint = None                      # 선택: 예 "fast < slow"

    @property
    def warmup_bars(self) -> int:                # 처음 몇 바는 이력 부족으로 반드시 0
        return int(self.p("window")) - 1

    def generate(self, df: pd.DataFrame) -> pd.Series:
        # 바 t의 값은 바 t 종가까지의 데이터로만 계산. shift(1)은 엔진이 한다.
        ma = df["close"].rolling(int(self.p("window"))).mean()
        return (df["close"] > ma).astype(float).where(ma.notna(), 0.0)
```

3. `pytest`를 돌린다. `tests/test_strategies_contract.py`가 **자동으로** 새 전략을 검사한다:
   - 출력 인덱스 = 입력 인덱스, NaN/inf 없음, 값 범위(|포지션| ≤ max_leverage)
   - 처음 `warmup_bars`개 바는 0
   - 랜덤 시점 t 이후 가격을 랜덤하게 바꾸거나 t에서 데이터를 잘라도 t까지의 포지션이 동일 (룩어헤드 없음)
   - 합성 데이터(크립토/주식)에서 엔진까지 에러 없이 실행, 기본값 + 그리드 첫/끝 조합 + allow_short
4. 전략 고유 로직 테스트가 필요하면 `tests/test_strategy_<name>.py`를 새로 만든다.

다종목 전략은 `multi_asset = True`로 두고 `generate(종가 패널) -> 비중 DataFrame`을 구현한다 (`xsec_momentum.py` 참고).

## 3. PR 규칙

- 모든 PR은 `ruff check .`와 `pytest -m "not network"` 통과 필수 (CI가 Python 3.11/3.12에서 검사).
- **새 로직에는 테스트가 필수.** 버그 수정에는 그 버그를 재현하는 회귀 테스트를 함께 넣는다.
- 버그 수정·동작 변경은 `CHANGELOG.md`에 기록한다.
- 네트워크가 필요한 테스트는 `@pytest.mark.network` (또는 모듈 단위 `pytestmark`)로 표시한다. CI에서 제외된다.
- 공개 API(`engine.py`/`metrics.py`의 `__all__`, `strategies/base.py`)를 바꾸면 PR 제목/설명에 명시하고 리뷰를 받는다.
- **작업이 끝나면 테스트 통과를 확인한 뒤 커밋, 푸시, PR까지 진행한다.** (`ruff check .`와 `pytest -m "not network"`를 먼저 돌린다.)
- **`pyproject.toml`의 버전은 수정하지 않는다.** 버전 올리기와 CHANGELOG의 릴리스 구간 정리는 릴리스 작업으로 명시된 경우에만 한다.

## 4. 금지 사항

- **미래 데이터 사용 금지.** `shift(-n)`, 전체 표본 통계(전체 평균·표준편차·최대값으로 정규화 등),
  `ewm(adjust=True)`로 인한 미묘한 누수, 다음 바의 타임스탬프에 의존하는 리밸런싱 판단 등.
  계약 테스트가 대부분 잡지만, 통과했다고 안전이 보장되는 것은 아니다.
- **비용 없는 백테스트 결과 보고 금지.** 성과를 보고할 때는 수수료·슬리피지(그리고 해당 시 펀딩/대차비용)를
  반영한 결과를 쓰고, 사용한 비용 가정을 함께 적는다. 비용 0 실행은 엔진 검증용으로만 쓴다.
- 인샘플 최적화 결과를 기대 성과처럼 보고하지 않는다. 워크포워드(OOS) 결과와 함께 제시한다.
- 실거래, 실제 자금을 사용하는 주문, 실거래 엔드포인트 연동 코드 추가 금지 (프로젝트 범위 밖).
- 주문 실행 구현은 `quant/live/`에서 고정된 Alpaca 페이퍼 엔드포인트(`https://paper-api.alpaca.markets`)를
  사용하는 가상 자금 주문에만 허용한다. `run.py`는 이 구현을 호출하는 CLI 진입점으로만 사용한다.
- 캐시 데이터(`data/*.csv`)와 API 키 커밋 금지.
