"""전략 인터페이스 (고정) + 레지스트리.

⚠️ 공개 인터페이스 — 변경 시 리뷰 필수. 여러 에이전트/전략이 이 계약에 의존한다.
tests/test_public_api.py 와 tests/test_strategies_contract.py 가 계약을 강제한다.

Strategy 계약
-------------
클래스 속성
    name             : str                 레지스트리 키 (= 파일명 권장), 전역 유일
    default_params   : dict[str, Any]      모든 파라미터와 기본값. 생성자는 이 키 외의 파라미터를 거부한다.
    param_grid       : dict[str, list]     (선택) optimize/walkforward 기본 그리드
    param_constraint : str | None          (선택) 그리드 제약식. 파라미터 이름으로 쓴 파이썬 식, 예: "fast < slow"
    multi_asset      : bool                False(기본): generate(OHLCV df) -> Series
                                           True: generate(종가 패널, 컬럼=종목) -> DataFrame(종목별 비중)
    markets          : tuple[str, ...]     지원 시장 ("crypto", "stock")

인스턴스
    params           : dict                default_params에 사용자 값을 덮은 실제 파라미터
    warmup_bars      : int (property)      처음 warmup_bars 개 바는 이력 부족으로 반드시 포지션 0
    max_leverage     : float (property)    |포지션| 상한 (params["max_leverage"] 있으면 그 값, 없으면 1.0)
    generate(df)     : 목표 포지션. 규칙:
        1) 인덱스가 입력 df.index와 동일
        2) NaN/inf 없음 (워밍업 구간은 0)
        3) 단일 종목: -max_leverage <= 값 <= max_leverage
           다종목: 종목별 |비중| 합 <= max_leverage
        4) 바 t의 값은 바 t 종가까지의 정보만 사용 (shift(1) 체결은 엔진이 담당, 전략에서 하지 말 것)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

__all__ = ["REGISTRY", "Strategy", "register", "get_strategy", "list_strategies"]

REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    """클래스 데코레이터: 이름 기반 레지스트리에 전략 등록. 이름 중복은 오류."""
    name = getattr(cls, "name", "")
    if not name:
        raise ValueError(f"{cls.__name__}: 전략 클래스에 name이 필요합니다")
    existing = REGISTRY.get(name)
    if existing is not None and existing.__qualname__ != cls.__qualname__:
        raise ValueError(f"전략 이름 중복: '{name}' ({existing.__module__} vs {cls.__module__})")
    REGISTRY[name] = cls
    return cls


def get_strategy(name: str, **params: Any) -> Strategy:
    """이름으로 전략 인스턴스 생성."""
    if name not in REGISTRY:
        raise KeyError(f"알 수 없는 전략 '{name}'. 사용 가능: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](**params)


def list_strategies() -> list[str]:
    return sorted(REGISTRY)


class Strategy(ABC):
    """모든 전략의 베이스 클래스. 위 모듈 docstring의 계약을 따른다."""

    name: ClassVar[str] = ""
    default_params: ClassVar[dict[str, Any]] = {}
    param_grid: ClassVar[dict[str, list]] = {}
    param_constraint: ClassVar[str | None] = None
    multi_asset: ClassVar[bool] = False
    markets: ClassVar[tuple[str, ...]] = ("crypto", "stock")

    def __init__(self, **params: Any) -> None:
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: 알 수 없는 파라미터 {sorted(unknown)}; "
                             f"허용: {sorted(self.default_params)}")
        self.params: dict[str, Any] = {**self.default_params, **params}

    def p(self, key: str) -> Any:
        """파라미터 조회 단축형."""
        return self.params[key]

    @property
    def warmup_bars(self) -> int:
        """처음 몇 개 바가 이력 부족으로 포지션 0인지. 지표 기간을 쓰는 전략은 재정의할 것."""
        return 0

    @property
    def max_leverage(self) -> float:
        return float(self.params.get("max_leverage", 1.0))

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.Series | pd.DataFrame:
        """목표 포지션 반환 (단일 종목: Series, multi_asset: DataFrame)."""

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"
