"""전략 패키지.

이 폴더의 모듈(밑줄로 시작하는 것과 base 제외)을 자동으로 import 하여 @register 된 전략을 레지스트리에 올린다.
→ 새 전략은 `quant/strategies/<name>.py` 파일 하나만 추가하면 된다. 이 파일은 수정하지 말 것.
"""

from __future__ import annotations

import importlib
import pkgutil

from .base import REGISTRY, Strategy, get_strategy, list_strategies, register

__all__ = ["REGISTRY", "Strategy", "get_strategy", "list_strategies", "register"]


def _discover() -> list[str]:
    loaded = []
    for mod in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        importlib.import_module(f"{__name__}.{mod.name}")
        loaded.append(mod.name)
    return loaded


DISCOVERED_MODULES: list[str] = _discover()
