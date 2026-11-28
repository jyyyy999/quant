"""레지스트리의 *모든* 전략에 자동 적용되는 계약 테스트.

새 전략 파일을 quant/strategies/ 에 추가하면 별도 수정 없이 여기서 검사된다.
계약 내용은 quant/strategies/base.py 의 docstring 참고.
"""

from __future__ import annotations

import importlib
import itertools
import pkgutil
import zlib

import numpy as np
import pandas as pd
import pytest

import quant.strategies as strategies_pkg
from quant.data import closes_panel, generate_synthetic, generate_synthetic_universe
from quant.engine import BacktestConfig
from quant.research import check_constraint, run_strategy
from quant.strategies import REGISTRY, Strategy, get_strategy, register

N_BARS = 1000
CFG = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1)


# ---------------------------------------------------------------------------
# 데이터 & 파라미터 케이스
# ---------------------------------------------------------------------------
_DATA_CACHE: dict[tuple[str, bool], pd.DataFrame] = {}


def make_data(market: str, multi: bool) -> pd.DataFrame:
    key = (market, multi)
    if key not in _DATA_CACHE:
        if multi:
            _DATA_CACHE[key] = closes_panel(generate_synthetic_universe(list("ABCDEFG"), N_BARS, seed=21,
                                                                       market=market))
        else:
            _DATA_CACHE[key] = generate_synthetic(N_BARS, market=market, seed=17 if market == "crypto" else 18)
    df = _DATA_CACHE[key].copy()
    df.attrs.update(_DATA_CACHE[key].attrs)
    return df


def param_cases(cls: type[Strategy]) -> list[dict]:
    """기본값 + 그리드의 첫/마지막 유효 조합 + (있으면) allow_short=True."""
    cases: list[dict] = [{}]
    grid = cls.param_grid
    if grid:
        combos = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
        valid = [c for c in combos if check_constraint(cls.param_constraint, {**cls.default_params, **c})]
        cases += [valid[0], valid[-1]] if valid else []
    if "allow_short" in cls.default_params:
        cases.append({"allow_short": True})
    unique = []
    for c in cases:
        if c not in unique:
            unique.append(c)
    return unique


def cases() -> list:
    out = []
    for name, cls in sorted(REGISTRY.items()):
        for market in cls.markets:
            for params in param_cases(cls):
                pid = f"{name}-{market}-" + (",".join(f"{k}={v}" for k, v in params.items()) or "default")
                out.append(pytest.param(name, market, params, id=pid))
    return out


# ---------------------------------------------------------------------------
# 계약 검사 함수 (자체 검증 테스트에서도 재사용)
# ---------------------------------------------------------------------------
def perturb_after(df: pd.DataFrame, t: int, rng: np.random.Generator) -> pd.DataFrame:
    """바 t 이후(t+1~) 가격을 랜덤하게 바꾼다. 첫 미래 바는 ×0.7 또는 ×1.3 점프."""
    out = df.copy()
    n_future = len(df) - t - 1
    jump = rng.choice([0.7, 1.3])
    shock = jump * np.exp(np.cumsum(rng.normal(0, 0.05, n_future)))
    cols = [c for c in ("open", "high", "low", "close") if c in out.columns] or list(out.columns)
    for col in cols:
        out.iloc[t + 1:, out.columns.get_loc(col)] *= shock
    out.attrs.update(df.attrs)
    return out


def assert_no_lookahead(strat: Strategy, df: pd.DataFrame, seed: int, n_points: int = 6) -> None:
    """랜덤 시점 t들에서: (1) t 이후 가격 랜덤 변경, (2) t에서 데이터 절단 → t까지 포지션 동일."""
    rng = np.random.default_rng(seed)
    base = strat.generate(df)
    lo = max(strat.warmup_bars, 20)
    points = sorted(rng.choice(np.arange(lo, len(df) - 2), size=n_points, replace=False))
    for t in points:
        for _ in range(2):  # 같은 t에서 서로 다른 랜덤 미래 2개
            changed = strat.generate(perturb_after(df, t, rng))
            _assert_equal_upto(base, changed, t, f"perturb@{t}")
        cut = df.iloc[: t + 1].copy()
        cut.attrs.update(df.attrs)
        _assert_equal_upto(base, strat.generate(cut), t, f"truncate@{t}")


def _assert_equal_upto(a, b, t: int, label: str) -> None:
    a_ = a.iloc[: t + 1]
    b_ = b.iloc[: t + 1]
    if isinstance(a_, pd.Series):
        pd.testing.assert_series_equal(a_, b_, check_names=False, obj=label)
    else:
        pd.testing.assert_frame_equal(a_, b_, obj=label)


def _seed(*parts: object) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


# ---------------------------------------------------------------------------
# 전략별 계약 테스트
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,market,params", cases())
def test_output_shape_values_and_warmup(name, market, params):
    cls = REGISTRY[name]
    strat = get_strategy(name, **params)
    df = make_data(market, cls.multi_asset)
    out = strat.generate(df)

    if cls.multi_asset:
        assert isinstance(out, pd.DataFrame)
        assert out.index.equals(df.index) and list(out.columns) == list(df.columns)
        gross = out.abs().sum(axis=1)
        assert (gross <= strat.max_leverage + 1e-9).all()
        warm = out.iloc[: strat.warmup_bars].abs().sum(axis=1)
    else:
        assert isinstance(out, pd.Series)
        assert out.index.equals(df.index)
        assert (out.abs() <= strat.max_leverage + 1e-9).all()
        warm = out.iloc[: strat.warmup_bars].abs()
    values = np.asarray(out, dtype=float)
    assert np.isfinite(values).all(), "NaN/inf 금지 (워밍업 구간은 0)"
    assert (warm == 0).all(), f"처음 warmup_bars={strat.warmup_bars}개 바는 포지션 0이어야 함"
    assert np.abs(values).sum() > 0, "합성 데이터에서 한 번도 포지션을 잡지 않음 (신호 로직 점검)"


@pytest.mark.parametrize("name,market,params", cases())
def test_no_lookahead_random_future(name, market, params):
    strat = get_strategy(name, **params)
    df = make_data(market, REGISTRY[name].multi_asset)
    assert_no_lookahead(strat, df, seed=_seed(name, market, params))


@pytest.mark.parametrize("name,market,params", cases())
def test_runs_through_engine(name, market, params):
    strat = get_strategy(name, **params)
    df = make_data(market, REGISTRY[name].multi_asset)
    res = run_strategy(df, strat, CFG)
    assert len(res.returns) == len(df)
    assert np.isfinite(res.returns.to_numpy()).all()
    assert np.isfinite(res.equity.to_numpy()).all()


# ---------------------------------------------------------------------------
# 클래스/레지스트리 계약
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_class_declaration(name):
    cls = REGISTRY[name]
    assert issubclass(cls, Strategy)
    assert cls.name == name
    assert isinstance(cls.default_params, dict) and cls.default_params
    assert set(cls.param_grid) <= set(cls.default_params), "param_grid 키는 default_params에 있어야 함"
    assert set(cls.markets) <= {"crypto", "stock"} and cls.markets
    assert check_constraint(cls.param_constraint, cls.default_params), "기본 파라미터가 제약을 만족해야 함"
    assert isinstance(cls().warmup_bars, int) and cls().warmup_bars >= 0
    with pytest.raises(ValueError):
        cls(__not_a_param__=1)


def test_every_strategy_module_is_discovered_and_registers():
    """폴더의 각 전략 파일이 자동 import 되고 최소 1개 전략을 등록하는지 (__init__ 수정 불필요 보장)."""
    module_names = [m.name for m in pkgutil.iter_modules(strategies_pkg.__path__)
                    if not m.name.startswith("_") and m.name != "base"]
    assert sorted(module_names) == sorted(strategies_pkg.DISCOVERED_MODULES)
    registered_modules = {cls.__module__.rsplit(".", 1)[-1] for cls in REGISTRY.values()}
    for mod in module_names:
        assert mod in registered_modules, f"{mod}.py 가 @register 된 전략을 정의하지 않음"
        importlib.import_module(f"quant.strategies.{mod}")  # 재import 시 중복 등록 오류 없음


def test_duplicate_name_is_rejected():
    class Dup(Strategy):
        name = "sma_cross"
        default_params = {"x": 1}

        def generate(self, df):
            return pd.Series(0.0, index=df.index)

    with pytest.raises(ValueError, match="중복"):
        register(Dup)


# ---------------------------------------------------------------------------
# 검사 자체의 검출력 확인: 미래를 엿보는 전략은 반드시 걸려야 한다
# ---------------------------------------------------------------------------
class _PeekNextClose(Strategy):
    name = "_peek_next_close"
    default_params = {"k": 1}

    def generate(self, df):
        return (df["close"].shift(-self.p("k")) > df["close"]).astype(float)


class _FullSampleZScore(Strategy):
    """전체 표본 평균/표준편차를 쓰는 미묘한 룩어헤드."""
    name = "_full_sample_z"
    default_params = {}

    def generate(self, df):
        r = df["close"].pct_change()
        z = (r - r.mean()) / r.std()
        return (z > 0).astype(float)


@pytest.mark.parametrize("cls", [_PeekNextClose, _FullSampleZScore])
def test_lookahead_check_catches_leaky_strategies(cls):
    df = make_data("crypto", False)
    with pytest.raises(AssertionError):
        assert_no_lookahead(cls(), df, seed=1)
