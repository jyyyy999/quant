"""리서치 매트릭스: 전략 × 종목 × 봉간격 조합 전체에 워크포워드를 돌리는 실행기.

    python run.py research --config research/configs/example.yaml --jobs 4
    python -m quant.research.matrix --config research/configs/example.yaml --jobs 4   # 같은 인자

설정(YAML) 예시는 `research/configs/example.yaml` 참고. 상대 경로(universe, results_dir)는 저장소 루트 기준이다.

출력 (research/results/<run_id>/):
    matrix.parquet   조합당 한 행. 스키마는 MATRIX_COLUMNS로 고정 (리포트가 의존하므로 변경 금지)
    oos_returns/     조합별 OOS 순수익률(비용 차감 후) parquet. 컬럼 "ret", 인덱스 "date"(UTC).
                     일봉 미만 간격은 UTC 일 단위로 복리 합산한 일수익률, 일봉 이상은 바 수익률 그대로.
    errors.json      실패한 조합 목록 (strategy/symbol/interval/stage/error/traceback)
    config.yaml      실행에 사용한 설정 사본
    combos/          완료 조합 기록 (조합당 JSON, 이어하기용)
    status.json      실행 상태 (running | incomplete | complete, 완료 수 / 전체)
    run.log          진행 로그 (조합마다 완료 수 / 전체, 경과, 예상 남은 시간; 이어하기 시 덧붙임)

병렬·이어하기:
    --jobs N         병렬 프로세스 수. 기본은 설정의 workers → CPU 코어 수 - 2 (`default_jobs()`)
    이어하기(기본)    같은 이름·같은 설정(config.yaml 비교)의 미완료 run이 있으면 완료 조합을 건너뛰고 이어서 실행한다.
                     중간에 꺼져도 같은 명령을 다시 실행하면 된다. --resume RUN_ID로 지정, --fresh로 새 run 강제.
                     walkforward 단계 실패는 완료로 기록(재실행해도 같음). data/worker 실패와
                     resource 실패(조합 실행 중 MemoryError·OSError: 메모리 부족, 디스크 부족, 파일 잠금 등)는
                     완료로 기록하지 않고 다시 시도한다 (남아 있으면 status=incomplete).
    데이터            메인 프로세스가 (종목, 간격)마다 한 번만 로드하고 워커에는 풀 initializer로 한 번만 넘긴다.

matrix.parquet 컬럼:
    run_id, strategy, symbol, interval, n_windows,
    oos_sharpe, oos_cagr, oos_mdd, oos_trades   이어붙인 OOS 백테스트 지표 (비용 반영)
    is_sharpe        창별 학습 구간에서 선택된 파라미터의 인샘플 Sharpe 평균 (과최적화 비교용)
    cost_bps         편도 거래비용 가정 = fee_bps + slippage_bps (보유비용은 별도, config.yaml 참고)
    oos_returns_path 조합별 OOS 수익률 parquet 경로 — run 디렉터리 기준 상대 경로(POSIX).
                     `read_oos_returns(run_dir, path)`로 읽는다.

각 성공 조합은 results.db에도 command="walkforward" 행으로 기록된다 (params.matrix_run_id로 묶임).
실패한 조합은 건너뛰고 errors.json에 남긴다. 파라미터 선택 기준은 sharpe 고정.

펀딩비 (`funding: auto`, 기본 off): Binance 선물(data.source=binance, market=futures) 전용.
종목별 실제 펀딩비(`data.load_binance_funding`)를 메인 프로세스에서 한 번 로드해 엔진의 `funding` 인자로
워크포워드(학습 구간 그리드 서치 + OOS)에 넘긴다. 롱은 양의 펀딩비를 지불, 숏은 수취.
고정 연율 보유비용(costs.holding_cost_annual)은 별도로 함께 부과되므로, 이중 계상을 피하려면 0으로 둔다.
펀딩비 로드 실패 또는 데이터 구간에 펀딩비가 없으면 해당 (종목, 간격)의 모든 조합이 data 단계 실패로 기록된다.
results.db의 source에는 '+funding'이 붙는다 (예: binance-futures+funding).

체결 시점 (`execution: next_open`, 기본 close): 최상위 키. 엔진의 `BacktestConfig.execution`으로 전달되어
바 t 종가 신호를 바 t+1 시가에 체결한다 (학습 구간 그리드 서치와 OOS 모두). 종목별 OHLCV의 open을 쓴다.
results.db의 source에는 '+next_open'이 붙는다. 키를 생략하면 기존 설정 지문·결과와 동일하다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .. import data as qd
from ..engine import EXECUTIONS, BacktestConfig, infer_periods_per_year
from ..metrics import result_metrics
from ..strategies import REGISTRY
from ..tracking import ROOT_DIR, RunRecord, record_run
from . import walk_forward

__all__ = ["MATRIX_COLUMNS", "StrategySpec", "MatrixConfig", "MatrixRun", "load_config", "read_universe",
           "run_matrix", "read_oos_returns", "default_jobs", "find_resumable_run", "read_status"]

# ⚠️ 고정 스키마 — 리포트(2b)가 이 순서/이름에 의존한다.
MATRIX_COLUMNS = ("run_id", "strategy", "symbol", "interval", "n_windows", "oos_sharpe", "oos_cagr", "oos_mdd",
                  "oos_trades", "is_sharpe", "cost_bps", "oos_returns_path")

DEFAULT_RESULTS_DIR = ROOT_DIR / "research" / "results"
DATA_SOURCES = ("synthetic", "binance", "yfinance")
HOLDING_SIDES = ("both", "long", "short")
FUNDING_MODES = ("off", "auto")
SELECTION_METRIC = "sharpe"


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
@dataclass
class StrategySpec:
    name: str
    param_grid: dict[str, list]        # 비어 있으면 전략 클래스의 기본 param_grid
    constraint: str | None = None      # None이면 전략 클래스의 param_constraint
    params: dict[str, Any] = field(default_factory=dict)  # 그리드 밖 고정 파라미터


@dataclass
class MatrixConfig:
    name: str
    symbols: list[str]
    strategies: list[StrategySpec]
    intervals: list[str]
    train_days: float
    test_days: float
    fee_bps: float
    slippage_bps: float
    holding_cost_annual: float
    holding_cost_side: str = "both"
    funding: str = "off"              # off | auto (auto: Binance 선물 실제 펀딩비 반영)
    execution: str = "close"          # close | next_open (BacktestConfig.execution, 기본 close)
    source: str = "synthetic"
    market: str = "crypto"            # synthetic: crypto|stock / binance: futures|spot / yfinance: stock
    bars: int = 2000                  # synthetic 전용
    seed: int = 42                    # synthetic 전용 (종목별로 결정적 오프셋을 더함)
    start: str | None = None
    end: str | None = None
    max_leverage: float = 1.0
    workers: int | None = None
    results_dir: Path = DEFAULT_RESULTS_DIR
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def cost_bps(self) -> float:
        return float(self.fee_bps + self.slippage_bps)

    @property
    def asset_market(self) -> str:
        """연율화·엔진에 쓰는 시장 구분 (crypto | stock)."""
        if self.source == "binance":
            return "crypto"
        if self.source == "yfinance":
            return "stock"
        return self.market

    @property
    def source_label(self) -> str:
        base = f"binance-{self.market}" if self.source == "binance" else self.source
        return (base + ("+funding" if self.funding == "auto" else "")
                + ("+next_open" if self.execution == "next_open" else ""))


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT_DIR / p


def read_universe(path: str | Path) -> list[str]:
    """유니버스 파일 → 심볼 리스트.

    - .yaml/.yml: 심볼 리스트 또는 {symbols: [...]}
    - 그 외 텍스트: 한 줄에 하나 (콤마 구분도 허용), '#' 이후는 주석
    공백 제거, 중복 제거(첫 등장 순서 유지). 대소문자는 그대로 둔다.
    """
    p = _resolve(path)
    if not p.exists():
        raise ValueError(f"유니버스 파일이 없습니다: {p}")
    if p.suffix.lower() in (".yaml", ".yml"):
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        items = doc.get("symbols") if isinstance(doc, dict) else doc
        if not isinstance(items, list):
            raise ValueError(f"유니버스 YAML은 리스트 또는 symbols: 리스트여야 합니다: {p}")
        raw = [str(s) for s in items]
    else:
        raw = []
        for line in p.read_text(encoding="utf-8").splitlines():
            raw.extend(line.split("#", 1)[0].split(","))
    out: list[str] = []
    for s in raw:
        s = s.strip()
        if s and s not in out:
            out.append(s)
    if not out:
        raise ValueError(f"유니버스가 비어 있습니다: {p}")
    return out


def _require(d: dict, key: str, where: str) -> Any:
    if key not in d or d[key] is None:
        raise ValueError(f"설정 누락: {where}.{key}")
    return d[key]


def _parse_strategy(item: Any) -> StrategySpec:
    if isinstance(item, str):
        item = {"name": item}
    if not isinstance(item, dict):
        raise ValueError(f"strategies 항목 형식 오류: {item!r}")
    name = _require(item, "name", "strategies[]")
    if name not in REGISTRY:
        raise ValueError(f"알 수 없는 전략: {name} (가능: {', '.join(sorted(REGISTRY))})")
    cls = REGISTRY[name]
    if cls.multi_asset:
        raise ValueError(f"다종목 전략({name})은 종목별 매트릭스에서 지원하지 않습니다")
    grid = item.get("param_grid") or {}
    params = item.get("params") or {}
    if not isinstance(grid, dict) or not isinstance(params, dict):
        raise ValueError(f"{name}: param_grid/params는 매핑이어야 합니다")
    unknown = [k for k in (*grid, *params) if k not in cls.default_params]
    if unknown:
        raise ValueError(f"{name}: 알 수 없는 파라미터 {unknown} (가능: {', '.join(cls.default_params)})")
    for k, v in grid.items():
        if not isinstance(v, list) or not v:
            raise ValueError(f"{name}: param_grid.{k}는 비어 있지 않은 리스트여야 합니다")
    return StrategySpec(name=name, param_grid={k: list(v) for k, v in grid.items()},
                        constraint=item.get("constraint"), params=dict(params))


def load_config(path: str | Path) -> MatrixConfig:
    """YAML 설정을 읽어 검증한다. 비용(fee/slippage/holding)은 명시해야 한다."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"설정 파일이 없습니다: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("설정 최상위는 매핑이어야 합니다")

    data = raw.get("data") or {}
    source = data.get("source", "synthetic")
    if source not in DATA_SOURCES:
        raise ValueError(f"data.source는 {DATA_SOURCES} 중 하나여야 합니다: {source}")
    default_market = {"synthetic": "crypto", "binance": "futures", "yfinance": "stock"}[source]
    market = data.get("market", default_market)
    allowed = {"synthetic": ("crypto", "stock"), "binance": qd.BINANCE_MARKETS, "yfinance": ("stock",)}[source]
    if market not in allowed:
        raise ValueError(f"data.market은 {source}에서 {tuple(allowed)} 중 하나여야 합니다: {market}")

    strategies = [_parse_strategy(s) for s in _require(raw, "strategies", "config")]
    if not strategies:
        raise ValueError("strategies가 비어 있습니다")
    names = [s.name for s in strategies]
    if len(set(names)) != len(names):
        raise ValueError(f"strategies에 중복된 전략이 있습니다: {names}")

    intervals = [str(i) for i in _require(raw, "intervals", "config")]
    if not intervals:
        raise ValueError("intervals가 비어 있습니다")
    for iv in intervals:
        try:
            qd.interval_to_timedelta(iv)
        except Exception as e:
            raise ValueError(f"지원하지 않는 interval 형식: {iv}") from e

    wf = _require(raw, "walkforward", "config")
    train_days = float(_require(wf, "train_days", "walkforward"))
    test_days = float(_require(wf, "test_days", "walkforward"))
    if train_days <= 0 or test_days <= 0:
        raise ValueError("walkforward.train_days/test_days는 양수여야 합니다")

    costs = _require(raw, "costs", "config")
    fee = float(_require(costs, "fee_bps", "costs"))
    slip = float(_require(costs, "slippage_bps", "costs"))
    hold = float(_require(costs, "holding_cost_annual", "costs"))
    side = costs.get("holding_cost_side", "both")
    if side not in HOLDING_SIDES:
        raise ValueError(f"costs.holding_cost_side는 {HOLDING_SIDES} 중 하나여야 합니다: {side}")
    if min(fee, slip, hold) < 0:
        raise ValueError("비용은 음수일 수 없습니다")
    if fee + slip == 0 and not costs.get("allow_zero_cost", False):
        raise ValueError("fee_bps+slippage_bps가 0입니다. 비용 없는 결과는 보고 금지 — "
                         "엔진 검증용이면 costs.allow_zero_cost: true를 명시하세요")

    funding = raw.get("funding", "off")
    if funding is False or funding is None:  # YAML의 off/no가 False로 읽히는 경우
        funding = "off"
    if funding not in FUNDING_MODES:
        raise ValueError(f"funding은 {FUNDING_MODES} 중 하나여야 합니다: {funding!r}")
    if funding == "auto" and (source != "binance" or market != "futures"):
        raise ValueError("funding: auto는 Binance 선물(data.source: binance, data.market: futures)에서만 "
                         f"지원합니다 (현재: {source}/{market})")

    execution = raw.get("execution", "close")
    if execution not in EXECUTIONS:
        raise ValueError(f"execution은 {EXECUTIONS} 중 하나여야 합니다: {execution!r}")

    workers = raw.get("workers")
    return MatrixConfig(
        name=str(raw.get("name") or p.stem),
        symbols=read_universe(_require(raw, "universe", "config")),
        strategies=strategies,
        intervals=intervals,
        train_days=train_days,
        test_days=test_days,
        fee_bps=fee,
        slippage_bps=slip,
        holding_cost_annual=hold,
        holding_cost_side=side,
        funding=funding,
        execution=execution,
        source=source,
        market=market,
        bars=int(data.get("bars", 2000)),
        seed=int(data.get("seed", 42)),
        start=data.get("start"),
        end=data.get("end"),
        max_leverage=float(raw.get("max_leverage", 1.0)),
        workers=int(workers) if workers is not None else None,
        results_dir=_resolve(raw.get("results_dir") or DEFAULT_RESULTS_DIR),
        raw=raw,
    )


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def synthetic_seed(base_seed: int, symbol: str) -> int:
    """종목별 결정적 시드 (실행/프로세스마다 같은 값, hash() 랜덤화 영향 없음)."""
    return base_seed + zlib.crc32(symbol.encode("utf-8")) % 100_000


def load_series(cfg: MatrixConfig, symbol: str, interval: str) -> pd.DataFrame:
    if cfg.source == "synthetic":
        df = qd.generate_synthetic(n_bars=cfg.bars, interval=interval, market=cfg.market,
                                   seed=synthetic_seed(cfg.seed, symbol))
        df = qd._filter_dates(df, cfg.start, cfg.end)
    elif cfg.source == "binance":
        df = qd.load_binance(symbol, interval, cfg.market, cfg.start, cfg.end)
    else:
        df = qd.load_yfinance(symbol, interval, cfg.start, cfg.end)
    if len(df) < 50:
        raise ValueError(f"데이터가 너무 적습니다 ({len(df)} bars)")
    return df


def load_funding(cfg: MatrixConfig, symbol: str, df: pd.DataFrame, interval: str) -> pd.Series | None:
    """funding: auto면 df 구간의 실제 펀딩비(정산 시각 인덱스, 값=funding_rate)를 반환, off면 None.

    구간은 [첫 바 시작, 마지막 바 종가] (마지막 바 종가 시각의 정산 포함). 펀딩비는 신호에 쓰이지 않고
    엔진이 바 t 보유 포지션 × 바 t 구간 정산분으로만 부과하므로 룩어헤드가 없다.
    """
    if cfg.funding != "auto":
        return None
    end = df.index[-1] + qd.interval_to_timedelta(interval) + pd.Timedelta(milliseconds=1)  # end 미포함
    f = qd.load_binance_funding(symbol, df.index[0], end)
    if f.empty:
        raise ValueError(f"{symbol}: 데이터 구간에 해당하는 펀딩비가 없습니다")
    return f["funding_rate"]


def to_daily_returns(returns: pd.Series, interval: str) -> pd.Series:
    """일봉 미만 간격이면 UTC 날짜별로 복리 합산, 아니면 그대로. 바가 없는 날은 만들지 않는다."""
    r = returns.astype(float)
    if qd.interval_to_timedelta(interval) < pd.Timedelta(days=1):
        r = (1.0 + r).groupby(r.index.normalize()).prod() - 1.0
    r.index.name = "date"
    r.name = "ret"
    return r


# ---------------------------------------------------------------------------
# 조합 실행 (워커 프로세스에서 호출 — 최상위 함수여야 pickle 가능)
# ---------------------------------------------------------------------------
# 워커 프로세스 전역 데이터: {(symbol, interval): (OHLCV df, 펀딩비 | None, periods_per_year)}
# 메인 프로세스가 (종목, 간격)마다 한 번만 로드하고, 프로세스 풀 initializer로 워커마다 *한 번만* 넘긴다.
# 작업(task)에는 키만 들어가므로 조합마다 데이터를 다시 읽거나 다시 직렬화하지 않는다.
_DATASETS: dict[tuple[str, str], tuple[pd.DataFrame, pd.Series | None, float]] = {}
# 조합 실행 중 이 예외는 전략/데이터 탓이 아닌 일시적 환경 실패로 보고 stage="resource"(재시도 대상)로 돌려준다.
# MemoryError: 병렬 부하 중 메모리 부족 / OSError: 디스크 부족, 백신·인덱서의 파일 잠금 등 (oos_returns 쓰기 포함)
RESOURCE_ERRORS: tuple[type[BaseException], ...] = (MemoryError, OSError)


def _init_worker(datasets: dict[tuple[str, str], tuple[pd.DataFrame, pd.Series | None, float]]) -> None:
    global _DATASETS
    _DATASETS = datasets


def _run_combo(task: dict[str, Any]) -> dict[str, Any]:
    key = {k: task[k] for k in ("idx", "strategy", "symbol", "interval")}
    try:
        df, funding, ppy = _DATASETS[(task["symbol"], task["interval"])]
        df.attrs["market"] = task["market"]
        df.attrs["periods_per_year"] = ppy
        spec: StrategySpec = task["spec"]
        cls = REGISTRY[spec.name]
        grid = spec.param_grid or dict(cls.param_grid)
        constraint = spec.constraint if spec.constraint is not None else cls.param_constraint
        cfg = BacktestConfig(**task["costs"], max_leverage=task["max_leverage"], market=task["market"],
                             periods_per_year=ppy, execution=task.get("execution", "close"))
        wf = walk_forward(df, spec.name, grid, cfg, task["train_days"], task["test_days"], constraint,
                          spec.params, metric=SELECTION_METRIC, funding=funding)
        m = result_metrics(wf.oos)
        out_path = Path(task["oos_abs"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        to_daily_returns(wf.oos.returns, task["interval"]).to_frame().to_parquet(out_path)
        is_col = wf.windows[f"is_{SELECTION_METRIC}"].astype(float)
        selected = [{k: row[f"param_{k}"] for k in grid} for row in wf.windows.to_dict("records")]
        return {**key, "ok": True, "metrics": m, "grid": grid, "selected": selected,
                "n_windows": int(len(wf.windows)),
                "is_sharpe": float(is_col.mean()) if is_col.notna().any() else math.nan,
                "oos_start": pd.Timestamp(wf.oos.returns.index[0]).isoformat(),
                "oos_end": pd.Timestamp(wf.oos.returns.index[-1]).isoformat()}
    except RESOURCE_ERRORS as e:
        # 메모리 부족·디스크/파일 잠금 등 환경 탓의 일시적 실패 → 완료로 기록하지 않고 이어하기 때 재시도
        return {**key, "ok": False, "stage": "resource", "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}
    except Exception as e:  # noqa: BLE001 - 조합 단위 실패는 기록 후 건너뛴다
        return {**key, "ok": False, "stage": "walkforward", "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


# ---------------------------------------------------------------------------
# 실행 상태 (이어하기)
# ---------------------------------------------------------------------------
COMBO_DIR = "combos"          # 완료 조합 기록 (조합당 JSON 하나, 원자적 쓰기)
STATUS_FILE = "status.json"   # {"state": "running" | "complete", "done", "total", ...}
RUN_LOG = "run.log"           # 진행 로그 (이어하기 시 덧붙임)
# 다시 돌려도 같은 결과가 나오는 실패만 완료로 기록한다.
# data/worker/resource 단계 실패는 일시적일 수 있으므로 이어하기 때 다시 시도한다.
PERSISTED_ERROR_STAGES = ("walkforward",)
ERROR_KEYS = ("idx", "strategy", "symbol", "interval", "stage", "error", "traceback")


def default_jobs() -> int:
    """기본 병렬 프로세스 수 = CPU 코어 수 - 2 (최소 1). 남는 코어는 OS·다른 작업용."""
    return max(1, (os.cpu_count() or 1) - 2)


def _to_jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(f"JSON 직렬화 불가: {type(o).__name__}")


def _write_json_atomic(path: Path, obj: Any) -> None:
    """임시 파일에 쓴 뒤 교체한다 → 쓰는 도중 꺼져도 반쯤 쓴 파일이 남지 않는다."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=_to_jsonable), encoding="utf-8")
    os.replace(tmp, path)


def _combo_name(idx: int, strategy: str, symbol: str, interval: str) -> str:
    return f"{idx:04d}_{_safe(strategy)}_{_safe(symbol)}_{_safe(interval)}"


def _load_done(run_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """완료된 조합 기록 {(strategy, symbol, interval): record}. 읽을 수 없는 파일은 미완료로 본다."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    d = run_dir / COMBO_DIR
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            out[(rec["strategy"], rec["symbol"], rec["interval"])] = rec
        except (OSError, ValueError, KeyError):
            continue
    return out


def read_status(run_dir: str | Path) -> dict[str, Any] | None:
    p = Path(run_dir) / STATUS_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_status(run_dir: Path, run_id: str, state: str, done: int, total: int, failed: int) -> None:
    _write_json_atomic(run_dir / STATUS_FILE, {
        "run_id": run_id, "state": state, "done": done, "total": total, "failed": failed,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds")})


def _config_fingerprint(raw: dict[str, Any]) -> str:
    """결과에 영향을 주는 설정 비교용 (workers는 결과와 무관하므로 제외)."""
    return json.dumps({k: v for k, v in raw.items() if k != "workers"}, sort_keys=True, default=str,
                      ensure_ascii=False)


def _same_config(run_dir: Path, cfg: MatrixConfig) -> bool:
    try:
        stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    return _config_fingerprint(stored) == _config_fingerprint(cfg.raw)


def find_resumable_run(cfg: MatrixConfig) -> Path | None:
    """같은 이름·같은 설정으로 시작했지만 완료되지 않은 가장 최근 run 디렉터리 (없으면 None)."""
    results = Path(cfg.results_dir)
    if not results.exists():
        return None
    pat = re.compile(rf"^\d{{8}}T\d{{6}}Z_{re.escape(_safe(cfg.name))}(-\d+)?$")
    for p in sorted((p for p in results.iterdir() if p.is_dir() and pat.match(p.name)),
                    key=lambda p: p.name, reverse=True):
        st = read_status(p)
        if st is not None and st.get("state") != "complete" and _same_config(p, cfg):
            return p
    return None


def _resolve_run_dir(cfg: MatrixConfig, resume: str | Path) -> Path:
    p = Path(resume)
    if not p.exists():
        p = Path(cfg.results_dir) / str(resume)
    if not (p / "config.yaml").exists():
        raise ValueError(f"이어서 실행할 run을 찾을 수 없습니다: {resume}")
    if not _same_config(p, cfg):
        raise ValueError(f"run {p.name}의 설정(config.yaml)이 현재 설정과 다릅니다. "
                         "이어하기는 같은 설정에서만 가능합니다 (새로 시작하려면 --fresh)")
    return p


def _fmt_duration(seconds: float) -> str:
    s = int(round(max(seconds, 0.0)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


class _RunLog:
    """stdout(verbose일 때)과 run 디렉터리의 run.log(항상, 시각 포함, 덧붙임)에 같은 줄을 남긴다."""

    def __init__(self, path: Path, verbose: bool):
        self.path, self.verbose = path, verbose

    def __call__(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(f"{stamp} {msg}\n")


# ---------------------------------------------------------------------------
# 실행기
# ---------------------------------------------------------------------------
@dataclass
class MatrixRun:
    run_id: str
    run_dir: Path
    matrix: pd.DataFrame
    errors: list[dict[str, Any]]
    jobs: int = 1
    resumed: bool = False
    skipped: int = 0              # 이어하기로 건너뛴 (이미 완료된) 조합 수

    @property
    def matrix_path(self) -> Path:
        return self.run_dir / "matrix.parquet"


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def _new_run_dir(results_dir: Path, name: str) -> tuple[str, Path]:
    base = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{_safe(name)}"
    run_id, n = base, 1
    while (results_dir / run_id).exists():
        n += 1
        run_id = f"{base}-{n}"
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True)
    return run_id, run_dir


def read_oos_returns(run_dir: str | Path, oos_returns_path: str) -> pd.Series:
    """matrix.parquet의 oos_returns_path(run 디렉터리 기준 상대 경로)를 Series로 읽는다."""
    return pd.read_parquet(Path(run_dir) / oos_returns_path)["ret"]


def _empty_matrix() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="int64" if c == "n_windows" else
                                      "object" if c in ("run_id", "strategy", "symbol", "interval",
                                                        "oos_returns_path") else "float64")
                         for c in MATRIX_COLUMNS})


def run_matrix(cfg: MatrixConfig, workers: int | None = None, db_path: str | Path | None = None,
               verbose: bool = True, *, jobs: int | None = None,
               resume: str | Path | None = None) -> MatrixRun:
    """모든 (전략, 종목, 간격) 조합을 워크포워드로 실행하고 결과를 저장한다.

    jobs: 병렬 프로세스 수 (workers는 같은 뜻의 이전 이름, jobs 우선). None이면 설정의 workers →
          `default_jobs()` (CPU 코어 수 - 2). 1 이하면 현재 프로세스에서 순차 실행.
    resume: None → 항상 새 run.
            "auto" → 같은 이름·같은 설정의 미완료 run이 있으면 이어서, 없으면 새 run.
            run_id 또는 run 디렉터리 → 그 run을 이어서 (설정이 다르면 ValueError).
            이어하기는 combos/에 기록된 완료 조합을 건너뛰고 나머지만 실행한 뒤 matrix.parquet을 다시 만든다.
    데이터는 메인 프로세스에서 (종목, 간격)마다 한 번만 로드하고 (실행할 조합이 남은 것만), 워커에는 풀
    initializer로 한 번만 전달한다 (캐시 파일 동시 쓰기 방지 + 조합마다 데이터 재전송 없음).
    진행 상황(완료 조합 수 / 전체, 경과, 예상 남은 시간)을 조합이 끝날 때마다 로그로 남긴다.
    """
    run_dir: Path | None = None
    if resume == "auto":
        run_dir = find_resumable_run(cfg)
    elif resume is not None:
        run_dir = _resolve_run_dir(cfg, resume)
    resumed = run_dir is not None
    if run_dir is not None:
        run_id = run_dir.name
    else:
        run_id, run_dir = _new_run_dir(Path(cfg.results_dir), cfg.name)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.raw, allow_unicode=True, sort_keys=False),
                                             encoding="utf-8")
    (run_dir / COMBO_DIR).mkdir(exist_ok=True)
    log = _RunLog(run_dir / RUN_LOG, verbose)
    costs = {"fee_bps": cfg.fee_bps, "slippage_bps": cfg.slippage_bps,
             "holding_cost_annual": cfg.holding_cost_annual, "holding_cost_side": cfg.holding_cost_side}

    # 전체 조합 (idx는 설정 순서로 결정적 — 이어하기에서도 같은 값)
    combos: list[dict[str, Any]] = []
    for symbol in cfg.symbols:
        for interval in cfg.intervals:
            for spec in cfg.strategies:
                combos.append({"idx": len(combos) + 1, "strategy": spec.name, "symbol": symbol,
                               "interval": interval, "spec": spec})
    total = len(combos)
    done = _load_done(run_dir) if resumed else {}
    pending = [c for c in combos if (c["strategy"], c["symbol"], c["interval"]) not in done]
    skipped = total - len(pending)

    # 데이터: 실행할 조합이 남은 (종목, 간격)만, 각각 한 번
    datasets: dict[tuple[str, str], tuple[pd.DataFrame, pd.Series | None, float]] = {}
    load_errors: dict[tuple[str, str], dict[str, str]] = {}
    for pair in dict.fromkeys((c["symbol"], c["interval"]) for c in pending):
        symbol, interval = pair
        try:
            df = load_series(cfg, symbol, interval)
            ppy = infer_periods_per_year(df.index, cfg.asset_market, interval)
            datasets[pair] = (df, load_funding(cfg, symbol, df, interval), ppy)
        except Exception as e:  # noqa: BLE001
            load_errors[pair] = {"stage": "data", "error": f"{type(e).__name__}: {e}",
                                 "traceback": traceback.format_exc()}

    errors: list[dict[str, Any]] = []      # 이번 실행에서 생긴, 완료로 기록하지 않는 실패 (data/worker)
    tasks: list[dict[str, Any]] = []
    for c in pending:
        key = {k: c[k] for k in ("idx", "strategy", "symbol", "interval")}
        pair = (c["symbol"], c["interval"])
        if pair in load_errors:
            errors.append({**key, **load_errors[pair]})
            continue
        rel = f"oos_returns/{_combo_name(c['idx'], c['strategy'], c['symbol'], c['interval'])}.parquet"
        tasks.append({**key, "spec": c["spec"], "market": cfg.asset_market, "costs": costs,
                      "execution": cfg.execution,
                      "max_leverage": cfg.max_leverage, "train_days": cfg.train_days, "test_days": cfg.test_days,
                      "oos_rel": rel, "oos_abs": str(run_dir / rel)})

    n_jobs = jobs if jobs is not None else workers if workers is not None else (cfg.workers or default_jobs())
    n_jobs = max(1, min(n_jobs, len(tasks) or 1))
    if resumed:
        log(f"[research] 이어하기: run_id={run_id} · 완료된 조합 {skipped}/{total}개 건너뜀")
    log(f"[research] run_id={run_id} · 조합 {total}개 (실행 {len(tasks)}, 이미 완료 {skipped}, "
        f"데이터 실패 {len(errors)}) · jobs={n_jobs} · 로드한 데이터 {len(datasets)}개 (종목×간격)")
    for e in errors:
        log(f"  [실패] {e['strategy']} · {e['symbol']} · {e['interval']} (data): {e['error']}")

    by_idx = {t["idx"]: t for t in tasks}
    processed = skipped + len(errors)
    n_failed = sum(1 for r in done.values() if not r.get("ok")) + len(errors)
    _write_status(run_dir, run_id, "running", processed, total, n_failed)
    t0 = time.monotonic()
    finished = 0

    def handle(r: dict[str, Any]) -> None:
        nonlocal processed, finished, n_failed
        finished += 1
        processed += 1
        t = by_idx[r["idx"]]
        name = _combo_name(r["idx"], r["strategy"], r["symbol"], r["interval"])
        if r["ok"]:
            rec = {**r, "oos_rel": t["oos_rel"]}
            _write_json_atomic(run_dir / COMBO_DIR / f"{name}.json", rec)
            done[(r["strategy"], r["symbol"], r["interval"])] = rec
            m = r["metrics"]
            record_run(RunRecord(
                command="walkforward", strategy=r["strategy"],
                params={"base": t["spec"].params, "windows": r["n_windows"], "selected_per_window": r["selected"],
                        "matrix_run_id": run_id},
                grid=r["grid"], source=cfg.source_label, symbol=r["symbol"], metrics=m, interval=r["interval"],
                start_date=pd.Timestamp(r["oos_start"]).strftime("%Y-%m-%d"),
                end_date=pd.Timestamp(r["oos_end"]).strftime("%Y-%m-%d"),
                fee_bps=cfg.fee_bps, slippage_bps=cfg.slippage_bps, holding_cost_annual=cfg.holding_cost_annual,
                holding_cost_side=cfg.holding_cost_side, report_path=str(run_dir / "matrix.parquet"),
            ), db_path)
            state = "ok"
        else:
            n_failed += 1
            err = {k: r[k] for k in ERROR_KEYS}
            if r["stage"] in PERSISTED_ERROR_STAGES:
                _write_json_atomic(run_dir / COMBO_DIR / f"{name}.json", {**err, "ok": False})
                done[(r["strategy"], r["symbol"], r["interval"])] = {**err, "ok": False}
            else:
                errors.append(err)
            state = "실패"
        elapsed = time.monotonic() - t0
        eta = elapsed / finished * (len(tasks) - finished)
        log(f"[진행] {processed}/{total} ({100 * processed / total:.0f}%) · {state} {r['strategy']} · "
            f"{r['symbol']} · {r['interval']} · 경과 {_fmt_duration(elapsed)} · 남은 시간 약 {_fmt_duration(eta)}"
            + ("" if r["ok"] else f" · {r['error']}"))
        _write_status(run_dir, run_id, "running", processed, total, n_failed)

    if n_jobs <= 1:
        _init_worker(datasets)
        try:
            for t in tasks:
                handle(_run_combo(t))
        finally:
            _init_worker({})
    else:
        # spawn: 플랫폼(Windows/Linux) 간 동작을 맞추고 fork 시 상속 상태 문제를 피한다.
        # 데이터는 initializer로 워커마다 한 번만 전달한다.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=get_context("spawn"),
                                 initializer=_init_worker, initargs=(datasets,)) as ex:
            futs = {ex.submit(_run_combo, t): t for t in tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:  # noqa: BLE001 - 워커 프로세스 자체가 죽은 경우 (이어하기 때 재시도)
                    r = {**{k: t[k] for k in ("idx", "strategy", "symbol", "interval")}, "ok": False,
                         "stage": "worker", "error": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()}
                handle(r)

    # 결과 조립: 이전 실행분 + 이번 실행분 (idx 순)
    records = sorted(done.values(), key=lambda rec: rec["idx"])
    rows = []
    for rec in records:
        if not rec.get("ok"):
            errors.append({k: rec[k] for k in ERROR_KEYS})
            continue
        m = rec["metrics"]
        rows.append({
            "run_id": run_id, "strategy": rec["strategy"], "symbol": rec["symbol"], "interval": rec["interval"],
            "n_windows": rec["n_windows"],
            "oos_sharpe": m.get("sharpe", np.nan), "oos_cagr": m.get("cagr", np.nan),
            "oos_mdd": m.get("max_drawdown", np.nan), "oos_trades": m.get("n_trades", np.nan),
            "is_sharpe": rec["is_sharpe"], "cost_bps": cfg.cost_bps, "oos_returns_path": rec["oos_rel"],
        })

    matrix = pd.DataFrame(rows, columns=list(MATRIX_COLUMNS)) if rows else _empty_matrix()
    if rows:
        matrix = matrix.astype({"n_windows": "int64", "oos_sharpe": "float64", "oos_cagr": "float64",
                                "oos_mdd": "float64", "oos_trades": "float64", "is_sharpe": "float64",
                                "cost_bps": "float64"})
    matrix.to_parquet(run_dir / "matrix.parquet", index=False)
    errors.sort(key=lambda e: e["idx"])
    (run_dir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    # data/worker 실패가 남아 있으면 이어하기로 재시도할 수 있도록 complete로 표시하지 않는다
    retryable = [e for e in errors if e["stage"] not in PERSISTED_ERROR_STAGES]
    _write_status(run_dir, run_id, "incomplete" if retryable else "complete", processed, total, len(errors))
    log(f"[research] 완료: 성공 {len(rows)} / 실패 {len(errors)} · 이번 실행 {finished}개 "
        f"{_fmt_duration(time.monotonic() - t0)} · 비용 편도 {cfg.cost_bps:g}bps "
        f"(fee {cfg.fee_bps:g} + slip {cfg.slippage_bps:g}), 보유비용 연 {cfg.holding_cost_annual * 100:g}% "
        f"({cfg.holding_cost_side}) · 펀딩비 {'실데이터' if cfg.funding == 'auto' else '없음'} · 결과: {run_dir}")
    if retryable:
        log(f"[research] 재시도 가능한 실패 {len(retryable)}개 (data/worker/resource) — "
            "같은 명령으로 다시 실행하면 이어서 재시도")
    return MatrixRun(run_id, run_dir, matrix, errors, jobs=n_jobs, resumed=resumed, skipped=skipped)


# ---------------------------------------------------------------------------
# CLI:  python -m quant.research.matrix --config research/configs/example.yaml --jobs 4
#       (python run.py research 와 같은 인자)
# ---------------------------------------------------------------------------
def add_cli_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="YAML 설정 경로, 예: research/configs/example.yaml")
    p.add_argument("--jobs", "--workers", dest="jobs", type=int,
                   help=f"병렬 프로세스 수 (기본: 설정의 workers → CPU 코어 수 - 2 = {default_jobs()}, "
                        "1이면 순차). --workers는 이전 이름")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", metavar="RUN_ID",
                   help="이 run을 이어서 실행 (run_id 또는 run 디렉터리). "
                        "생략하면 같은 설정의 미완료 run을 자동으로 이어서 실행")
    g.add_argument("--fresh", action="store_true", help="미완료 run이 있어도 새 run으로 시작")


def resume_mode(args: argparse.Namespace) -> str | None:
    """CLI 인자 → run_matrix(resume=...) 값. 기본은 'auto' (같은 설정의 미완료 run 이어하기)."""
    if getattr(args, "fresh", False):
        return None
    return getattr(args, "resume", None) or "auto"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m quant.research.matrix",
                                     description="전략 × 종목 × 봉간격 매트릭스 워크포워드 (YAML 설정, 병렬, 이어하기)")
    add_cli_arguments(parser)
    args = parser.parse_args(argv)
    # `python -m`으로 실행해도 워커가 pickle하는 함수가 패키지 모듈을 가리키도록 패키지 경로로 다시 import
    from quant.research import matrix as mx

    try:
        cfg = mx.load_config(args.config)
        run = mx.run_matrix(cfg, jobs=args.jobs, resume=resume_mode(args))
    except ValueError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2
    print(f"matrix: {run.matrix_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
