"""리서치 매트릭스: 전략 × 종목 × 봉간격 조합 전체에 워크포워드를 돌리는 실행기.

    python run.py research --config research/configs/example.yaml

설정(YAML) 예시는 `research/configs/example.yaml` 참고. 상대 경로(universe, results_dir)는 저장소 루트 기준이다.

출력 (research/results/<run_id>/):
    matrix.parquet   조합당 한 행. 스키마는 MATRIX_COLUMNS로 고정 (리포트가 의존하므로 변경 금지)
    oos_returns/     조합별 OOS 순수익률(비용 차감 후) parquet. 컬럼 "ret", 인덱스 "date"(UTC).
                     일봉 미만 간격은 UTC 일 단위로 복리 합산한 일수익률, 일봉 이상은 바 수익률 그대로.
    errors.json      실패한 조합 목록 (strategy/symbol/interval/stage/error/traceback)
    config.yaml      실행에 사용한 설정 사본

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
"""

from __future__ import annotations

import json
import math
import os
import re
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
from ..engine import BacktestConfig, infer_periods_per_year
from ..metrics import result_metrics
from ..strategies import REGISTRY
from ..tracking import ROOT_DIR, RunRecord, record_run
from . import walk_forward

__all__ = ["MATRIX_COLUMNS", "StrategySpec", "MatrixConfig", "MatrixRun", "load_config", "read_universe",
           "run_matrix", "read_oos_returns"]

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
        return base + ("+funding" if self.funding == "auto" else "")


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
def _run_combo(task: dict[str, Any]) -> dict[str, Any]:
    key = {k: task[k] for k in ("idx", "strategy", "symbol", "interval")}
    try:
        df: pd.DataFrame = task["data"]
        df.attrs["market"] = task["market"]
        df.attrs["periods_per_year"] = task["periods_per_year"]
        spec: StrategySpec = task["spec"]
        cls = REGISTRY[spec.name]
        grid = spec.param_grid or dict(cls.param_grid)
        constraint = spec.constraint if spec.constraint is not None else cls.param_constraint
        cfg = BacktestConfig(**task["costs"], max_leverage=task["max_leverage"], market=task["market"],
                             periods_per_year=task["periods_per_year"])
        wf = walk_forward(df, spec.name, grid, cfg, task["train_days"], task["test_days"], constraint,
                          spec.params, metric=SELECTION_METRIC, funding=task.get("funding"))
        m = result_metrics(wf.oos)
        out_path = Path(task["oos_abs"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        to_daily_returns(wf.oos.returns, task["interval"]).to_frame().to_parquet(out_path)
        is_col = wf.windows[f"is_{SELECTION_METRIC}"].astype(float)
        selected = [{k: row[f"param_{k}"] for k in grid} for row in wf.windows.to_dict("records")]
        return {**key, "ok": True, "metrics": m, "grid": grid, "selected": selected,
                "n_windows": int(len(wf.windows)),
                "is_sharpe": float(is_col.mean()) if is_col.notna().any() else math.nan,
                "oos_start": wf.oos.returns.index[0], "oos_end": wf.oos.returns.index[-1]}
    except Exception as e:  # noqa: BLE001 - 조합 단위 실패는 기록 후 건너뛴다
        return {**key, "ok": False, "stage": "walkforward", "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


# ---------------------------------------------------------------------------
# 실행기
# ---------------------------------------------------------------------------
@dataclass
class MatrixRun:
    run_id: str
    run_dir: Path
    matrix: pd.DataFrame
    errors: list[dict[str, Any]]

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
               verbose: bool = True) -> MatrixRun:
    """모든 (전략, 종목, 간격) 조합을 워크포워드로 실행하고 결과를 저장한다.

    workers: 프로세스 수 (None이면 cfg.workers → CPU 수). 1 이하면 현재 프로세스에서 순차 실행.
    데이터는 메인 프로세스에서 (종목, 간격)마다 한 번 로드한다 (캐시 파일 동시 쓰기 방지).
    """
    log = print if verbose else (lambda *a, **k: None)
    run_id, run_dir = _new_run_dir(Path(cfg.results_dir), cfg.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.raw, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    costs = {"fee_bps": cfg.fee_bps, "slippage_bps": cfg.slippage_bps,
             "holding_cost_annual": cfg.holding_cost_annual, "holding_cost_side": cfg.holding_cost_side}

    errors: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    idx = 0
    for symbol in cfg.symbols:
        for interval in cfg.intervals:
            try:
                df = load_series(cfg, symbol, interval)
                ppy = infer_periods_per_year(df.index, cfg.asset_market, interval)
                funding = load_funding(cfg, symbol, df, interval)
            except Exception as e:  # noqa: BLE001
                df = funding = None
                load_err = {"stage": "data", "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()}
            for spec in cfg.strategies:
                idx += 1
                key = {"idx": idx, "strategy": spec.name, "symbol": symbol, "interval": interval}
                if df is None:
                    errors.append({**key, **load_err})
                    continue
                rel = f"oos_returns/{idx:04d}_{_safe(spec.name)}_{_safe(symbol)}_{_safe(interval)}.parquet"
                tasks.append({**key, "spec": spec, "data": df, "funding": funding, "market": cfg.asset_market,
                              "periods_per_year": ppy, "costs": costs, "max_leverage": cfg.max_leverage,
                              "train_days": cfg.train_days, "test_days": cfg.test_days,
                              "oos_rel": rel, "oos_abs": str(run_dir / rel)})

    n_workers = workers if workers is not None else (cfg.workers or os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(tasks) or 1))
    log(f"[research] run_id={run_id} · 조합 {idx}개 (실행 {len(tasks)}, 데이터 실패 {len(errors)}) "
        f"· workers={n_workers}")

    results: list[dict[str, Any]] = []
    if n_workers <= 1:
        results = [_run_combo(t) for t in tasks]
    else:
        # spawn: 플랫폼(Windows/Linux) 간 동작을 맞추고 fork 시 상속 상태 문제를 피한다
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
            futs = {ex.submit(_run_combo, t): t for t in tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    results.append(fut.result())
                except Exception as e:  # noqa: BLE001 - 워커 프로세스 자체가 죽은 경우
                    results.append({**{k: t[k] for k in ("idx", "strategy", "symbol", "interval")}, "ok": False,
                                    "stage": "worker", "error": f"{type(e).__name__}: {e}",
                                    "traceback": traceback.format_exc()})
    by_idx = {t["idx"]: t for t in tasks}
    results.sort(key=lambda r: r["idx"])

    rows = []
    for r in results:
        if not r["ok"]:
            errors.append({k: r[k] for k in ("idx", "strategy", "symbol", "interval", "stage", "error",
                                              "traceback")})
            log(f"  [실패] {r['strategy']} · {r['symbol']} · {r['interval']}: {r['error']}")
            continue
        t, m = by_idx[r["idx"]], r["metrics"]
        rows.append({
            "run_id": run_id, "strategy": r["strategy"], "symbol": r["symbol"], "interval": r["interval"],
            "n_windows": r["n_windows"],
            "oos_sharpe": m.get("sharpe", np.nan), "oos_cagr": m.get("cagr", np.nan),
            "oos_mdd": m.get("max_drawdown", np.nan), "oos_trades": m.get("n_trades", np.nan),
            "is_sharpe": r["is_sharpe"], "cost_bps": cfg.cost_bps, "oos_returns_path": t["oos_rel"],
        })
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

    matrix = pd.DataFrame(rows, columns=list(MATRIX_COLUMNS)) if rows else _empty_matrix()
    if rows:
        matrix = matrix.astype({"n_windows": "int64", "oos_sharpe": "float64", "oos_cagr": "float64",
                                "oos_mdd": "float64", "oos_trades": "float64", "is_sharpe": "float64",
                                "cost_bps": "float64"})
    matrix.to_parquet(run_dir / "matrix.parquet", index=False)
    errors.sort(key=lambda e: e["idx"])
    (run_dir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[research] 완료: 성공 {len(rows)} / 실패 {len(errors)} · 비용 편도 {cfg.cost_bps:g}bps "
        f"(fee {cfg.fee_bps:g} + slip {cfg.slippage_bps:g}), 보유비용 연 {cfg.holding_cost_annual * 100:g}% "
        f"({cfg.holding_cost_side}) · 펀딩비 {'실데이터' if cfg.funding == 'auto' else '없음'} · 결과: {run_dir}")
    return MatrixRun(run_id, run_dir, matrix, errors)
