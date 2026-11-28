"""실행 이력 저장/조회 (SQLite, 기본 파일: 저장소 루트의 results.db).

backtest / optimize / walkforward 한 번 실행할 때마다 한 행을 남긴다:
전략·파라미터·데이터 소스·종목·구간·비용 가정·주요 지표·리포트 경로.

- 경로 우선순위: 함수 인자 db_path > 환경변수 QUANT_RESULTS_DB > 기본 results.db
- 결과 파일은 .gitignore 대상이다 (커밋하지 않음).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT_DIR / "results.db"
DB_ENV_VAR = "QUANT_RESULTS_DB"

# 조회 정렬에 허용하는 컬럼 (SQL에 직접 끼워 넣으므로 화이트리스트로만 받는다)
METRIC_COLUMNS = ("total_return", "cagr", "annual_vol", "sharpe", "sortino", "max_drawdown",
                  "calmar", "exposure", "n_trades")
SORT_KEYS = METRIC_COLUMNS + ("created_at",)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at           TEXT NOT NULL,          -- UTC ISO-8601
    command              TEXT NOT NULL,          -- backtest | optimize | walkforward
    strategy             TEXT NOT NULL,
    params_json          TEXT NOT NULL,          -- 실제 사용한 (선택된) 파라미터
    grid_json            TEXT,                   -- optimize/walkforward 그리드 (해당 시)
    source               TEXT NOT NULL,          -- binance-futures, yfinance, csv, synthetic ...
    symbol               TEXT NOT NULL,          -- 종목 라벨 (다종목이면 "N tickers")
    interval             TEXT,
    start_date           TEXT,
    end_date             TEXT,
    fee_bps              REAL,
    slippage_bps         REAL,
    holding_cost_annual  REAL,
    holding_cost_side    TEXT,
    total_return         REAL,
    cagr                 REAL,
    annual_vol           REAL,
    sharpe               REAL,
    sortino              REAL,
    max_drawdown         REAL,
    calmar               REAL,
    exposure             REAL,
    n_trades             REAL,
    metrics_json         TEXT NOT NULL,          -- 전체 지표 dict
    report_path         TEXT
)
"""


@dataclass
class RunRecord:
    command: str
    strategy: str
    params: dict[str, Any]
    source: str
    symbol: str
    metrics: dict[str, float]
    grid: dict[str, list] | None = None
    interval: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    fee_bps: float | None = None
    slippage_bps: float | None = None
    holding_cost_annual: float | None = None
    holding_cost_side: str | None = None
    report_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env = os.environ.get(DB_ENV_VAR)
    return Path(env) if env else DEFAULT_DB


def _connect(db_path: str | Path | None) -> sqlite3.Connection:
    conn = sqlite3.connect(resolve_db_path(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def _num(v: Any) -> float | None:
    """NaN/inf는 SQLite에 넣지 않고 NULL로 둔다."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):  # numpy 스칼라
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def record_run(rec: RunRecord, db_path: str | Path | None = None) -> int:
    """실행 한 건을 저장하고 새 행 id를 반환한다."""
    m = {k: rec.metrics.get(k) for k in METRIC_COLUMNS}
    row = {
        "created_at": rec.created_at,
        "command": rec.command,
        "strategy": rec.strategy,
        "params_json": json.dumps(_json_safe(rec.params), ensure_ascii=False, sort_keys=True),
        "grid_json": json.dumps(_json_safe(rec.grid), ensure_ascii=False) if rec.grid is not None else None,
        "source": rec.source,
        "symbol": rec.symbol,
        "interval": rec.interval,
        "start_date": rec.start_date,
        "end_date": rec.end_date,
        "fee_bps": _num(rec.fee_bps),
        "slippage_bps": _num(rec.slippage_bps),
        "holding_cost_annual": _num(rec.holding_cost_annual),
        "holding_cost_side": rec.holding_cost_side,
        **{k: _num(v) for k, v in m.items()},
        "metrics_json": json.dumps(_json_safe(rec.metrics), ensure_ascii=False, sort_keys=True),
        "report_path": rec.report_path,
    }
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(f"INSERT INTO runs ({cols}) VALUES ({marks})", list(row.values()))
        return int(cur.lastrowid)


def history(top: int = 20, sort: str = "sharpe", db_path: str | Path | None = None) -> pd.DataFrame:
    """정렬 기준 내림차순 상위 top건. 결측 지표는 맨 뒤로 간다."""
    if sort not in SORT_KEYS:
        raise ValueError(f"지원하지 않는 정렬 키: {sort} (가능: {', '.join(SORT_KEYS)})")
    if top < 1:
        raise ValueError("--top은 1 이상이어야 합니다")
    sql = (f"SELECT * FROM runs ORDER BY {sort} DESC NULLS LAST, id DESC LIMIT ?")
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, (top,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])
