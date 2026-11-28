"""리서치 매트릭스 실행 결과 → 커밋용 요약 CSV.

`research/results/<run_id>/`(matrix.parquet + errors.json, .gitignore 대상)를 읽어
`research/summary/<run_id>.csv`로 쓴다. 성공 조합은 matrix.parquet의 지표를 그대로 두고
(로컬 경로인 oos_returns_path만 제외), 실패 조합은 status=failed와 실패 단계/메시지로 덧붙인다.
성과 해석이나 필터링은 하지 않는다.

예) ::

    python scripts/summarize_matrix.py research/results/20261128T010203Z_crypto_1d
    python scripts/summarize_matrix.py research/results/* --out-dir research/summary
"""

# ruff: noqa: E402  (스크립트를 `python scripts/...`로 직접 실행할 때 프로젝트 루트를 sys.path에 추가)

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from quant.research.matrix import MATRIX_COLUMNS
from quant.tracking import ROOT_DIR

DEFAULT_OUT_DIR = ROOT_DIR / "research" / "summary"
KEY_COLUMNS = ("run_id", "strategy", "symbol", "interval")
METRIC_COLUMNS = tuple(c for c in MATRIX_COLUMNS if c not in KEY_COLUMNS and c != "oos_returns_path")
SUMMARY_COLUMNS = (*KEY_COLUMNS, "status", *METRIC_COLUMNS, "error_stage", "error")


def summarize_run(run_dir: str | Path) -> pd.DataFrame:
    """run 디렉터리 → 요약 표 (조합당 한 행, 성공 + 실패). 정렬: strategy, symbol, interval."""
    run_dir = Path(run_dir)
    matrix_path = run_dir / "matrix.parquet"
    if not matrix_path.exists():
        raise ValueError(f"matrix.parquet이 없습니다: {run_dir}")
    matrix = pd.read_parquet(matrix_path)
    missing = [c for c in MATRIX_COLUMNS if c not in matrix.columns]
    if missing:
        raise ValueError(f"matrix.parquet 스키마가 다릅니다 (누락: {missing}): {matrix_path}")
    run_id = run_dir.name

    ok = matrix.drop(columns=["oos_returns_path"]).assign(status="ok", error_stage="", error="")
    errors_path = run_dir / "errors.json"
    errors = json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.exists() else []
    failed = pd.DataFrame([{"run_id": run_id, "strategy": e["strategy"], "symbol": e["symbol"],
                            "interval": e["interval"], "status": "failed",
                            "error_stage": e.get("stage", ""),
                            "error": str(e.get("error", "")).replace("\n", " ")} for e in errors],
                          columns=list(KEY_COLUMNS) + ["status", "error_stage", "error"])

    frames = [f for f in (ok, failed) if not f.empty]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    out = out.reindex(columns=list(SUMMARY_COLUMNS))
    return out.sort_values(["strategy", "symbol", "interval"], kind="stable").reset_index(drop=True)


def write_summary(run_dir: str | Path, out_dir: str | Path = DEFAULT_OUT_DIR) -> Path:
    """요약 CSV를 out_dir/<run_id>.csv로 쓰고 경로를 돌려준다."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_dir.name}.csv"
    summarize_run(run_dir).to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="리서치 매트릭스 run → research/summary/<run_id>.csv")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="research/results/<run_id> 디렉터리")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="출력 디렉터리")
    args = parser.parse_args(argv)
    status = 0
    for run_dir in args.run_dirs:
        try:
            path = write_summary(run_dir, args.out_dir)
        except ValueError as e:
            print(f"[오류] {e}", file=sys.stderr)
            status = 1
            continue
        df = pd.read_csv(path)
        print(f"{path}  (성공 {int((df['status'] == 'ok').sum())}, 실패 {int((df['status'] == 'failed').sum())})")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
