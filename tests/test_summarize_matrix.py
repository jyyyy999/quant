"""scripts/summarize_matrix.py 테스트 — 합성 데이터 매트릭스 실행 결과를 요약한다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from quant.research.matrix import load_config, run_matrix
from scripts.summarize_matrix import SUMMARY_COLUMNS, main, summarize_run, write_summary


def make_run(tmp_path: Path, intervals=("1d",)):
    uni = tmp_path / "uni.txt"
    uni.write_text("AAA\nBBB\n", encoding="utf-8")
    raw = {
        "name": "sum",
        "universe": str(uni),
        "data": {"source": "synthetic", "market": "crypto", "bars": 500, "seed": 3},
        "intervals": list(intervals),
        "walkforward": {"train_days": 150, "test_days": 90},
        "costs": {"fee_bps": 4, "slippage_bps": 1, "holding_cost_annual": 0.1},
        "strategies": [{"name": "sma_cross", "param_grid": {"fast": [5, 10], "slow": [30]}}],
        "workers": 1,
        "results_dir": str(tmp_path / "results"),
    }
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return run_matrix(load_config(p), verbose=False)


def test_summary_keeps_matrix_metrics_and_drops_paths(tmp_path):
    run = make_run(tmp_path)
    s = summarize_run(run.run_dir)
    assert tuple(s.columns) == SUMMARY_COLUMNS
    assert "oos_returns_path" not in s.columns
    assert len(s) == 2 and (s["status"] == "ok").all()
    m = run.matrix.sort_values(["strategy", "symbol", "interval"]).reset_index(drop=True)
    for c in ("oos_sharpe", "oos_cagr", "oos_mdd", "oos_trades", "is_sharpe", "cost_bps", "n_windows"):
        pd.testing.assert_series_equal(s[c], m[c], check_names=False, check_dtype=False)
    assert set(s["run_id"]) == {run.run_id}


def test_summary_includes_failed_combos(tmp_path):
    run = make_run(tmp_path, intervals=("1d", "1h"))  # 1h × 500바는 학습 창 부족 → 실패
    s = summarize_run(run.run_dir)
    failed = s[s["status"] == "failed"]
    assert len(failed) == 2 and set(failed["interval"]) == {"1h"}
    assert (failed["error_stage"] == "walkforward").all()
    assert failed["oos_sharpe"].isna().all()
    assert set(failed["run_id"]) == {run.run_id}


def test_write_summary_named_by_run_id(tmp_path):
    run = make_run(tmp_path)
    out = write_summary(run.run_dir, tmp_path / "summary")
    assert out == tmp_path / "summary" / f"{run.run_id}.csv"
    back = pd.read_csv(out)
    assert list(back.columns) == list(SUMMARY_COLUMNS) and len(back) == 2


def test_missing_matrix_is_error(tmp_path):
    with pytest.raises(ValueError, match="matrix.parquet"):
        summarize_run(tmp_path)
    assert main([str(tmp_path), "--out-dir", str(tmp_path / "s")]) == 1


def test_cli_writes_csv(tmp_path, capsys):
    run = make_run(tmp_path)
    assert main([str(run.run_dir), "--out-dir", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / f"{run.run_id}.csv").exists()
    assert "성공 2" in capsys.readouterr().out
