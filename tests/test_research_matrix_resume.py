"""리서치 매트릭스 --jobs · 이어하기 · 데이터 1회 로드 · 진행 로그 테스트 (합성 데이터만 사용)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import run as cli
from quant.research import matrix as mx
from quant.research.matrix import (
    MATRIX_COLUMNS,
    default_jobs,
    find_resumable_run,
    load_config,
    read_oos_returns,
    read_status,
    run_matrix,
)
from quant.tracking import history

COLS = [c for c in MATRIX_COLUMNS if c != "run_id"]


def base_config(tmp_path: Path, **overrides) -> dict:
    uni = tmp_path / "uni.txt"
    uni.write_text("AAA\nBBB\n", encoding="utf-8")
    cfg = {
        "name": "resume",
        "universe": str(uni),
        "data": {"source": "synthetic", "market": "crypto", "bars": 500, "seed": 3},
        "intervals": ["1d"],
        "walkforward": {"train_days": 150, "test_days": 90},
        "costs": {"fee_bps": 4, "slippage_bps": 1, "holding_cost_annual": 0.1, "holding_cost_side": "both"},
        "strategies": [{"name": "sma_cross", "param_grid": {"fast": [5, 10], "slow": [30]}},
                       {"name": "rsi_reversion", "param_grid": {"period": [7, 14]}}],
        "workers": 1,
        "results_dir": str(tmp_path / "results"),
    }
    cfg.update(overrides)
    return cfg


def write_config(tmp_path: Path, cfg: dict, name: str = "cfg.yaml") -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def interrupt_after(monkeypatch, n_ok: int) -> None:
    """순차 실행에서 n_ok개 조합이 끝난 뒤 (n_ok+1)번째 조합에서 강제 종료(KeyboardInterrupt)를 흉내 낸다."""
    real = mx._run_combo
    calls = {"n": 0}

    def flaky(task):
        calls["n"] += 1
        if calls["n"] > n_ok:
            raise KeyboardInterrupt
        return real(task)

    monkeypatch.setattr(mx, "_run_combo", flaky)


def count_calls(monkeypatch, name: str) -> list:
    real = getattr(mx, name)
    seen: list = []

    def wrapper(*args, **kwargs):
        seen.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(mx, name, wrapper)
    return seen


def start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2) -> Path:
    real = mx._run_combo
    interrupt_after(monkeypatch, n_ok)
    with pytest.raises(KeyboardInterrupt):
        run_matrix(cfg, verbose=False)
    # monkeypatch.undo()는 conftest의 results.db 격리(setenv)까지 되돌리므로 _run_combo만 복원한다
    monkeypatch.setattr(mx, "_run_combo", real)
    (run_dir,) = list(Path(cfg.results_dir).iterdir())
    return run_dir


# ---------------------------------------------------------------------------
# --jobs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cpus, expected", [(12, 10), (4, 2), (3, 1), (2, 1), (1, 1), (None, 1)])
def test_default_jobs_is_cpu_minus_two(monkeypatch, cpus, expected):
    monkeypatch.setattr(mx.os, "cpu_count", lambda: cpus)
    assert default_jobs() == expected


def test_jobs_precedence(tmp_path, monkeypatch):
    raw = base_config(tmp_path)
    raw.pop("workers")
    cfg = load_config(write_config(tmp_path, raw))
    monkeypatch.setattr(mx, "default_jobs", lambda: 1)
    assert run_matrix(cfg, verbose=False).jobs == 1          # 설정에 workers 없음 → default_jobs()
    assert run_matrix(cfg, verbose=False, jobs=1, workers=3).jobs == 1  # jobs 우선
    cfg3 = load_config(write_config(tmp_path, base_config(tmp_path, workers=1)))
    assert run_matrix(cfg3, verbose=False).jobs == 1


# ---------------------------------------------------------------------------
# 이어하기
# ---------------------------------------------------------------------------
def test_interrupted_run_leaves_resumable_state(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2)
    st = read_status(run_dir)
    assert st["state"] == "running" and st["done"] == 2 and st["total"] == 4
    assert len(list((run_dir / mx.COMBO_DIR).glob("*.json"))) == 2
    assert not (run_dir / "matrix.parquet").exists()
    assert find_resumable_run(cfg) == run_dir


@pytest.mark.parametrize("jobs", [1, 2])
def test_resume_skips_done_combos_and_matches_full_run(tmp_path, monkeypatch, jobs):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2)

    # 병렬은 워커가 _run_combo를 pickle하므로 호출 수는 순차 실행에서만 센다
    calls = count_calls(monkeypatch, "_run_combo") if jobs == 1 else []
    run = run_matrix(cfg, verbose=False, jobs=jobs, resume="auto")
    assert run.resumed and run.run_id == run_dir.name and run.skipped == 2
    if jobs == 1:
        assert len(calls) == 2  # 남은 조합만 실행
    assert read_status(run_dir)["state"] == "complete"
    assert len(run.matrix) == 4 and not run.errors

    full_cfg = load_config(write_config(tmp_path, base_config(tmp_path, results_dir=str(tmp_path / "full"))))
    full = run_matrix(full_cfg, verbose=False)
    pd.testing.assert_frame_equal(run.matrix[COLS].reset_index(drop=True), full.matrix[COLS].reset_index(drop=True))
    for a, b in zip(run.matrix["oos_returns_path"], full.matrix["oos_returns_path"], strict=True):
        np.testing.assert_allclose(read_oos_returns(run.run_dir, a).to_numpy(),
                                   read_oos_returns(full.run_dir, b).to_numpy())
    log = (run_dir / mx.RUN_LOG).read_text(encoding="utf-8")
    assert "이어하기" in log and "완료된 조합 2/4개 건너뜀" in log


def test_resume_does_not_duplicate_db_rows(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2)
    assert len(history(top=100, commands=("walkforward",))) == 2
    run_matrix(cfg, verbose=False, resume=run_dir.name)
    h = history(top=100, commands=("walkforward",))
    assert len(h) == 4
    assert all(json.loads(p)["matrix_run_id"] == run_dir.name for p in h["params_json"])


def test_resume_of_complete_run_runs_nothing(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    first = run_matrix(cfg, verbose=False)
    calls = count_calls(monkeypatch, "_run_combo")
    again = run_matrix(cfg, verbose=False, resume=first.run_id)
    assert calls == [] and again.skipped == 4
    pd.testing.assert_frame_equal(again.matrix, first.matrix)


def test_auto_resume_starts_new_run_when_latest_is_complete(tmp_path):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    a = run_matrix(cfg, verbose=False, resume="auto")
    b = run_matrix(cfg, verbose=False, resume="auto")
    assert a.run_id != b.run_id and not b.resumed


def test_resume_requires_same_config(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=1)
    raw = base_config(tmp_path)
    raw["costs"]["fee_bps"] = 8
    changed = load_config(write_config(tmp_path, raw, "changed.yaml"))
    assert find_resumable_run(changed) is None
    with pytest.raises(ValueError, match="설정"):
        run_matrix(changed, verbose=False, resume=run_dir.name)
    other = run_matrix(changed, verbose=False, resume="auto")  # 맞는 run이 없으면 새 run
    assert other.run_id != run_dir.name and not other.resumed


def test_workers_change_does_not_block_resume(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=1)
    cfg2 = load_config(write_config(tmp_path, base_config(tmp_path, workers=2), "w2.yaml"))
    assert find_resumable_run(cfg2) == run_dir


def test_unknown_resume_target_is_error(tmp_path):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    with pytest.raises(ValueError, match="찾을 수 없습니다"):
        run_matrix(cfg, verbose=False, resume="20000101T000000Z_nope")


def test_data_failure_is_retried_on_resume(tmp_path, monkeypatch):
    real = mx.load_series

    def flaky(cfg, symbol, interval):
        if symbol == "BBB":
            raise RuntimeError("network down")
        return real(cfg, symbol, interval)

    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    monkeypatch.setattr(mx, "load_series", flaky)
    first = run_matrix(cfg, verbose=False, resume="auto")
    assert {e["stage"] for e in first.errors} == {"data"} and len(first.matrix) == 2
    assert read_status(first.run_dir)["state"] == "incomplete"
    monkeypatch.setattr(mx, "load_series", real)  # undo()는 results.db 격리까지 되돌리므로 쓰지 않는다

    calls = count_calls(monkeypatch, "_run_combo")
    second = run_matrix(cfg, verbose=False, resume="auto")
    assert second.run_id == first.run_id and len(calls) == 2
    assert len(second.matrix) == 4 and not second.errors
    assert read_status(second.run_dir)["state"] == "complete"


@pytest.mark.parametrize("where, exc", [
    ("walk_forward", MemoryError("unable to allocate")),          # 병렬 부하 중 메모리 부족
    ("to_parquet", PermissionError(13, "file locked by scanner")),  # OSError: 백신/인덱서 파일 잠금
    ("to_parquet", OSError(28, "No space left on device")),       # OSError: 디스크 부족
])
def test_resource_failure_is_retried_on_resume(tmp_path, monkeypatch, where, exc):
    """MemoryError/OSError는 일시적 실패(stage=resource) → 완료로 기록하지 않고 다음 실행에서 재시도한다."""
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    target = ("sma_cross", "BBB")

    if where == "walk_forward":
        real = mx.walk_forward

        def flaky(df, strategy_name, *args, **kwargs):
            if strategy_name == target[0] and df is mx._DATASETS[(target[1], "1d")][0]:
                raise exc
            return real(df, strategy_name, *args, **kwargs)

        monkeypatch.setattr(mx, "walk_forward", flaky)
        restore = (mx, "walk_forward", real)
    else:
        real = pd.DataFrame.to_parquet

        def flaky(self, path, *args, **kwargs):
            if f"_{target[0]}_{target[1]}_" in Path(path).name:
                raise exc
            return real(self, path, *args, **kwargs)

        monkeypatch.setattr(pd.DataFrame, "to_parquet", flaky)
        restore = (pd.DataFrame, "to_parquet", real)

    first = run_matrix(cfg, verbose=False, resume="auto")
    assert [(e["strategy"], e["symbol"], e["stage"]) for e in first.errors] == [(*target, "resource")]
    assert type(exc).__name__ in first.errors[0]["error"]
    assert len(first.matrix) == 3
    assert read_status(first.run_dir)["state"] == "incomplete"  # 같은 명령을 다시 돌리면 이어하기 대상
    assert not any(f"_{target[0]}_{target[1]}_" in p.name for p in (first.run_dir / mx.COMBO_DIR).glob("*.json"))
    assert "재시도 가능한 실패 1개" in (first.run_dir / mx.RUN_LOG).read_text(encoding="utf-8")

    monkeypatch.setattr(*restore)  # 일시적 원인 해소 (undo()는 results.db 격리까지 되돌리므로 쓰지 않는다)
    calls = count_calls(monkeypatch, "_run_combo")
    second = run_matrix(cfg, verbose=False, resume="auto")
    assert second.run_id == first.run_id and second.resumed
    assert [(t[0]["strategy"], t[0]["symbol"]) for t in calls] == [target]  # 실패한 조합만 재실행
    assert len(second.matrix) == 4 and not second.errors
    assert read_status(second.run_dir)["state"] == "complete"


def test_non_resource_exception_stays_final(tmp_path, monkeypatch):
    """일반 예외(전략/데이터 로직 실패)는 기존대로 walkforward 단계 실패로 완료 기록된다."""
    real = mx.walk_forward

    def broken(df, strategy_name, *args, **kwargs):
        if strategy_name == "rsi_reversion":
            raise ValueError("deterministic bug")
        return real(df, strategy_name, *args, **kwargs)

    monkeypatch.setattr(mx, "walk_forward", broken)
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run = run_matrix(cfg, verbose=False, resume="auto")
    assert {e["stage"] for e in run.errors} == {"walkforward"} and len(run.errors) == 2
    assert read_status(run.run_dir)["state"] == "complete"


def test_walkforward_failure_is_final_and_not_retried(tmp_path, monkeypatch):
    raw = base_config(tmp_path, intervals=["1d", "1h"])  # 1h × 500바: 학습 창 부족 → walkforward 실패
    cfg = load_config(write_config(tmp_path, raw))
    first = run_matrix(cfg, verbose=False)
    assert read_status(first.run_dir)["state"] == "complete"
    calls = count_calls(monkeypatch, "_run_combo")
    again = run_matrix(cfg, verbose=False, resume=first.run_id)
    assert calls == []
    assert [e["interval"] for e in again.errors] == ["1h"] * 4
    assert all(e["stage"] == "walkforward" for e in again.errors)


# ---------------------------------------------------------------------------
# 데이터 1회 로드
# ---------------------------------------------------------------------------
def test_data_loaded_once_per_symbol_interval(tmp_path, monkeypatch):
    raw = base_config(tmp_path, intervals=["1d", "4h"])
    raw["data"]["bars"] = 1500
    loads = count_calls(monkeypatch, "load_series")
    run_matrix(load_config(write_config(tmp_path, raw)), verbose=False)
    assert sorted((a[1], a[2]) for a in loads) == [("AAA", "1d"), ("AAA", "4h"), ("BBB", "1d"), ("BBB", "4h")]


def test_resume_loads_only_pending_data(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2)  # AAA의 두 전략 완료
    loads = count_calls(monkeypatch, "load_series")
    run_matrix(cfg, verbose=False, resume="auto")
    assert [(a[1], a[2]) for a in loads] == [("BBB", "1d")]


def test_tasks_carry_keys_not_data(tmp_path, monkeypatch):
    real = mx._run_combo
    seen = []

    def spy(task):
        seen.append(task)
        assert "data" not in task and "funding" not in task
        assert all(not isinstance(v, (pd.DataFrame, pd.Series)) for v in task.values())
        assert (task["symbol"], task["interval"]) in mx._DATASETS
        return real(task)

    monkeypatch.setattr(mx, "_run_combo", spy)
    run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    assert len(seen) == 4
    assert mx._DATASETS == {}  # 순차 실행 후 정리


# ---------------------------------------------------------------------------
# 진행 로그
# ---------------------------------------------------------------------------
def test_progress_log(tmp_path, capsys):
    run = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=True)
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("[진행]")]
    assert [ln.split(" ")[1] for ln in lines] == ["1/4", "2/4", "3/4", "4/4"]
    assert all("경과" in ln and "남은 시간 약" in ln for ln in lines)
    assert "남은 시간 약 0m00s" in lines[-1]
    log = (run.run_dir / mx.RUN_LOG).read_text(encoding="utf-8")
    assert log.count("[진행]") == 4 and "[research] 완료" in log


def test_quiet_run_still_writes_run_log(tmp_path, capsys):
    run = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    assert capsys.readouterr().out == ""
    assert (run.run_dir / mx.RUN_LOG).read_text(encoding="utf-8").count("[진행]") == 4


def test_fmt_duration():
    assert mx._fmt_duration(0) == "0m00s"
    assert mx._fmt_duration(75.4) == "1m15s"
    assert mx._fmt_duration(3 * 3600 + 61) == "3h01m01s"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_resumes_by_default_and_fresh_starts_new(tmp_path, monkeypatch):
    p = write_config(tmp_path, base_config(tmp_path))
    cfg = load_config(p)
    run_dir = start_interrupted(tmp_path, monkeypatch, cfg, n_ok=2)
    out = cli.main(["research", "--config", str(p), "--jobs", "1"])
    assert Path(out).parent == run_dir and read_status(run_dir)["state"] == "complete"
    out2 = cli.main(["research", "--config", str(p), "--jobs", "1", "--fresh"])
    assert Path(out2).parent != run_dir


def test_cli_resume_mismatch_is_config_error(tmp_path, monkeypatch):
    p = write_config(tmp_path, base_config(tmp_path))
    run_dir = start_interrupted(tmp_path, monkeypatch, load_config(p), n_ok=1)
    raw = base_config(tmp_path)
    raw["costs"]["fee_bps"] = 9
    p2 = write_config(tmp_path, raw, "other.yaml")
    with pytest.raises(SystemExit, match="설정 오류"):
        cli.main(["research", "--config", str(p2), "--jobs", "1", "--resume", run_dir.name])


def test_module_main(tmp_path, capsys):
    p = write_config(tmp_path, base_config(tmp_path))
    assert mx.main(["--config", str(p), "--jobs", "1"]) == 0
    assert "matrix:" in capsys.readouterr().out
    assert mx.main(["--config", str(tmp_path / "missing.yaml"), "--jobs", "1"]) == 2
