"""실행 이력 저장/조회 테스트. 모든 DB는 tmp_path의 임시 파일을 쓴다 (실제 results.db 미사용)."""

import sqlite3

import pandas as pd
import pytest

import run
from quant import tracking
from quant.tracking import DB_ENV_VAR, RunRecord, history, record_run


def _rec(strategy="sma_cross", sharpe=1.0, **over):
    metrics = {"total_return": 0.5, "cagr": 0.1, "annual_vol": 0.2, "sharpe": sharpe, "sortino": 1.1,
               "max_drawdown": -0.2, "calmar": 0.5, "exposure": 0.9, "n_trades": 12.0,
               "win_rate": 0.5, "profit_factor": 1.3, "avg_trade_return": 0.01}
    base = dict(command="backtest", strategy=strategy, params={"fast": 20, "slow": 100},
                source="binance-futures", symbol="BTCUSDT", metrics=metrics, interval="1d",
                start_date="2020-01-01", end_date="2021-01-01", fee_bps=4.0, slippage_bps=1.0,
                holding_cost_annual=0.1, holding_cost_side="both", report_path="reports/x.html")
    base.update(over)
    return RunRecord(**base)


def test_record_and_history_roundtrip(tmp_path):
    db = tmp_path / "t.db"
    run_id = record_run(_rec(), db_path=db)
    df = history(top=5, sort="sharpe", db_path=db)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["id"] == run_id
    assert row["command"] == "backtest"
    assert row["strategy"] == "sma_cross"
    assert row["symbol"] == "BTCUSDT"
    assert row["source"] == "binance-futures"
    assert (row["start_date"], row["end_date"]) == ("2020-01-01", "2021-01-01")
    assert (row["fee_bps"], row["slippage_bps"], row["holding_cost_annual"]) == (4.0, 1.0, 0.1)
    assert row["holding_cost_side"] == "both"
    assert row["sharpe"] == pytest.approx(1.0)
    assert row["max_drawdown"] == pytest.approx(-0.2)
    assert row["report_path"] == "reports/x.html"
    assert '"fast": 20' in row["params_json"]
    assert "win_rate" in row["metrics_json"]  # 전체 지표는 JSON으로도 보존


def test_grid_is_stored_for_optimize(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(command="optimize", grid={"fast": [10, 20], "slow": [50, 100]}), db_path=db)
    row = history(commands=("optimize",), db_path=db).iloc[0]
    assert row["grid_json"] is not None and '"fast": [10, 20]' in row["grid_json"]


def test_history_sorts_descending_and_limits(tmp_path):
    db = tmp_path / "t.db"
    for s in (0.3, 2.0, 1.1, 0.9):
        record_run(_rec(sharpe=s), db_path=db)
    df = history(top=3, sort="sharpe", db_path=db)
    assert list(df["sharpe"]) == [2.0, 1.1, 0.9]


def test_nonfinite_and_missing_metrics_are_null_and_sort_last(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(sharpe=float("nan")), db_path=db)
    record_run(_rec(sharpe=float("inf")), db_path=db)
    record_run(_rec(sharpe=0.5), db_path=db)
    with sqlite3.connect(db) as conn:
        stored = [r[0] for r in conn.execute("SELECT sharpe FROM runs ORDER BY id")]
    assert stored == [None, None, 0.5]
    df = history(top=10, sort="sharpe", db_path=db)
    assert df["sharpe"].iloc[0] == pytest.approx(0.5)
    assert df["sharpe"].isna().sum() == 2


def test_invalid_sort_key_is_rejected(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(), db_path=db)
    with pytest.raises(ValueError):
        history(sort="sharpe; DROP TABLE runs", db_path=db)
    with pytest.raises(ValueError):
        history(top=0, db_path=db)


def test_env_var_selects_database(tmp_path, monkeypatch):
    db = tmp_path / "env.db"
    monkeypatch.setenv(DB_ENV_VAR, str(db))
    record_run(_rec())  # db_path 생략 → 환경변수 경로
    assert len(history()) == 1
    assert db.exists()
    assert tracking.resolve_db_path(None) == db


def test_cli_backtest_optimize_walkforward_then_history(tmp_path, monkeypatch, capsys):
    db = tmp_path / "cli.db"
    monkeypatch.setenv(DB_ENV_VAR, str(db))
    common = ["--source", "synthetic", "--bars", "600", "--strategy", "sma_cross"]

    run.main(["backtest", *common, "--param", "fast=10", "--param", "slow=50",
              "--out", str(tmp_path / "bt.html")])
    run.main(["optimize", *common, "--grid", "fast=10,20", "--grid", "slow=50,100",
              "--out", str(tmp_path / "opt.html")])
    run.main(["walkforward", *common, "--grid", "fast=10,20", "--grid", "slow=50,100",
              "--train", "200", "--test", "100", "--out", str(tmp_path / "wf.html")])

    df = history(top=10, sort="sharpe", commands=("backtest", "optimize", "walkforward"), db_path=db)
    assert sorted(df["command"]) == ["backtest", "optimize", "walkforward"]
    assert set(df["source"]) == {"synthetic"}
    assert set(df["report_path"].str.endswith(".html")) == {True}
    wf = df[df["command"] == "walkforward"].iloc[0]
    bt = df[df["command"] == "backtest"].iloc[0]
    assert "selected_per_window" in wf["params_json"]
    assert wf["grid_json"] is not None
    # walkforward 지표는 OOS 구간(첫 학습 창 이후)만 해당하므로, 저장 구간도 그 뒤에서 시작해야 한다
    assert pd.Timestamp(wf["start_date"]) >= pd.Timestamp(bt["start_date"]) + pd.Timedelta(days=200)
    assert wf["end_date"] >= wf["start_date"]

    capsys.readouterr()
    run.main(["history", "--top", "2", "--sort", "sharpe"])
    out = capsys.readouterr().out
    assert "실행 이력 상위 2건" in out
    assert "sharpe" in out


def test_default_history_excludes_insample_optimize(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(command="optimize", sharpe=3.0), db_path=db)  # 인샘플 최고값: 기본 조회에서 빠져야 함
    record_run(_rec(command="backtest", sharpe=0.5), db_path=db)
    record_run(_rec(command="walkforward", sharpe=1.0), db_path=db)
    df = history(top=10, sort="sharpe", db_path=db)
    assert list(df["command"]) == ["walkforward", "backtest"]
    assert "optimize" not in set(df["command"])


def test_history_basis_column_marks_is_vs_oos(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(command="optimize", sharpe=2.0), db_path=db)
    record_run(_rec(command="walkforward", sharpe=1.0), db_path=db)
    record_run(_rec(command="backtest", sharpe=0.5), db_path=db)
    df = history(top=10, sort="sharpe", commands=tuple(tracking.RUN_COMMANDS), db_path=db)
    basis = dict(zip(df["command"], df["basis"]))
    assert basis["optimize"] == "IS(인샘플 최적화)"
    assert basis["walkforward"] == "OOS"
    assert basis["backtest"] == "고정(전체기간)"
    assert list(df.columns).index("basis") == list(df.columns).index("command") + 1


def test_history_explicit_optimize_only(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(command="optimize", sharpe=2.0), db_path=db)
    record_run(_rec(command="backtest", sharpe=9.0), db_path=db)
    df = history(top=10, sort="sharpe", commands=("optimize",), db_path=db)
    assert list(df["command"]) == ["optimize"]


def test_history_rejects_unknown_or_empty_command(tmp_path):
    db = tmp_path / "t.db"
    record_run(_rec(), db_path=db)
    with pytest.raises(ValueError):
        history(commands=("bogus",), db_path=db)
    with pytest.raises(ValueError):
        history(commands=(), db_path=db)


def test_cli_history_default_hides_optimize_and_explicit_warns(tmp_path, monkeypatch, capsys):
    db = tmp_path / "cli.db"
    monkeypatch.setenv(DB_ENV_VAR, str(db))
    record_run(_rec(command="optimize", sharpe=3.0))
    record_run(_rec(command="backtest", sharpe=0.5))

    run.main(["history", "--top", "20", "--sort", "sharpe"])
    out = capsys.readouterr().out
    assert "optimize" not in out
    assert "[주의]" not in out

    run.main(["history", "--command", "backtest,optimize"])
    out = capsys.readouterr().out
    assert "optimize" in out
    assert "IS(인샘플 최적화)" in out
    assert "[주의]" in out


def test_cli_history_rejects_unknown_command(tmp_path, monkeypatch):
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "x.db"))
    with pytest.raises(SystemExit):
        run.main(["history", "--command", "live_trade"])


def test_cli_history_empty_db(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "empty.db"))
    run.main(["history"])
    assert "조건에 맞는 실행 이력이 없습니다" in capsys.readouterr().out


def test_history_cli_rejects_unknown_sort(tmp_path, monkeypatch):
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "x.db"))
    with pytest.raises(SystemExit):
        run.main(["history", "--sort", "not_a_metric"])
