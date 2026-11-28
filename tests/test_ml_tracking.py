"""`run.py ml` 실행 이력(results.db) 연동. conftest 의 autouse 픽스처로 임시 DB만 사용한다."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import run
from quant import tracking
from quant.metrics import result_metrics
from quant.ml.evaluate import evaluate_ml_strategy
from quant.strategies.ml_lgbm import MLStrategy
from quant.tracking import history

ARGS = ["--source", "synthetic", "--bars", "900", "--seed", "3", "--asset-class", "crypto",
        "--fee-bps", "4", "--slippage-bps", "1", "--strategy", "ml_lgbm"]


def test_ml_is_a_tracked_oos_command():
    assert "ml" in tracking.RUN_COMMANDS
    assert "ml" in tracking.DEFAULT_HISTORY_COMMANDS
    assert tracking.BASIS["ml"].startswith("OOS")


def test_cli_ml_records_oos_metrics_and_period(tmp_path, capsys):
    out = tmp_path / "ml.html"
    run.main(["ml", *ARGS, "--param", "retrain_every=150", "--out", str(out)])
    assert "실행 이력 저장" in capsys.readouterr().out

    df = history(top=10, sort="sharpe", commands=("ml",))
    assert len(df) == 1
    row = df.iloc[0]
    assert row["command"] == "ml" and row["basis"] == tracking.BASIS["ml"]
    assert row["strategy"] == "ml_lgbm" and row["report_path"] == str(out)
    assert row["fee_bps"] == 4 and row["slippage_bps"] == 1
    params = json.loads(row["params_json"])
    assert params == MLStrategy(retrain_every=150).params

    # 저장된 지표/구간 = 이어붙인 OOS 결과 (학습 워밍업 구간 제외)
    data = run.load_data(run.build_parser().parse_args(["ml", *ARGS]), False)[0]
    cfg = run.make_config(run.build_parser().parse_args(["ml", *ARGS]), data)
    ev = evaluate_ml_strategy(data, MLStrategy(retrain_every=150), cfg)
    expected = result_metrics(ev.wf.oos)
    assert row["sharpe"] == pytest.approx(expected["sharpe"])
    assert row["total_return"] == pytest.approx(expected["total_return"])
    assert row["start_date"] == f"{ev.wf.oos.returns.index[0]:%Y-%m-%d}"
    assert row["end_date"] == f"{ev.wf.oos.returns.index[-1]:%Y-%m-%d}"
    assert pd.Timestamp(row["start_date"], tz="UTC") > data.index[0]


def test_default_history_lists_ml_runs(tmp_path, capsys):
    run.main(["ml", *ARGS, "--out", str(tmp_path / "a.html")])
    run.main(["backtest", *ARGS[:-1], "sma_cross", "--out", str(tmp_path / "b.html")])
    capsys.readouterr()
    run.main(["history"])
    text = capsys.readouterr().out
    assert "ml_lgbm" in text and "sma_cross" in text and "OOS(ML" in text
