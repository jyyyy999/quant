"""리서치 매트릭스 실행기 (quant/research/matrix.py) 테스트 — 합성 데이터만 사용."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import run as cli
from quant.engine import BacktestConfig, infer_periods_per_year
from quant.research import walk_forward
from quant.research.matrix import (
    MATRIX_COLUMNS,
    load_config,
    load_series,
    read_oos_returns,
    read_universe,
    run_matrix,
    to_daily_returns,
)
from quant.tracking import history

ROOT = Path(__file__).resolve().parent.parent


def base_config(tmp_path: Path, **overrides) -> dict:
    uni = tmp_path / "uni.txt"
    uni.write_text("AAA\nBBB  # 주석\n", encoding="utf-8")
    cfg = {
        "name": "t",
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


def write_config(tmp_path: Path, cfg: dict) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 설정 / 유니버스
# ---------------------------------------------------------------------------
def test_example_config_is_valid():
    cfg = load_config(ROOT / "research" / "configs" / "example.yaml")
    assert cfg.source == "synthetic"
    assert cfg.symbols and cfg.intervals and cfg.strategies
    assert cfg.fee_bps + cfg.slippage_bps > 0


def test_read_universe_txt_and_yaml(tmp_path):
    t = tmp_path / "u.txt"
    t.write_text("# head\nBTCUSDT, ETHUSDT\n\nBTCUSDT\n SOLUSDT # c\n", encoding="utf-8")
    assert read_universe(t) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    y = tmp_path / "u.yaml"
    y.write_text("symbols: [SPY, QQQ, SPY]\n", encoding="utf-8")
    assert read_universe(y) == ["SPY", "QQQ"]
    (tmp_path / "e.txt").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="비어"):
        read_universe(tmp_path / "e.txt")


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c.pop("costs"), "costs"),
    (lambda c: c["costs"].pop("holding_cost_annual"), "holding_cost_annual"),
    (lambda c: c["costs"].update(fee_bps=0, slippage_bps=0), "allow_zero_cost"),
    (lambda c: c["costs"].update(holding_cost_side="sideways"), "holding_cost_side"),
    (lambda c: c.update(strategies=[{"name": "nope"}]), "알 수 없는 전략"),
    (lambda c: c.update(strategies=[{"name": "dual_momentum"}]), "다종목"),
    (lambda c: c.update(strategies=[{"name": "sma_cross", "param_grid": {"bogus": [1]}}]), "bogus"),
    (lambda c: c.update(strategies=["sma_cross", "sma_cross"]), "중복"),
    (lambda c: c.update(intervals=["xx"]), "interval"),
    (lambda c: c["walkforward"].update(test_days=0), "양수"),
    (lambda c: c["data"].update(source="ftp"), "data.source"),
])
def test_config_validation(tmp_path, mutate, match):
    cfg = base_config(tmp_path)
    mutate(cfg)
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path, cfg))


def test_zero_cost_requires_explicit_opt_in(tmp_path):
    cfg = base_config(tmp_path)
    cfg["costs"].update(fee_bps=0, slippage_bps=0, allow_zero_cost=True)
    assert load_config(write_config(tmp_path, cfg)).cost_bps == 0


# ---------------------------------------------------------------------------
# 일수익률 변환
# ---------------------------------------------------------------------------
def test_to_daily_returns_compounds_intraday_bars():
    idx = pd.date_range("2024-01-01", periods=12, freq="4h", tz="UTC")
    r = pd.Series(np.linspace(-0.01, 0.02, 12), index=idx)
    d = to_daily_returns(r, "4h")
    assert list(d.index) == list(pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    np.testing.assert_allclose(d.iloc[0], np.prod(1 + r.iloc[:6]) - 1)
    np.testing.assert_allclose(np.prod(1 + d) - 1, np.prod(1 + r) - 1)
    assert d.name == "ret" and d.index.name == "date"


def test_to_daily_returns_keeps_daily_bars():
    idx = pd.date_range("2024-01-01", periods=5, freq="1D", tz="UTC")
    r = pd.Series([0.01, -0.02, 0.0, 0.03, 0.01], index=idx)
    pd.testing.assert_series_equal(to_daily_returns(r, "1d"), r.rename("ret").rename_axis("date"))


# ---------------------------------------------------------------------------
# 실행기
# ---------------------------------------------------------------------------
def test_run_matrix_schema_outputs_and_tracking(tmp_path):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run = run_matrix(cfg, verbose=False)

    m = pd.read_parquet(run.matrix_path)
    assert tuple(m.columns) == MATRIX_COLUMNS
    assert len(m) == 4 and not run.errors  # 2 전략 × 2 종목 × 1 간격
    assert set(m["run_id"]) == {run.run_id}
    assert m["n_windows"].dtype == "int64" and (m["n_windows"] > 0).all()
    for c in ("oos_sharpe", "oos_cagr", "oos_mdd", "oos_trades", "is_sharpe", "cost_bps"):
        assert m[c].dtype == "float64"
    assert (m["cost_bps"] == 5.0).all()
    assert (m["oos_mdd"] <= 0).all()
    assert (run.run_dir / "config.yaml").exists()
    assert json.loads((run.run_dir / "errors.json").read_text(encoding="utf-8")) == []

    # 조합별 OOS 수익률 파일: 상대 경로, 읽기 가능, 유한값
    for p in m["oos_returns_path"]:
        assert not Path(p).is_absolute()
        r = read_oos_returns(run.run_dir, p)
        assert len(r) > 0 and np.isfinite(r).all()

    # results.db: 성공 조합마다 walkforward 행, 비용 가정 포함
    h = history(top=100, commands=("walkforward",))
    assert len(h) == 4
    assert (h["fee_bps"] == 4).all() and (h["slippage_bps"] == 1).all() and (h["holding_cost_annual"] == 0.1).all()
    assert all(json.loads(p)["matrix_run_id"] == run.run_id for p in h["params_json"])


def test_matrix_matches_direct_walkforward_with_costs(tmp_path):
    """매트릭스 결과 = 같은 비용으로 직접 walk_forward 한 순수익률 (비용 반영/누락 없음 확인)."""
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run = run_matrix(cfg, verbose=False)
    row = run.matrix[(run.matrix.strategy == "sma_cross") & (run.matrix.symbol == "AAA")].iloc[0]

    df = load_series(cfg, "AAA", "1d")
    ppy = infer_periods_per_year(df.index, "crypto", "1d")
    df.attrs.update(market="crypto", periods_per_year=ppy)
    bc = BacktestConfig(fee_bps=4, slippage_bps=1, holding_cost_annual=0.1, holding_cost_side="both",
                        market="crypto", periods_per_year=ppy)
    wf = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]}, bc, 150, 90, "fast < slow")
    got = read_oos_returns(run.run_dir, row["oos_returns_path"])
    np.testing.assert_allclose(got.to_numpy(), wf.oos.returns.to_numpy())
    assert row["n_windows"] == len(wf.windows)

    free = BacktestConfig(market="crypto", periods_per_year=ppy)
    wf0 = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]}, free, 150, 90, "fast < slow")
    assert (1 + got).prod() < (1 + wf0.oos.returns).prod()  # 비용이 실제로 차감됨


def test_failed_combos_are_skipped_and_logged(tmp_path):
    # 1h × 500바 ≈ 21일 → train 150일 창을 만들 수 없음 → 실패로 기록, 1d 조합은 정상
    raw = base_config(tmp_path, intervals=["1d", "1h"])
    raw["strategies"] = [raw["strategies"][0]]
    run = run_matrix(load_config(write_config(tmp_path, raw)), verbose=False)
    assert set(run.matrix["interval"]) == {"1d"} and len(run.matrix) == 2
    errs = json.loads((run.run_dir / "errors.json").read_text(encoding="utf-8"))
    assert len(errs) == 2 and {e["interval"] for e in errs} == {"1h"}
    assert all(e["stage"] == "walkforward" and "워크포워드" in e["error"] and e["traceback"] for e in errs)
    assert len(history(top=100, commands=("walkforward",))) == 2  # 실패 조합은 DB에 기록 안 함


def test_data_load_failure_is_recorded(tmp_path, monkeypatch):
    from quant.research import matrix as mx

    real = mx.load_series

    def flaky(cfg, symbol, interval):
        if symbol == "BBB":
            raise RuntimeError("boom")
        return real(cfg, symbol, interval)

    monkeypatch.setattr(mx, "load_series", flaky)
    run = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    assert set(run.matrix["symbol"]) == {"AAA"}
    assert {(e["symbol"], e["stage"]) for e in run.errors} == {("BBB", "data")}
    assert len(run.errors) == 2  # 해당 (종목, 간격)의 모든 전략


def test_all_failed_writes_empty_matrix_with_schema(tmp_path):
    raw = base_config(tmp_path, intervals=["1h"])
    run = run_matrix(load_config(write_config(tmp_path, raw)), verbose=False)
    m = pd.read_parquet(run.matrix_path)
    assert m.empty and tuple(m.columns) == MATRIX_COLUMNS
    assert len(run.errors) == 4


def test_parallel_matches_sequential(tmp_path):
    raw = base_config(tmp_path, intervals=["1d", "4h"])
    raw["data"]["bars"] = 1500
    cfg = load_config(write_config(tmp_path, raw))
    seq = run_matrix(cfg, workers=1, verbose=False).matrix
    par = run_matrix(cfg, workers=2, verbose=False).matrix
    cols = [c for c in MATRIX_COLUMNS if c != "run_id"]
    pd.testing.assert_frame_equal(seq[cols], par[cols])


def test_run_ids_are_unique(tmp_path):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path, strategies=["sma_cross"])))
    a, b = run_matrix(cfg, verbose=False), run_matrix(cfg, verbose=False)
    assert a.run_id != b.run_id and a.run_dir != b.run_dir


def test_cli_research(tmp_path, capsys):
    p = write_config(tmp_path, base_config(tmp_path, strategies=["sma_cross"]))
    out = cli.main(["research", "--config", str(p), "--workers", "1"])
    assert Path(out).exists() and Path(out).name == "matrix.parquet"
    assert "matrix:" in capsys.readouterr().out


def test_cli_research_bad_config(tmp_path):
    raw = base_config(tmp_path)
    raw.pop("costs")
    with pytest.raises(SystemExit, match="설정 오류"):
        cli.main(["research", "--config", str(write_config(tmp_path, raw))])
