"""리서치 리포트 (quant.research.report) — 합성 run(전략 2 × 종목 3)으로 검사한다.

매트릭스 실행기를 돌리지 않고 matrix.parquet / oos_returns / config.yaml을 직접 만든다.
모든 조합의 일수익률 = 공통 잡음(평균 0, 표준편차 정확히 1%) + 조합별 고정 드리프트.
→ 관측당 Sharpe = 드리프트 / 1% 로 정확히 정해지고, 어떤 부분 표본에서도 같은 전략 내 순위가 유지돼 PBO = 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import kurtosis, skew

from quant.research.matrix import MATRIX_COLUMNS
from quant.research.report import (
    DISCLAIMER,
    build_research_report,
    evaluate_criteria,
    leaderboard,
    load_criteria,
    load_run,
    n_trials,
    strategy_pbo,
)
from quant.research.robustness import deflated_sharpe_ratio

CRITERIA = Path(__file__).parent / "fixtures" / "criteria.yaml"
N_DAYS = 600
SYMBOLS = ["AAA", "BBB", "CCC"]
# (strategy, symbol) → 일 드리프트, OOS 거래 수, OOS MDD, 비용 2배 run OOS Sharpe
COMBOS = {
    ("good", "AAA"): (0.0050, 50, -0.10, 1.5),
    ("good", "BBB"): (0.0048, 10, -0.15, 1.2),   # 거래 수 부족
    ("good", "CCC"): (0.0046, 40, -0.55, 0.4),   # MDD 초과 + 비용 2배 Sharpe 미달
    ("bad", "AAA"): (-0.0001, 60, -0.20, -0.3),  # 음의 Sharpe → DSR·breadth·비용 2배 탈락
    ("bad", "BBB"): (-0.0002, 60, -0.20, -0.4),
    ("bad", "CCC"): (-0.0003, 60, -0.20, -0.5),
}
EXPECTED_FAILED = {
    ("good", "AAA"): [],
    ("good", "BBB"): ["oos_trades"],
    ("good", "CCC"): ["oos_sharpe_cost_2x", "oos_mdd"],
    ("bad", "AAA"): ["dsr", "oos_sharpe_cost_2x", "universe_breadth"],
    ("bad", "BBB"): ["dsr", "oos_sharpe_cost_2x", "universe_breadth"],
    ("bad", "CCC"): ["dsr", "oos_sharpe_cost_2x", "universe_breadth"],
}
SECTIONS = ["leaderboard", "pbo", "heatmap", "is-oos", "cost", "criteria", "disclaimer"]


def _noise() -> np.ndarray:
    e = np.random.default_rng(7).normal(0.0, 0.01, N_DAYS)
    e -= e.mean()
    return e / e.std(ddof=1) * 0.01


def make_run(root: Path, run_id: str, cost_mult: float = 1.0, errors: list | None = None) -> str:
    """합성 run 디렉터리를 만든다. cost_mult=2이면 비용 2배 run (Sharpe는 COMBOS의 2배 값)."""
    run_dir = root / run_id
    (run_dir / "oos_returns").mkdir(parents=True)
    idx = pd.date_range("2022-01-01", periods=N_DAYS, freq="D", tz="UTC", name="date")
    e = _noise()
    rows = []
    for k, ((strategy, symbol), (mu, trades, mdd, sharpe_2x)) in enumerate(COMBOS.items(), start=1):
        rel = f"oos_returns/{k:04d}_{strategy}_{symbol}_1d.parquet"
        r = pd.Series(e + mu, index=idx, name="ret")
        r.to_frame().to_parquet(run_dir / rel)
        sharpe = sharpe_2x if cost_mult == 2.0 else float(r.mean() / r.std(ddof=1) * math.sqrt(365))
        rows.append({"run_id": run_id, "strategy": strategy, "symbol": symbol, "interval": "1d", "n_windows": 5,
                     "oos_sharpe": sharpe, "oos_cagr": float((1 + r).prod() ** (365 / N_DAYS) - 1),
                     "oos_mdd": mdd, "oos_trades": float(trades), "is_sharpe": sharpe + 0.5,
                     "cost_bps": 5.0 * cost_mult, "oos_returns_path": rel})
    pd.DataFrame(rows, columns=list(MATRIX_COLUMNS)).to_parquet(run_dir / "matrix.parquet", index=False)
    (run_dir / "errors.json").write_text(json.dumps(errors or []), encoding="utf-8")
    cfg = {"name": run_id, "data": {"source": "synthetic", "market": "crypto"},
           "costs": {"fee_bps": 4.0 * cost_mult, "slippage_bps": 1.0 * cost_mult, "holding_cost_annual": 0.1}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return run_id


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    make_run(root, "run1x")
    make_run(root, "run2x", cost_mult=2.0)
    return root


def _verdict(root: Path, cost2x: bool):
    run = load_run("run1x", root)
    board = leaderboard(run, n_bootstrap=200)
    cost = None
    if cost2x:
        from quant.research.report import cost_comparison
        cost = cost_comparison(run, load_run("run2x", root))
    return board, evaluate_criteria(board, strategy_pbo(run), load_criteria(CRITERIA), cost)


def test_report_has_all_sections(results: Path, tmp_path: Path):
    out = build_research_report("run1x", "run2x", CRITERIA, results_dir=results, out_path=tmp_path / "r.html",
                                n_bootstrap=200)
    doc = out.read_text(encoding="utf-8")
    for sid in SECTIONS:
        assert f"id='{sid}'" in doc, sid
    assert DISCLAIMER in doc
    assert doc.count("data:image/png;base64,") >= 2  # 히트맵 + 산점도 내장
    assert "src=\"http" not in doc and "src='http" not in doc  # 외부 리소스 없음 (파일 하나로 완결)
    assert "run2x" in doc and "Sharpe 변화" in doc
    assert "통과 1 / 6" in doc


def test_default_output_path(results: Path, monkeypatch, tmp_path: Path):
    import quant.research.report as rr
    monkeypatch.setattr(rr, "RESEARCH_REPORT_DIR", tmp_path / "reports" / "research")
    out = build_research_report("run1x", results_dir=results, n_bootstrap=50)
    assert out == tmp_path / "reports" / "research" / "run1x.html"


def test_criteria_pass_fail_and_reasons(results: Path):
    _, v = _verdict(results, cost2x=True)
    got = {(r.strategy, r.symbol): (r.passed, r.failed, r.reasons) for r in v.itertuples()}
    for key, failed in EXPECTED_FAILED.items():
        passed, got_failed, reasons = got[key]
        assert got_failed == failed, key
        assert passed == (not failed)
        assert reasons.count(";") == max(len(failed) - 1, 0)
    assert got[("good", "BBB")][2] == "oos_trades 10 (기준 >= 30)"
    assert got[("good", "CCC")][2] == "oos_sharpe_cost_2x 0.4 (기준 > 0.5); oos_mdd 0.55 (기준 < 0.4)"
    assert "universe_breadth 0 (기준 >= 0.3)" in got[("bad", "AAA")][2]
    assert got[("good", "AAA")][2] == ""


def test_pbo_per_strategy(results: Path):
    pbo = strategy_pbo(load_run("run1x", results)).set_index("strategy")
    assert pbo.loc["good", "pbo"] == 0.0 and pbo.loc["bad", "pbo"] == 0.0  # 순위가 모든 부분 표본에서 유지
    assert (pbo["n_combos"] == 3).all() and (pbo["n_obs"] == N_DAYS).all() and (pbo["n_splits"] == 16).all()


def test_dsr_uses_total_combination_count(results: Path):
    run = load_run("run1x", results)
    assert n_trials(run) == len(COMBOS) == 6
    board = leaderboard(run, n_bootstrap=50)
    assert (board["n_trials"] == 6).all()
    srs = {(s, sym): None for s, sym in COMBOS}
    for i, row in run.matrix.iterrows():
        r = run.returns[i]
        srs[(row.strategy, row.symbol)] = (r.mean() / r.std(ddof=1), r)
    var = np.var([v[0] for v in srs.values()], ddof=1)
    sr, r = srs[("good", "CCC")]
    expected = deflated_sharpe_ratio(sr, 6, len(r), float(skew(r)), float(kurtosis(r, fisher=False)), var)
    got = board.set_index(["strategy", "symbol"]).loc[("good", "CCC"), "dsr"]
    assert got == pytest.approx(expected)
    fewer = deflated_sharpe_ratio(sr, 5, len(r), float(skew(r)), float(kurtosis(r, fisher=False)), var)
    assert got != pytest.approx(fewer)


def test_failed_combos_count_as_trials(tmp_path: Path):
    err = [{"idx": 7, "strategy": "good", "symbol": "DDD", "interval": "1d", "stage": "data", "error": "x",
            "traceback": ""}]
    make_run(tmp_path, "witherr", errors=err)
    run = load_run("witherr", tmp_path)
    assert n_trials(run) == 7
    assert (leaderboard(run, n_bootstrap=50)["n_trials"] == 7).all()


def test_report_without_cost2x_run(results: Path, tmp_path: Path):
    out = build_research_report("run1x", None, CRITERIA, results_dir=results, out_path=tmp_path / "r.html",
                                n_bootstrap=50)
    doc = out.read_text(encoding="utf-8")
    for sid in SECTIONS:
        assert f"id='{sid}'" in doc, sid
    assert "비용 2배 run이 지정되지 않아" in doc
    _, v = _verdict(results, cost2x=False)
    assert not v["passed"].any()  # 비용 2배 기준은 판정 불가 → 보수적으로 탈락
    assert all("oos_sharpe_cost_2x: 비용 2배 run 없음" in r for r in v["reasons"])
    good_aaa = v.set_index(["strategy", "symbol"]).loc[("good", "AAA")]
    assert good_aaa["failed"] == ["oos_sharpe_cost_2x"]


def test_sharpe_ci_brackets_point_estimate(results: Path):
    board = leaderboard(load_run("run1x", results), n_bootstrap=300)
    ann = board["oos_sharpe"]  # 일봉·크립토 → matrix Sharpe와 같은 연율화(√365)
    assert (board["sharpe_ci_low"] < ann).all() and (ann < board["sharpe_ci_high"]).all()


def test_invalid_criteria(tmp_path: Path):
    bad = tmp_path / "c.yaml"
    bad.write_text("criteria:\n  dsr: {op: '=>', value: 0.9}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_criteria(bad)
    with pytest.raises(FileNotFoundError):
        load_criteria(tmp_path / "missing.yaml")
    unknown = tmp_path / "u.yaml"
    unknown.write_text("criteria:\n  nope: {op: '>', value: 1}\n", encoding="utf-8")
    board = pd.DataFrame({"strategy": ["a"], "symbol": ["x"], "interval": ["1d"], "oos_sharpe": [1.0]})
    with pytest.raises(ValueError, match="알 수 없는 기준"):
        evaluate_criteria(board, pd.DataFrame({"strategy": ["a"], "pbo": [0.1]}), load_criteria(unknown))


def test_cli_research_report(results: Path, tmp_path: Path):
    import run as cli

    out = tmp_path / "cli.html"
    path = cli.main(["research-report", "--run-id", "run1x", "--cost2x-run-id", "run2x", "--criteria", str(CRITERIA),
                     "--results-dir", str(results), "--out", str(out)])
    assert path == out and out.exists()
    with pytest.raises(SystemExit, match="matrix.parquet"):
        cli.main(["research-report", "--run-id", "missing", "--results-dir", str(results), "--out", str(out)])
