"""리서치 매트릭스 funding: auto (Binance 선물 실제 펀딩비 → 엔진 funding 인자) 테스트.

네트워크 없이 Binance 로더를 합성 데이터로 대체한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import quant.data as qd
from quant.engine import BacktestConfig, infer_periods_per_year
from quant.research import walk_forward
from quant.research.matrix import load_config, load_funding, read_oos_returns, run_matrix
from quant.tracking import history

FUNDING_RATE = 0.0003  # 정산당 0.03% (8시간마다) — 롱이 지불


def fake_ohlcv(symbol: str, interval: str = "1d", market: str = "futures", start=None, end=None):
    seed = {"BTCUSDT": 11, "ETHUSDT": 12}.get(symbol, 13)
    df = qd.generate_synthetic(n_bars=500, interval=interval, market="crypto", seed=seed)
    df.attrs["market"] = "crypto"
    return qd._filter_dates(df, start, end)


def fake_funding(symbol: str, start=None, end=None, use_cache: bool = True, refresh: bool = False):
    idx = pd.date_range("2000-01-01", "2035-01-01", freq="8h", tz="UTC", name="time")
    df = pd.DataFrame({"funding_rate": np.full(len(idx), FUNDING_RATE)}, index=idx)
    return qd._filter_dates(df, start, end)


@pytest.fixture
def fake_binance(monkeypatch):
    calls: list[tuple] = []

    def funding(symbol, start=None, end=None, use_cache=True, refresh=False):
        calls.append((symbol, start, end))
        return fake_funding(symbol, start, end)

    monkeypatch.setattr(qd, "load_binance", fake_ohlcv)
    monkeypatch.setattr(qd, "load_binance_funding", funding)
    return calls


def base_config(tmp_path: Path, **overrides) -> dict:
    uni = tmp_path / "uni.txt"
    uni.write_text("BTCUSDT\nETHUSDT\n", encoding="utf-8")
    cfg = {
        "name": "fund",
        "universe": str(uni),
        "data": {"source": "binance", "market": "futures"},
        "intervals": ["1d"],
        "walkforward": {"train_days": 150, "test_days": 90},
        "costs": {"fee_bps": 5, "slippage_bps": 3, "holding_cost_annual": 0.0, "holding_cost_side": "both"},
        "funding": "auto",
        "strategies": [{"name": "sma_cross", "param_grid": {"fast": [5, 10], "slow": [30]}}],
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
# 설정
# ---------------------------------------------------------------------------
def test_funding_defaults_to_off(tmp_path):
    raw = base_config(tmp_path)
    raw.pop("funding")
    cfg = load_config(write_config(tmp_path, raw))
    assert cfg.funding == "off"
    assert cfg.source_label == "binance-futures"


def test_funding_auto_is_parsed(tmp_path):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    assert cfg.funding == "auto"
    assert cfg.source_label == "binance-futures+funding"


def test_yaml_off_literal_means_off(tmp_path):
    p = tmp_path / "cfg.yaml"
    raw = base_config(tmp_path)
    raw.pop("funding")
    p.write_text(yaml.safe_dump(raw, allow_unicode=True) + "funding: off\n", encoding="utf-8")
    assert load_config(p).funding == "off"


@pytest.mark.parametrize("overrides, match", [
    ({"funding": "always"}, "funding"),
    ({"data": {"source": "binance", "market": "spot"}}, "Binance 선물"),
    ({"data": {"source": "yfinance"}}, "Binance 선물"),
    ({"data": {"source": "synthetic", "market": "crypto"}}, "Binance 선물"),
])
def test_funding_auto_validation(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path, base_config(tmp_path, **overrides)))


# ---------------------------------------------------------------------------
# 로드
# ---------------------------------------------------------------------------
def test_load_funding_covers_data_range_including_last_close(tmp_path, fake_binance):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    df = fake_ohlcv("BTCUSDT")
    f = load_funding(cfg, "BTCUSDT", df, "1d")
    assert f.index[0] == df.index[0]
    assert f.index[-1] == df.index[-1] + pd.Timedelta(days=1)  # 마지막 바 종가 시각 정산 포함
    assert (f == FUNDING_RATE).all()


def test_load_funding_off_returns_none_without_loading(tmp_path, fake_binance):
    raw = base_config(tmp_path, funding="off")
    cfg = load_config(write_config(tmp_path, raw))
    assert load_funding(cfg, "BTCUSDT", fake_ohlcv("BTCUSDT"), "1d") is None
    assert fake_binance == []


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def test_matrix_with_funding_matches_direct_walkforward(tmp_path, fake_binance):
    """매트릭스 결과 = 같은 비용·같은 펀딩비로 직접 walk_forward 한 결과 (펀딩비가 실제로 전달됨)."""
    cfg = load_config(write_config(tmp_path, base_config(tmp_path)))
    run = run_matrix(cfg, verbose=False)
    assert not run.errors and len(run.matrix) == 2
    row = run.matrix[run.matrix.symbol == "BTCUSDT"].iloc[0]

    df = fake_ohlcv("BTCUSDT")
    ppy = infer_periods_per_year(df.index, "crypto", "1d")
    df.attrs.update(market="crypto", periods_per_year=ppy)
    bc = BacktestConfig(fee_bps=5, slippage_bps=3, holding_cost_annual=0.0, holding_cost_side="both",
                        market="crypto", periods_per_year=ppy)
    funding = fake_funding("BTCUSDT", df.index[0], df.index[-1] + pd.Timedelta(days=1, milliseconds=1))
    wf = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]}, bc, 150, 90, "fast < slow",
                      funding=funding["funding_rate"])
    got = read_oos_returns(run.run_dir, row["oos_returns_path"])
    np.testing.assert_allclose(got.to_numpy(), wf.oos.returns.to_numpy())

    wf0 = walk_forward(df, "sma_cross", {"fast": [5, 10], "slow": [30]}, bc, 150, 90, "fast < slow")
    assert (1 + got).prod() < (1 + wf0.oos.returns).prod()  # 롱 전용 + 양의 펀딩비 → 비용 차감됨


def test_funding_off_run_ignores_funding(tmp_path, fake_binance):
    run_on = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    run_off = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path, funding="off"))),
                         verbose=False)
    on = read_oos_returns(run_on.run_dir, run_on.matrix.iloc[0]["oos_returns_path"])
    off = read_oos_returns(run_off.run_dir, run_off.matrix.iloc[0]["oos_returns_path"])
    assert (1 + on).prod() < (1 + off).prod()
    assert run_on.matrix.iloc[0]["cost_bps"] == run_off.matrix.iloc[0]["cost_bps"] == 8.0


def test_funding_is_loaded_once_per_symbol_interval(tmp_path, fake_binance):
    raw = base_config(tmp_path)
    raw["strategies"].append({"name": "rsi_reversion", "param_grid": {"period": [7, 14]}})
    run_matrix(load_config(write_config(tmp_path, raw)), verbose=False)
    assert sorted(c[0] for c in fake_binance) == ["BTCUSDT", "ETHUSDT"]


def test_results_db_source_marks_funding(tmp_path, fake_binance):
    run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    h = history(top=100, commands=("walkforward",))
    assert len(h) == 2 and (h["source"] == "binance-futures+funding").all()


def test_funding_load_failure_is_data_error(tmp_path, fake_binance, monkeypatch):
    def flaky(symbol, start=None, end=None, use_cache=True, refresh=False):
        if symbol == "ETHUSDT":
            raise RuntimeError("funding api down")
        return fake_funding(symbol, start, end)

    monkeypatch.setattr(qd, "load_binance_funding", flaky)
    run = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    assert set(run.matrix["symbol"]) == {"BTCUSDT"}
    assert [(e["symbol"], e["stage"]) for e in run.errors] == [("ETHUSDT", "data")]
    assert "funding api down" in run.errors[0]["error"]


def test_empty_funding_is_data_error(tmp_path, fake_binance, monkeypatch):
    def empty(symbol, start=None, end=None, use_cache=True, refresh=False):
        return fake_funding(symbol, "1990-01-01", "1990-01-02")

    monkeypatch.setattr(qd, "load_binance_funding", empty)
    run = run_matrix(load_config(write_config(tmp_path, base_config(tmp_path))), verbose=False)
    assert run.matrix.empty
    assert len(run.errors) == 2 and all("펀딩비가 없습니다" in e["error"] for e in run.errors)
