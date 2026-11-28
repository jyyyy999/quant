"""research/configs/*.yaml 설정 검증 (네트워크 불필요 — 로드·검증만 한다)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant.research.matrix import load_config
from quant.strategies import REGISTRY

CONFIG_DIR = Path(__file__).resolve().parent.parent / "research" / "configs"
BASE_CONFIGS = ("crypto_1d", "crypto_4h", "us_etf_1d", "us_largecap_1d", "ml_core_crypto", "ml_core_etf")
SINGLE_ASSET_NO_ML = sorted(n for n, c in REGISTRY.items() if not c.multi_asset and n != "ml_lgbm")


def raw(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", [*BASE_CONFIGS, *(f"{b}_2x" for b in BASE_CONFIGS)])
def test_config_loads(name):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    assert cfg.name == name
    assert cfg.cost_bps > 0
    assert cfg.end == "2026-11-27"


@pytest.mark.parametrize("base", BASE_CONFIGS)
def test_2x_differs_only_in_trading_costs(base):
    one, two = raw(base), raw(f"{base}_2x")
    assert two["costs"]["fee_bps"] == 2 * one["costs"]["fee_bps"]
    assert two["costs"]["slippage_bps"] == 2 * one["costs"]["slippage_bps"]
    for k in ("holding_cost_annual", "holding_cost_side"):
        assert two["costs"][k] == one["costs"][k]
    strip = {"name", "costs"}
    assert {k: v for k, v in one.items() if k not in strip} == {k: v for k, v in two.items() if k not in strip}


@pytest.mark.parametrize("base, fee, slip", [
    ("crypto_1d", 5, 3), ("crypto_4h", 5, 3), ("ml_core_crypto", 5, 3),
    ("us_etf_1d", 1, 2), ("ml_core_etf", 1, 2), ("us_largecap_1d", 1, 3),
])
def test_cost_assumptions(base, fee, slip):
    cfg = load_config(CONFIG_DIR / f"{base}.yaml")
    assert (cfg.fee_bps, cfg.slippage_bps) == (fee, slip)


@pytest.mark.parametrize("base", ["crypto_1d", "crypto_4h", "ml_core_crypto"])
def test_crypto_uses_real_funding_without_double_counting(base):
    cfg = load_config(CONFIG_DIR / f"{base}.yaml")
    assert (cfg.source, cfg.market, cfg.funding) == ("binance", "futures", "auto")
    assert cfg.holding_cost_annual == 0


@pytest.mark.parametrize("base", ["crypto_1d", "crypto_4h", "us_etf_1d", "us_largecap_1d"])
def test_main_configs_run_all_single_asset_strategies_except_ml(base):
    cfg = load_config(CONFIG_DIR / f"{base}.yaml")
    assert sorted(s.name for s in cfg.strategies) == SINGLE_ASSET_NO_ML


def test_ml_core_universe():
    crypto = load_config(CONFIG_DIR / "ml_core_crypto.yaml")
    etf = load_config(CONFIG_DIR / "ml_core_etf.yaml")
    assert [s.name for s in crypto.strategies] == [s.name for s in etf.strategies] == ["ml_lgbm"]
    assert crypto.symbols + etf.symbols == ["BTCUSDT", "ETHUSDT", "SPY", "QQQ"]


def test_walkforward_windows():
    d1 = load_config(CONFIG_DIR / "crypto_1d.yaml")
    h4 = load_config(CONFIG_DIR / "crypto_4h.yaml")
    assert (d1.train_days, d1.test_days) == (1095, 182.5)  # 3년 / 6개월
    # 4h: 바 수 기준 비례 환산 (1일 = 6바)
    assert h4.train_days == pytest.approx(d1.train_days / 6)
    assert h4.test_days == pytest.approx(d1.test_days / 6, abs=1e-3)


def test_largecap_has_survivorship_warning():
    text = (CONFIG_DIR / "us_largecap_1d.yaml").read_text(encoding="utf-8")
    assert "생존편향" in text
