"""실제 네트워크에서 유니버스 수집 경로를 검증한다 (CI에서는 `-m "not network"`로 제외)."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.fetch_universe import fetch_universes
from scripts.universes import Universe

pytestmark = pytest.mark.network


def test_fetch_btcusdt_daily_and_funding_into_temp_cache(tmp_path):
    universe = Universe(
        name="network_smoke",
        path=Path("network_smoke.yaml"),
        market="futures",
        intervals=("1d",),
        funding=True,
        symbols=("BTCUSDT",),
    )

    summary = fetch_universes([universe], data_dir=tmp_path, progress=False)
    if not summary.ok:
        pytest.skip(f"네트워크/API 불가: {summary.failures}")

    ohlcv_path = tmp_path / "binance_futures_BTCUSDT_1d.parquet"
    funding_path = tmp_path / "binance_funding_BTCUSDT.parquet"
    assert ohlcv_path.exists()
    assert funding_path.exists()

    ohlcv = pd.read_parquet(ohlcv_path)
    assert len(ohlcv) > 1000
    assert list(ohlcv.columns) == ["open", "high", "low", "close", "volume"]
    assert (ohlcv["close"] > 0).all()

    funding = pd.read_parquet(funding_path)
    assert "funding_rate" in funding.columns
    assert len(funding) > 100
