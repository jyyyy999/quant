"""load_universe(종가 패널) 테스트 (네트워크 불필요, 로더는 monkeypatch)."""

import pandas as pd
import pytest

import quant.data as qd


def _ohlcv(index: pd.DatetimeIndex, base: float) -> pd.DataFrame:
    close = pd.Series(base + pd.RangeIndex(len(index)), index=index, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        },
        index=index,
    )
    df.attrs["market"] = "crypto"
    return df


def test_load_universe_binance_returns_close_panel(monkeypatch):
    calls = []

    def fake_load(symbol, interval="1d", market="futures", start=None, end=None,
                  use_cache=True, refresh=False):
        calls.append((symbol, interval, market, start, end, use_cache, refresh))
        idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
        if symbol == "ETHUSDT":
            idx = idx[2:]
        return _ohlcv(idx, 100.0 if symbol == "BTCUSDT" else 200.0)

    monkeypatch.setattr(qd, "load_binance", fake_load)

    panel = qd.load_universe(
        [" btcusdt", "ETHUSDT", "btcusdt"],
        interval="4h",
        market="futures",
        start="2024-01-01",
        end="2024-02-01",
        use_cache=False,
        refresh=True,
    )

    assert list(panel.columns) == ["BTCUSDT", "ETHUSDT"]
    assert panel.attrs["market"] == "crypto"
    assert str(panel.index.tz) == "UTC"
    assert panel.index.is_monotonic_increasing
    assert panel["ETHUSDT"].iloc[:2].isna().all()
    assert calls == [
        ("BTCUSDT", "4h", "futures", "2024-01-01", "2024-02-01", False, True),
        ("ETHUSDT", "4h", "futures", "2024-01-01", "2024-02-01", False, True),
    ]


def test_load_universe_stock_returns_close_panel(monkeypatch):
    calls = []

    def fake_load(symbol, interval="1d", start=None, end=None, use_cache=True,
                  refresh=False, max_age_hours=12.0):
        calls.append((symbol, interval, start, end, use_cache, refresh, max_age_hours))
        idx = pd.date_range("2024-01-02", periods=4, freq="B", tz="UTC")
        df = _ohlcv(idx, 300.0)
        df.attrs["market"] = "stock"
        return df

    monkeypatch.setattr(qd, "load_yfinance", fake_load)

    panel = qd.load_universe(["spy", "qqq"], market="stock")

    assert list(panel.columns) == ["SPY", "QQQ"]
    assert panel.attrs["market"] == "stock"
    assert calls == [
        ("SPY", "1d", None, None, True, False, 12.0),
        ("QQQ", "1d", None, None, True, False, 12.0),
    ]


def test_load_universe_validates_inputs():
    with pytest.raises(TypeError):
        qd.load_universe("BTCUSDT")
    with pytest.raises(ValueError):
        qd.load_universe([])
    with pytest.raises(ValueError):
        qd.load_universe(["  "])
    with pytest.raises(TypeError):
        qd.load_universe([123])
    with pytest.raises(ValueError, match="market"):
        qd.load_universe(["BTCUSDT"], market="bogus")


def test_load_universe_writes_parquet_per_symbol(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)

    def fake_fetch(symbol, interval="1d", market="futures", start=None, end=None, sleep=0.25):
        idx = pd.date_range("2020-01-01", periods=10, freq="D", tz="UTC")
        return _ohlcv(idx, 100.0 if symbol == "BTCUSDT" else 200.0)

    monkeypatch.setattr(qd, "fetch_binance", fake_fetch)

    panel = qd.load_universe(["BTCUSDT", "ETHUSDT"], market="futures")

    assert list(panel.columns) == ["BTCUSDT", "ETHUSDT"]
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == [
        "binance_futures_BTCUSDT_1d.parquet",
        "binance_futures_ETHUSDT_1d.parquet",
    ]
