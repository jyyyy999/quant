"""parquet 캐시와 Binance 증분 업데이트 테스트 (네트워크 불필요)."""

import pandas as pd
import pytest

import quant.data as qd


def _ohlcv(index: pd.DatetimeIndex, base: float = 100.0) -> pd.DataFrame:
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


def _raw_kline(open_ms: int, close_ms: int, price: float) -> list:
    return [open_ms, str(price), str(price + 1), str(price - 1), str(price), "10", close_ms,
            "0", "0", "0", "0", "0"]


def test_parquet_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    df = qd.generate_synthetic(n_bars=30, market="crypto", start="2020-01-01")
    path = qd._cache_path("roundtrip")

    qd._write_cache(df, path)

    assert path.suffix == ".parquet"
    assert path.exists()
    assert not (tmp_path / "roundtrip.csv").exists()
    got = qd._read_cache(path, "crypto")
    assert list(got.columns) == qd.OHLCV
    assert str(got.index.tz) == "UTC"
    assert got.attrs["market"] == "crypto"
    pd.testing.assert_frame_equal(got, df, check_freq=False)


def test_load_binance_reads_parquet_cache_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=5, freq="D", tz="UTC")
    cached = _ohlcv(idx)
    qd._write_cache(cached, qd._cache_path("binance_futures_BTCUSDT_1d"))

    def fail_fetch(*args, **kwargs):
        raise AssertionError("신선한 캐시가 있는데 네트워크를 호출했습니다")

    monkeypatch.setattr(qd, "fetch_binance", fail_fetch)
    got = qd.load_binance("BTCUSDT")

    assert len(got) == 5
    assert got.attrs["market"] == "crypto"
    assert list(got.index) == list(idx)


def test_load_yfinance_uses_parquet_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    idx = pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC")
    cached = _ohlcv(idx)
    cached.attrs["market"] = "stock"
    qd._write_cache(cached, qd._cache_path("yfinance_SPY_1d"))

    def fail_fetch(*args, **kwargs):
        raise AssertionError("신선한 캐시가 있는데 네트워크를 호출했습니다")

    monkeypatch.setattr(qd, "fetch_yfinance", fail_fetch)
    got = qd.load_yfinance("SPY")

    assert len(got) == 5
    assert got.attrs["market"] == "stock"


def test_load_binance_incremental_starts_after_last_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    idx = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    qd._write_cache(_ohlcv(idx), qd._cache_path("binance_futures_BTCUSDT_1d"))
    calls: list[dict] = []

    def fake_fetch(symbol, interval="1d", market="futures", start=None, end=None, sleep=0.25):
        calls.append({"symbol": symbol, "interval": interval, "market": market,
                      "start": start, "end": end})
        new = _ohlcv(pd.DatetimeIndex([pd.Timestamp("2020-01-04", tz="UTC")]))
        return new

    monkeypatch.setattr(qd, "fetch_binance", fake_fetch)
    got = qd.load_binance("BTCUSDT")

    assert len(got) == 4
    assert calls == [{
        "symbol": "BTCUSDT", "interval": "1d", "market": "futures",
        "start": pd.Timestamp("2020-01-04", tz="UTC"), "end": None,
    }]
    assert list(got.index) == list(pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC"))
    on_disk = qd._read_cache(qd._cache_path("binance_futures_BTCUSDT_1d"), "crypto")
    assert len(on_disk) == 4


def test_load_binance_incremental_accepts_tz_aware_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    idx = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    qd._write_cache(_ohlcv(idx), qd._cache_path("binance_futures_BTCUSDT_1d"))
    monkeypatch.setattr(qd.time, "time", lambda: int(pd.Timestamp("2020-01-10", tz="UTC").timestamp()))
    captured: dict = {}
    new_open_ms = int(pd.Timestamp("2020-01-04", tz="UTC").timestamp() * 1000)
    new_close_ms = int(pd.Timestamp("2020-01-05", tz="UTC").timestamp() * 1000) - 1

    def fake_get(url, params):
        captured.update(params)
        return [_raw_kline(new_open_ms, new_close_ms, 150.0)]

    monkeypatch.setattr(qd, "_http_get_json", fake_get)

    got = qd.load_binance("BTCUSDT")

    assert captured["startTime"] == new_open_ms
    assert len(got) == 4
    assert got.index[-1] == pd.Timestamp("2020-01-04", tz="UTC")


def test_fetch_binance_drops_unfinished_bar(monkeypatch):
    now_s = 1_700_000_000
    now_ms = now_s * 1000
    monkeypatch.setattr(qd.time, "time", lambda: now_s)
    rows = [
        _raw_kline(now_ms - 7_200_000, now_ms - 1, 100.0),       # 마감됨
        _raw_kline(now_ms - 3_600_000, now_ms + 3_600_000, 200.0),  # 아직 진행 중
    ]
    monkeypatch.setattr(qd, "_http_get_json", lambda url, params: rows)

    df = qd.fetch_binance("BTCUSDT", "1h", "futures")

    assert len(df) == 1
    assert df["close"].iloc[0] == pytest.approx(100.0)


def test_fetch_binance_raises_when_every_bar_is_unfinished(monkeypatch):
    now_s = 1_700_000_000
    now_ms = now_s * 1000
    monkeypatch.setattr(qd.time, "time", lambda: now_s)
    rows = [_raw_kline(now_ms - 3_600_000, now_ms + 3_600_000, 200.0)]
    monkeypatch.setattr(qd, "_http_get_json", lambda url, params: rows)

    with pytest.raises(RuntimeError, match="마감된 데이터 없음"):
        qd.fetch_binance("BTCUSDT", "1h", "futures")
