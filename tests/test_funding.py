"""Binance 펀딩비 로더 테스트.

실제 API를 호출하는 테스트만 @pytest.mark.network로 표시한다 (CI 제외).
"""

import pandas as pd
import pytest

import quant.data as qd


def _row(ts: str, rate: float = 0.0001, mark: float = 100.0) -> dict:
    return {
        "symbol": "BTCUSDT",
        "fundingTime": int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000),
        "fundingRate": f"{rate}",
        "markPrice": f"{mark}",
        "rateType": "Regular",
    }


def test_funding_normalization_dedupes_and_sorts():
    raw = pd.DataFrame([
        _row("2024-01-02"),
        _row("2024-01-01", mark=""),  # 오래된 응답에는 빈 markPrice가 있다
        _row("2024-01-02", rate=0.0002),
    ])

    out = qd._normalize_funding(raw, "btcusdt")

    assert list(out.columns) == ["funding_rate", "mark_price"]
    assert out.index.is_monotonic_increasing
    assert not out.index.duplicated().any()
    assert len(out) == 2
    assert out.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert out["funding_rate"].iloc[-1] == pytest.approx(0.0002)
    assert out["funding_rate"].dtype == float
    assert pd.isna(out["mark_price"].iloc[0])
    assert out.attrs["market"] == "crypto"
    assert out.attrs["symbol"] == "BTCUSDT"


def test_fetch_funding_without_start_starts_from_earliest(monkeypatch):
    records = [_row(f"2024-01-0{i}") for i in range(1, 6)]
    calls: list[dict] = []

    def fake_get(url, params):
        calls.append(dict(params))
        start = params.get("startTime", 0)
        pool = [r for r in records if r["fundingTime"] >= start]
        return pool[:params["limit"]]

    monkeypatch.setattr(qd, "_http_get_json", fake_get)

    out = qd.fetch_binance_funding("BTCUSDT", limit=2)

    assert len(out) == 5
    assert list(out.index) == [pd.Timestamp(f"2024-01-0{i}", tz="UTC") for i in range(1, 6)]
    assert len(calls) == 3
    assert calls[0]["startTime"] == 1  # Binance는 startTime=0을 무시하므로 1ms부터
    assert calls[1]["startTime"] > calls[0]["startTime"]


def test_fetch_funding_paginates_forward_with_start_and_filters_end(monkeypatch):
    records = [_row(f"2024-01-0{i}") for i in range(1, 6)]
    calls: list[dict] = []

    def fake_get(url, params):
        calls.append(dict(params))
        start = params.get("startTime", 0)
        end = params.get("endTime")
        pool = [r for r in records
                if r["fundingTime"] >= start and (end is None or r["fundingTime"] <= end)]
        return pool[:params["limit"]]

    monkeypatch.setattr(qd, "_http_get_json", fake_get)

    out = qd.fetch_binance_funding("BTCUSDT", start="2024-01-02", end="2024-01-05", limit=2)

    assert list(out.index) == [pd.Timestamp(f"2024-01-0{i}", tz="UTC") for i in (2, 3, 4)]
    assert calls[0]["startTime"] == int(pd.Timestamp("2024-01-02", tz="UTC").timestamp() * 1000)
    assert calls[1]["startTime"] > calls[0]["startTime"]
    assert all(c["endTime"] == int(pd.Timestamp("2024-01-05", tz="UTC").timestamp() * 1000) - 1
               for c in calls)


def test_fetch_funding_raises_when_empty(monkeypatch):
    monkeypatch.setattr(qd, "_http_get_json", lambda url, params: [])

    with pytest.raises(RuntimeError, match="펀딩비 데이터 없음"):
        qd.fetch_binance_funding("BTCUSDT")


def test_load_funding_incremental_uses_last_settlement(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    path = qd._cache_path("binance_funding_BTCUSDT")
    cached = qd._normalize_funding(pd.DataFrame([_row("2024-01-01"), _row("2024-01-02")]), "BTCUSDT")
    qd._write_cache(cached, path)
    calls: list = []

    def fake_fetch(symbol, start=None, end=None, limit=qd.BINANCE_FUNDING_LIMIT, sleep=0.25):
        calls.append(start)
        return qd._normalize_funding(pd.DataFrame([_row("2024-01-03")]), symbol)

    monkeypatch.setattr(qd, "_fetch_binance_funding", fake_fetch)

    out = qd.load_binance_funding("BTCUSDT")

    assert path.suffix == ".parquet"
    assert len(out) == 3
    assert calls == [pd.Timestamp("2024-01-02", tz="UTC") + pd.Timedelta(milliseconds=1)]
    assert len(qd._read_funding_cache(path, "BTCUSDT")) == 3


def test_load_funding_incremental_accepts_tz_aware_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    path = qd._cache_path("binance_funding_BTCUSDT")
    cached = qd._normalize_funding(pd.DataFrame([_row("2024-01-01"), _row("2024-01-02")]), "BTCUSDT")
    qd._write_cache(cached, path)
    captured: dict = {}
    last_ms = int(pd.Timestamp("2024-01-02", tz="UTC").timestamp() * 1000)

    def fake_get(url, params):
        captured.update(params)
        return []

    monkeypatch.setattr(qd, "_http_get_json", fake_get)

    out = qd.load_binance_funding("BTCUSDT")

    assert len(out) == 2
    assert captured["startTime"] == last_ms + 1


def test_load_funding_keeps_cache_when_no_new_settlement(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path)
    path = qd._cache_path("binance_funding_BTCUSDT")
    cached = qd._normalize_funding(pd.DataFrame([_row("2024-01-01"), _row("2024-01-02")]), "BTCUSDT")
    qd._write_cache(cached, path)
    monkeypatch.setattr(qd, "_fetch_binance_funding", lambda *args, **kwargs: qd._empty_funding())

    out = qd.load_binance_funding("BTCUSDT")

    assert len(out) == 2
    assert len(qd._read_funding_cache(path, "BTCUSDT")) == 2


@pytest.mark.network
def test_fetch_binance_funding_real_api():
    try:
        out = qd.fetch_binance_funding("BTCUSDT")
    except Exception as e:  # 네트워크/API 불가
        pytest.skip(f"Binance 펀딩비 로드 실패: {e}")

    assert not out.empty
    assert len(out) > 5000  # 2019-09 상장 이후 전체 이력
    assert out.index[0] < pd.Timestamp("2020-01-01", tz="UTC")
    assert out.index.is_monotonic_increasing
    assert not out.index.duplicated().any()
    assert str(out.index.tz) == "UTC"
    assert out.columns[0] == "funding_rate"
    assert (out["funding_rate"].abs() < 0.05).all()
