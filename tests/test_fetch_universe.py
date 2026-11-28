"""scripts/fetch_universe.py 테스트 (네트워크 불필요, 로더는 monkeypatch)."""

from pathlib import Path

import pandas as pd
import pytest

import quant.data as qd
from scripts.fetch_universe import _stale_cache_warning, fetch_universes, main
from scripts.universes import Universe


def _ohlcv(index: pd.DatetimeIndex, base: float = 100.0) -> pd.DataFrame:
    close = pd.Series(base + pd.RangeIndex(len(index)), index=index, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        },
        index=index,
    )


def _funding(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"funding_rate": 0.0001, "mark_price": 1.0}, index=index)


@pytest.fixture
def calls(monkeypatch):
    recorded: list[tuple] = []

    def fake_binance(symbol, interval="1d", market="futures", start=None, end=None,
                     use_cache=True, refresh=False):
        recorded.append(("binance", symbol, interval, market, refresh))
        return _ohlcv(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))

    def fake_yfinance(symbol, interval="1d", start=None, end=None, use_cache=True,
                      refresh=False, max_age_hours=12.0):
        recorded.append(("yfinance", symbol, interval, refresh))
        return _ohlcv(pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC"))

    def fake_funding(symbol, start=None, end=None, use_cache=True, refresh=False):
        recorded.append(("funding", symbol, refresh))
        return _funding(pd.date_range("2024-01-01", periods=4, freq="8h", tz="UTC"))

    monkeypatch.setattr(qd, "load_binance", fake_binance)
    monkeypatch.setattr(qd, "load_yfinance", fake_yfinance)
    monkeypatch.setattr(qd, "load_binance_funding", fake_funding)
    return recorded


def _crypto(symbols=("BTCUSDT", "ETHUSDT"), *, intervals=("1d", "4h"), funding=True,
            name="crypto_test") -> Universe:
    return Universe(
        name=name,
        path=Path(f"{name}.yaml"),
        market="futures",
        intervals=intervals,
        funding=funding,
        symbols=symbols,
    )


def _write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "universe.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_fetch_crypto_fetches_daily_four_hour_and_funding(calls, tmp_path, capsys):
    summary = fetch_universes([_crypto()], data_dir=tmp_path, progress=True)

    assert summary.ok
    assert summary.total == 6
    assert summary.successes == 6
    assert summary.cache_dir == tmp_path
    assert calls == [
        ("binance", "BTCUSDT", "1d", "futures", False),
        ("binance", "BTCUSDT", "4h", "futures", False),
        ("funding", "BTCUSDT", False),
        ("binance", "ETHUSDT", "1d", "futures", False),
        ("binance", "ETHUSDT", "4h", "futures", False),
        ("funding", "ETHUSDT", False),
    ]

    out = capsys.readouterr().out
    assert "[  1/6]" in out
    assert "BTCUSDT" in out
    assert "funding" in out
    assert "완료: 6/6 성공" in out


def test_fetch_stock_uses_yfinance_only(calls, tmp_path):
    universe = Universe(
        name="stock_test",
        path=Path("stock_test.yaml"),
        market="stock",
        intervals=("1d",),
        funding=False,
        symbols=("SPY", "QQQ"),
    )

    summary = fetch_universes([universe], data_dir=tmp_path, progress=False)

    assert summary.total == 2
    assert summary.successes == 2
    assert calls == [
        ("yfinance", "SPY", "1d", False),
        ("yfinance", "QQQ", "1d", False),
    ]


def test_fetch_continues_after_failures_and_lists_them(monkeypatch, tmp_path, capsys):
    def fake_binance(symbol, interval="1d", market="futures", start=None, end=None,
                     use_cache=True, refresh=False):
        if symbol == "ETHUSDT":
            raise RuntimeError("boom\nsecond line")
        return _ohlcv(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))

    def fake_funding(symbol, start=None, end=None, use_cache=True, refresh=False):
        return _funding(pd.date_range("2024-01-01", periods=4, freq="8h", tz="UTC"))

    monkeypatch.setattr(qd, "load_binance", fake_binance)
    monkeypatch.setattr(qd, "load_binance_funding", fake_funding)

    summary = fetch_universes([_crypto()], data_dir=tmp_path, progress=True)

    assert not summary.ok
    assert summary.total == 6
    assert summary.successes == 4
    assert len(summary.failures) == 2
    assert {failure.job.symbol for failure in summary.failures} == {"ETHUSDT"}
    assert "boom second line" in summary.failures[0].error

    out = capsys.readouterr().out
    assert "완료: 4/6 성공, 2 실패" in out
    assert "실패 목록" in out
    assert "ETHUSDT 1d" in out


def test_fetch_marks_stale_binance_cache_fallback_as_failure(monkeypatch, tmp_path, capsys):
    def fake_binance(symbol, interval="1d", market="futures", start=None, end=None,
                     use_cache=True, refresh=False):
        print("[data] 증분 업데이트 실패, 캐시 사용: HTTP 429")
        return _ohlcv(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))

    monkeypatch.setattr(qd, "load_binance", fake_binance)

    summary = fetch_universes(
        [_crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False)],
        data_dir=tmp_path,
        progress=True,
    )

    assert not summary.ok
    assert summary.total == 1
    assert summary.successes == 0
    assert len(summary.failures) == 1
    assert "StaleCacheError" in summary.failures[0].error
    assert "캐시 사용" in summary.failures[0].error

    out = capsys.readouterr().out
    assert "STALE" in out
    assert "완료: 0/1 성공, 1 실패" in out
    assert "실패 목록" in out
    assert "BTCUSDT 1d" in out


def test_fetch_marks_stale_yfinance_cache_fallback_as_failure(monkeypatch, tmp_path):
    def fake_yfinance(symbol, interval="1d", start=None, end=None, use_cache=True,
                      refresh=False, max_age_hours=12.0):
        print("[data] yfinance 다운로드 실패, 오래된 캐시 사용: HTTP 403")
        return _ohlcv(pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC"))

    monkeypatch.setattr(qd, "load_yfinance", fake_yfinance)
    universe = Universe(
        name="stock_stale",
        path=Path("stock_stale.yaml"),
        market="stock",
        intervals=("1d",),
        funding=False,
        symbols=("SPY",),
    )

    summary = fetch_universes([universe], data_dir=tmp_path, progress=False)

    assert not summary.ok
    assert summary.successes == 0
    assert len(summary.failures) == 1
    assert "오래된 캐시 사용" in summary.failures[0].error


def test_fetch_marks_stale_funding_cache_fallback_as_failure(monkeypatch, tmp_path):
    def fake_binance(symbol, interval="1d", market="futures", start=None, end=None,
                     use_cache=True, refresh=False):
        return _ohlcv(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))

    def fake_funding(symbol, start=None, end=None, use_cache=True, refresh=False):
        print("[data] 펀딩비 증분 업데이트 실패, 캐시 사용: timeout")
        return _funding(pd.date_range("2024-01-01", periods=4, freq="8h", tz="UTC"))

    monkeypatch.setattr(qd, "load_binance", fake_binance)
    monkeypatch.setattr(qd, "load_binance_funding", fake_funding)

    summary = fetch_universes(
        [_crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=True)],
        data_dir=tmp_path,
        progress=False,
    )

    assert summary.total == 2
    assert summary.successes == 1
    assert len(summary.failures) == 1
    assert summary.failures[0].job.dataset == "funding"
    assert "펀딩비 증분 업데이트 실패" in summary.failures[0].error


def test_fetch_keeps_non_fallback_loader_output(monkeypatch, tmp_path, capsys):
    def fake_binance(symbol, interval="1d", market="futures", start=None, end=None,
                     use_cache=True, refresh=False):
        print("[data] 새 캐시 파일 생성")
        return _ohlcv(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))

    monkeypatch.setattr(qd, "load_binance", fake_binance)

    summary = fetch_universes(
        [_crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False)],
        data_dir=tmp_path,
        progress=False,
    )

    assert summary.ok
    assert "[data] 새 캐시 파일 생성" in capsys.readouterr().out


@pytest.mark.parametrize(
    "message",
    [
        "[data] 증분 업데이트 실패, 캐시 사용: HTTP 429",
        "[data] 펀딩비 증분 업데이트 실패, 캐시 사용: timeout",
        "[data] yfinance 다운로드 실패, 오래된 캐시 사용: HTTP 403",
    ],
)
def test_stale_cache_warning_matches_loader_messages(message):
    assert _stale_cache_warning(f"noise\n{message}\n") == message


def test_stale_cache_warning_ignores_normal_output():
    assert _stale_cache_warning("[data] 새 캐시 파일 생성") is None


def test_fetch_dedupes_jobs_across_universes(calls, tmp_path):
    first = _crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False, name="first")
    second = _crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False, name="second")

    summary = fetch_universes([first, second], data_dir=tmp_path, progress=False)

    assert summary.total == 1
    assert len(calls) == 1


def test_fetch_overrides_and_restores_data_dir(calls, tmp_path, monkeypatch):
    original = tmp_path / "original"
    monkeypatch.setattr(qd, "DATA_DIR", original)

    summary = fetch_universes(
        [_crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False)],
        data_dir=tmp_path / "custom",
        progress=False,
    )

    assert summary.cache_dir == tmp_path / "custom"
    assert qd.DATA_DIR == original


def test_refresh_is_forwarded_to_loaders(calls, tmp_path):
    fetch_universes(
        [_crypto(symbols=("BTCUSDT",), intervals=("1d",), funding=False)],
        data_dir=tmp_path,
        progress=False,
        refresh=True,
    )

    assert calls == [("binance", "BTCUSDT", "1d", "futures", True)]


def test_main_returns_zero_for_valid_universe(calls, tmp_path, capsys):
    path = _write_yaml(
        tmp_path,
        "name: cli_test\nmarket: futures\nintervals: [1d]\nfunding: false\nsymbols: [BTCUSDT]\n",
    )

    code = main([str(path), "--data-dir", str(tmp_path / "cache"), "--no-progress"])

    assert code == 0
    out = capsys.readouterr().out
    assert "완료: 1/1 성공" in out
    assert calls == [("binance", "BTCUSDT", "1d", "futures", False)]


def test_main_returns_two_for_invalid_universe(tmp_path, capsys):
    path = _write_yaml(tmp_path, "market: bogus\nsymbols: [BTCUSDT]\n")

    code = main([str(path), "--data-dir", str(tmp_path / "cache")])

    assert code == 2
    assert "설정 오류" in capsys.readouterr().err


def test_main_returns_two_for_missing_universe(tmp_path, capsys):
    code = main([str(tmp_path / "missing.yaml")])

    assert code == 2
    assert "설정 오류" in capsys.readouterr().err


def test_main_returns_one_when_every_job_fails(monkeypatch, tmp_path, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(qd, "load_binance", fail)
    path = _write_yaml(
        tmp_path,
        "name: cli_fail\nmarket: futures\nintervals: [1d]\nfunding: false\nsymbols: [BTCUSDT]\n",
    )

    code = main([str(path), "--data-dir", str(tmp_path / "cache"), "--no-progress"])

    assert code == 1
    assert "실패 목록" in capsys.readouterr().out
