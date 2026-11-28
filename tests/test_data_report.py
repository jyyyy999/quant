"""scripts/data_report.py 테스트 (네트워크 불필요)."""

import pandas as pd
import pytest

from scripts.data_report import (
    DATASET_FUNDING,
    DATASET_OHLCV,
    compute_stats,
    discover_cache_files,
    main,
    parse_cache_filename,
)


def _frame(index: pd.DatetimeIndex, closes: list[float]) -> pd.DataFrame:
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1000.0,
        },
        index=index,
    )


def _entry(name: str):
    entry = parse_cache_filename(name)
    assert entry is not None
    return entry


@pytest.mark.parametrize(
    "name,market,symbol,dataset,interval",
    [
        ("binance_futures_BTCUSDT_1d.parquet", "crypto", "BTCUSDT", DATASET_OHLCV, "1d"),
        ("binance_spot_ETHUSDT_4h.parquet", "crypto", "ETHUSDT", DATASET_OHLCV, "4h"),
        ("yfinance_BRK-B_1d.parquet", "stock", "BRK-B", DATASET_OHLCV, "1d"),
        ("binance_funding_SOLUSDT.parquet", "crypto", "SOLUSDT", DATASET_FUNDING, None),
    ],
)
def test_parse_cache_filename(name, market, symbol, dataset, interval):
    entry = parse_cache_filename(name)

    assert entry is not None
    assert entry.market == market
    assert entry.symbol == symbol
    assert entry.dataset == dataset
    assert entry.interval == interval


@pytest.mark.parametrize(
    "name",
    ["misc.parquet", "binance_futures_BTCUSDT.parquet", "yfinance_SPY.parquet", "BTCUSDT_1d.parquet"],
)
def test_parse_cache_filename_rejects_unknown(name):
    assert parse_cache_filename(name) is None


def test_compute_stats_crypto_daily_reports_gap_and_outlier():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-04"], tz="UTC")
    frame = _frame(index, [100.0, 100.0, 160.0])
    frame.loc[index[1], "volume"] = float("nan")

    stats = compute_stats(_entry("binance_futures_TEST_1d.parquet"), frame)

    assert stats.rows == 3
    assert stats.start == "2024-01-01"
    assert stats.end == "2024-01-04"
    assert stats.missing_values == 1
    assert stats.missing_bars == 1
    assert stats.outlier_count == 1
    assert stats.outliers == (("2024-01-04", pytest.approx(0.6)),)
    assert stats.max_abs_daily_return == pytest.approx(0.6)


def test_compute_stats_four_hour_resamples_to_daily():
    index = pd.date_range("2024-01-01", periods=8, freq="4h", tz="UTC")
    frame = _frame(index, [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 160.0])

    stats = compute_stats(_entry("binance_futures_TEST_4h.parquet"), frame)

    assert stats.rows == 8
    assert stats.missing_bars == 0
    assert stats.outlier_count == 1
    assert stats.outliers[0][0] == "2024-01-02"
    assert stats.outliers[0][1] == pytest.approx(0.6)


def test_compute_stats_stock_has_no_gap_estimate():
    index = pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC")
    frame = _frame(index, [100.0, 101.0, 102.0, 103.0, 104.0])

    stats = compute_stats(_entry("yfinance_SPY_1d.parquet"), frame)

    assert stats.rows == 5
    assert stats.missing_bars is None
    assert stats.missing_values == 0
    assert stats.outlier_count == 0


def test_compute_stats_funding_reports_nan_only():
    index = pd.date_range("2024-01-01", periods=4, freq="8h", tz="UTC")
    frame = pd.DataFrame({"funding_rate": [0.0001, float("nan"), 0.0002, 0.0001]}, index=index)

    stats = compute_stats(_entry("binance_funding_BTCUSDT.parquet"), frame)

    assert stats.rows == 4
    assert stats.missing_values == 1
    assert stats.missing_bars is None
    assert stats.outlier_count == 0
    assert stats.max_abs_daily_return is None


def test_compute_stats_rejects_bad_frames():
    index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")

    with pytest.raises(ValueError, match="컬럼"):
        compute_stats(_entry("binance_futures_TEST_1d.parquet"), pd.DataFrame({"close": [1.0, 2.0]}, index=index))
    with pytest.raises(ValueError, match="funding_rate"):
        compute_stats(_entry("binance_funding_TEST.parquet"), pd.DataFrame({"x": [1, 2]}, index=index))


def test_discover_sorts_entries_and_reports_unknown(tmp_path):
    names = [
        "yfinance_SPY_1d.parquet",
        "binance_futures_BTCUSDT_4h.parquet",
        "binance_futures_BTCUSDT_1d.parquet",
        "binance_funding_ETHUSDT.parquet",
        "misc.parquet",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"")

    entries, unknown = discover_cache_files(tmp_path)

    assert [entry.path.name for entry in entries] == [
        "binance_futures_BTCUSDT_1d.parquet",
        "binance_futures_BTCUSDT_4h.parquet",
        "binance_funding_ETHUSDT.parquet",
        "yfinance_SPY_1d.parquet",
    ]
    assert [path.name for path in unknown] == ["misc.parquet"]


def test_main_prints_summary_and_outliers(tmp_path, capsys):
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    _frame(index, [100.0, 100.0, 160.0, 160.0]).to_parquet(
        tmp_path / "binance_futures_BTCUSDT_1d.parquet"
    )
    _frame(index, [200.0, 201.0, 202.0, 203.0]).to_parquet(tmp_path / "yfinance_SPY_1d.parquet")

    code = main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "데이터 캐시 요약" in out
    assert "max_abs_day" in out
    assert "BTCUSDT" in out
    assert "SPY" in out
    assert "이상치 상세" in out
    assert "+60.00%" in out


def test_main_limits_outlier_details(tmp_path, capsys):
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    _frame(index, [100.0, 160.0, 100.0, 160.0]).to_parquet(
        tmp_path / "binance_futures_BTCUSDT_1d.parquet"
    )

    code = main([str(tmp_path), "--max-details", "1"])

    out = capsys.readouterr().out
    assert code == 0
    assert "이상치 상세" in out
    assert "외 1건" in out


def test_main_reports_read_failures_but_keeps_good_rows(tmp_path, capsys):
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    _frame(index, [100.0, 101.0, 102.0]).to_parquet(tmp_path / "yfinance_SPY_1d.parquet")
    (tmp_path / "binance_futures_BAD_1d.parquet").write_text("not parquet", encoding="utf-8")

    code = main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 1
    assert "SPY" in out
    assert "읽기 실패" in out
    assert "binance_futures_BAD_1d.parquet" in out


def test_main_errors_when_no_cache(tmp_path, capsys):
    code = main([str(tmp_path)])

    assert code == 1
    assert "캐시가 없습니다" in capsys.readouterr().err


def test_main_errors_when_only_unknown_files(tmp_path, capsys):
    (tmp_path / "misc.parquet").write_bytes(b"")

    code = main([str(tmp_path)])

    assert code == 1
    assert "해석 가능한 parquet 캐시가 없습니다" in capsys.readouterr().err


def test_main_rejects_bad_threshold(tmp_path, capsys):
    code = main([str(tmp_path), "--threshold", "0"])

    assert code == 2
    assert "0보다 커야" in capsys.readouterr().err
