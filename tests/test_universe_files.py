"""research/universes/*.yaml과 유니버스 로더/검증 테스트 (네트워크 불필요)."""

from pathlib import Path

import pytest

from scripts.universes import (
    DATASET_FUNDING,
    DATASET_OHLCV,
    Universe,
    build_jobs,
    dedupe_jobs,
    discover_universe_files,
    load_universe_file,
)

UNIVERSE_DIR = Path(__file__).resolve().parent.parent / "research" / "universes"

CRYPTO_SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
)
ETF_CORE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]
ETF_SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_crypto_major_contents():
    universe = load_universe_file(UNIVERSE_DIR / "crypto_major.yaml")

    assert universe.name == "crypto_major"
    assert universe.market == "futures"
    assert universe.asset_class == "crypto"
    assert universe.intervals == ("1d", "4h")
    assert universe.funding is True
    assert universe.symbols == CRYPTO_SYMBOLS


def test_us_etf_contents():
    universe = load_universe_file(UNIVERSE_DIR / "us_etf.yaml")

    assert universe.name == "us_etf"
    assert universe.market == "stock"
    assert universe.asset_class == "stock"
    assert universe.intervals == ("1d",)
    assert universe.funding is False
    assert universe.symbols == tuple(ETF_CORE + ETF_SECTORS)
    assert len(ETF_SECTORS) == 11


def test_us_largecap_contents_are_current_and_flagged():
    universe = load_universe_file(UNIVERSE_DIR / "us_largecap.yaml")

    assert universe.name == "us_largecap"
    assert universe.market == "stock"
    assert universe.intervals == ("1d",)
    assert universe.funding is False
    assert universe.survivorship_bias is True
    assert len(universe.symbols) == 30
    assert len(set(universe.symbols)) == 30
    assert "BRK-B" in universe.symbols

    text = (UNIVERSE_DIR / "us_largecap.yaml").read_text(encoding="utf-8")
    header = "\n".join(text.splitlines()[:3])
    assert "현재 구성종목 기준이라 생존편향 있음" in header


def test_default_universe_dir_has_three_files():
    files = discover_universe_files()

    assert [path.name for path in files] == [
        "crypto_major.yaml",
        "us_etf.yaml",
        "us_largecap.yaml",
    ]


def test_discover_accepts_file_and_directory_and_dedupes():
    target = UNIVERSE_DIR / "us_etf.yaml"
    all_files = discover_universe_files()

    assert discover_universe_files([target]) == [target]
    assert discover_universe_files([UNIVERSE_DIR, target]) == all_files


def test_discover_rejects_missing_paths(tmp_path):
    with pytest.raises(ValueError):
        discover_universe_files([tmp_path / "missing.yaml"])
    with pytest.raises(ValueError):
        discover_universe_files([tmp_path])
    with pytest.raises(TypeError):
        discover_universe_files(str(UNIVERSE_DIR))


def test_defaults_for_minimal_universe(tmp_path):
    crypto = load_universe_file(_write(tmp_path, "defaults.yaml", "market: futures\nsymbols: [btcusdt]\n"))
    assert crypto.name == "defaults"
    assert crypto.intervals == ("1d", "4h")
    assert crypto.symbols == ("BTCUSDT",)
    assert crypto.funding is False

    stock = load_universe_file(_write(tmp_path, "stock.yaml", "market: stock\nsymbols: [spy]\n"))
    assert stock.intervals == ("1d",)


@pytest.mark.parametrize(
    "name,text",
    [
        ("missing_market.yaml", "symbols: [BTCUSDT]\n"),
        ("bad_market.yaml", "market: fx\nsymbols: [BTCUSDT]\n"),
        ("empty_symbols.yaml", "market: futures\nsymbols: []\n"),
        ("dupe_symbols.yaml", "market: futures\nsymbols: [BTCUSDT, btcusdt]\n"),
        ("blank_symbol.yaml", "market: futures\nsymbols: ['  ']\n"),
        ("unknown_interval.yaml", "market: futures\nintervals: [1h]\nsymbols: [BTCUSDT]\n"),
        ("no_daily_interval.yaml", "market: futures\nintervals: [4h]\nsymbols: [BTCUSDT]\n"),
        ("stock_4h.yaml", "market: stock\nintervals: [1d, 4h]\nsymbols: [SPY]\n"),
        ("stock_funding.yaml", "market: stock\nfunding: true\nsymbols: [SPY]\n"),
        ("bad_funding_type.yaml", "market: futures\nfunding: maybe\nsymbols: [BTCUSDT]\n"),
        ("bad_name.yaml", "name: 7\nmarket: futures\nsymbols: [BTCUSDT]\n"),
        ("non_mapping.yaml", "- a\n- b\n"),
    ],
)
def test_invalid_universe_files_are_rejected(tmp_path, name, text):
    with pytest.raises(ValueError):
        load_universe_file(_write(tmp_path, name, text))


def test_build_jobs_crypto_has_daily_four_hour_and_funding():
    universe = load_universe_file(UNIVERSE_DIR / "crypto_major.yaml")
    jobs = build_jobs(universe)

    assert len(jobs) == len(CRYPTO_SYMBOLS) * 3
    assert [(job.symbol, job.dataset, job.interval) for job in jobs[:3]] == [
        ("BTCUSDT", DATASET_OHLCV, "1d"),
        ("BTCUSDT", DATASET_OHLCV, "4h"),
        ("BTCUSDT", DATASET_FUNDING, None),
    ]
    assert all(job.market == "futures" for job in jobs)


def test_build_jobs_stock_has_daily_only():
    universe = load_universe_file(UNIVERSE_DIR / "us_etf.yaml")
    jobs = build_jobs(universe)

    assert len(jobs) == len(ETF_CORE + ETF_SECTORS)
    assert all(job.dataset == DATASET_OHLCV and job.interval == "1d" for job in jobs)
    assert all(job.market == "stock" for job in jobs)


def test_dedupe_jobs_keeps_first_occurrence():
    first = Universe(
        name="first",
        path=Path("first.yaml"),
        market="futures",
        intervals=("1d",),
        funding=False,
        symbols=("BTCUSDT",),
    )
    second = Universe(
        name="second",
        path=Path("second.yaml"),
        market="futures",
        intervals=("1d",),
        funding=False,
        symbols=("BTCUSDT",),
    )

    jobs = dedupe_jobs([*build_jobs(first), *build_jobs(second)])

    assert [job.universe for job in jobs] == ["first"]
