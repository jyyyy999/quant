"""parquet 캐시 데이터 품질 요약.

`data/*.parquet`를 스캔해 종목·데이터셋별 기간, 결측(NaN/빠진 봉),
일간 ±50% 초과 이상치를 표로 출력한다. 네트워크를 쓰지 않는다.

예) ::

    python scripts/data_report.py
    python scripts/data_report.py --data-dir /tmp/quant-cache
    python scripts/data_report.py --threshold 0.3 --max-details 10
"""

# ruff: noqa: E402  (스크립트를 `python scripts/...`로 직접 실행할 때 프로젝트 루트를 sys.path에 추가)

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import quant.data as qd

DATASET_OHLCV = "ohlcv"
DATASET_FUNDING = "funding"
DEFAULT_THRESHOLD = 0.5

_BINANCE_OHLCV_RE = re.compile(
    r"^binance_(?P<market>futures|spot)_(?P<symbol>.+)_(?P<interval>[0-9A-Za-z]+)\.parquet$"
)
_YFINANCE_OHLCV_RE = re.compile(r"^yfinance_(?P<symbol>.+)_(?P<interval>[0-9A-Za-z]+)\.parquet$")
_FUNDING_RE = re.compile(r"^binance_funding_(?P<symbol>.+)\.parquet$")


@dataclass(frozen=True)
class CacheEntry:
    path: Path
    market: str
    symbol: str
    dataset: str
    interval: str | None


@dataclass(frozen=True)
class CacheStats:
    entry: CacheEntry
    rows: int
    start: str
    end: str
    missing_values: int
    missing_bars: int | None
    outlier_count: int
    max_abs_daily_return: float | None
    outliers: tuple[tuple[str, float], ...]

    @property
    def kind(self) -> str:
        return self.entry.interval or self.entry.dataset


def parse_cache_filename(name: str) -> CacheEntry | None:
    """캐시 파일명을 해석한다. 알 수 없는 이름이면 None."""
    match = _FUNDING_RE.match(name)
    if match:
        return CacheEntry(Path(name), "crypto", match["symbol"], DATASET_FUNDING, None)
    match = _YFINANCE_OHLCV_RE.match(name)
    if match:
        return CacheEntry(Path(name), "stock", match["symbol"], DATASET_OHLCV, match["interval"])
    match = _BINANCE_OHLCV_RE.match(name)
    if match:
        return CacheEntry(Path(name), "crypto", match["symbol"], DATASET_OHLCV, match["interval"])
    return None


def _kind_order(entry: CacheEntry) -> int:
    if entry.dataset == DATASET_FUNDING:
        return 2
    return {"1d": 0, "4h": 1}.get(entry.interval or "", 9)


def discover_cache_files(data_dir: str | Path) -> tuple[list[CacheEntry], list[Path]]:
    """디렉터리의 parquet을 해석해 정렬된 캐시 목록과 무시한 파일 목록을 돌려준다."""
    entries: list[CacheEntry] = []
    unknown: list[Path] = []
    for path in sorted(Path(data_dir).glob("*.parquet")):
        parsed = parse_cache_filename(path.name)
        if parsed is None:
            unknown.append(path)
            continue
        entries.append(replace(parsed, path=path))
    entries.sort(
        key=lambda e: (
            0 if e.market == "crypto" else 1,
            e.symbol,
            _kind_order(e),
        )
    )
    return entries, unknown


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    index = pd.DatetimeIndex(out.index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    out.index = index
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def compute_stats(
    entry: CacheEntry,
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> CacheStats:
    """캐시 하나의 기간·결측·이상치를 계산한다."""
    df = _normalize_index(df)
    if df.empty:
        raise ValueError("빈 데이터")
    rows = len(df)
    start = df.index[0].strftime("%Y-%m-%d")
    end = df.index[-1].strftime("%Y-%m-%d")

    if entry.dataset == DATASET_FUNDING:
        if "funding_rate" not in df.columns:
            raise ValueError("funding_rate 컬럼이 없습니다")
        return CacheStats(
            entry=entry,
            rows=rows,
            start=start,
            end=end,
            missing_values=int(df["funding_rate"].isna().sum()),
            missing_bars=None,
            outlier_count=0,
            max_abs_daily_return=None,
            outliers=(),
        )

    missing_columns = [column for column in qd.OHLCV if column not in df.columns]
    if missing_columns:
        raise ValueError(f"OHLCV 컬럼 누락: {missing_columns}")

    missing_bars: int | None = None
    if entry.market == "crypto" and entry.interval:
        step = qd.interval_to_timedelta(entry.interval)
        expected = len(pd.date_range(df.index[0], df.index[-1], freq=step))
        missing_bars = max(0, expected - rows)

    close = df["close"].astype(float)
    daily = close.resample("1D").last().dropna()
    returns = daily.pct_change(fill_method=None).dropna()
    flagged = returns[returns.abs() > threshold]
    outliers = tuple(
        (timestamp.strftime("%Y-%m-%d"), float(value)) for timestamp, value in flagged.items()
    )
    max_abs = float(returns.abs().max()) if len(returns) else None

    return CacheStats(
        entry=entry,
        rows=rows,
        start=start,
        end=end,
        missing_values=int(df[qd.OHLCV].isna().sum().sum()),
        missing_bars=missing_bars,
        outlier_count=len(outliers),
        max_abs_daily_return=max_abs,
        outliers=outliers,
    )


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    separator = "  "
    lines = [separator.join(header.ljust(widths[i]) for i, header in enumerate(headers))]
    lines.append(separator.join("-" * width for width in widths))
    for row in rows:
        lines.append(separator.join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _format_max_return(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _print_report(
    stats: list[CacheStats],
    unknown: list[Path],
    failures: list[tuple[CacheEntry, str]],
    data_dir: Path,
    threshold: float,
    max_details: int,
) -> None:
    print(f"데이터 캐시 요약: {data_dir}")
    print()

    headers = ["market", "symbol", "kind", "rows", "start", "end", "nan", "gaps", "outliers", "max_abs_day"]
    rows = [
        [
            "crypto" if item.entry.market == "crypto" else "stock",
            item.entry.symbol,
            item.kind,
            str(item.rows),
            item.start,
            item.end,
            str(item.missing_values),
            "-" if item.missing_bars is None else str(item.missing_bars),
            str(item.outlier_count),
            _format_max_return(item.max_abs_daily_return),
        ]
        for item in stats
    ]
    print(_format_table(headers, rows))
    print()
    print("[설명]")
    print("- kind: 1d/4h = OHLCV 봉, funding = 펀딩비 정산 (기간은 봉/정산 시작 시각, UTC)")
    print("- nan: OHLCV 컬럼의 NaN 셀 수 (funding은 funding_rate)")
    print("- gaps: 크립토 고정 간격 격자 대비 빠진 봉 수 (주식·펀딩은 '-')")
    print(f"- outliers: 일간 종가 수익률 절댓값 {threshold:.0%} 초과 (4h는 일별 마지막 종가로 리샘플)")

    details = [(item.entry.symbol, item.kind, date, value) for item in stats for date, value in item.outliers]
    if details:
        print()
        print(f"이상치 상세 ({threshold:.0%} 초과, 최대 {max_details}건):")
        for symbol, kind, date, value in details[:max_details]:
            print(f"  {symbol:<10} {kind:<8} {date}  {value * 100:+.2f}%")
        if len(details) > max_details:
            print(f"  ... 외 {len(details) - max_details}건")

    if unknown:
        names = ", ".join(path.name for path in unknown[:5])
        suffix = "" if len(unknown) <= 5 else f" 외 {len(unknown) - 5}개"
        print()
        print(f"이름을 해석하지 못한 parquet {len(unknown)}개(무시): {names}{suffix}")

    if failures:
        print()
        print(f"읽기 실패 {len(failures)}건:")
        for entry, error in failures:
            print(f"  - {entry.path.name}: {error}")

    print()
    print(f"총 {len(stats) + len(failures)}개 캐시 · 정상 {len(stats)} · 읽기 실패 {len(failures)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="parquet 캐시 데이터 품질 요약")
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=None,
        help="캐시 디렉터리 (기본: quant.data.DATA_DIR)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="이상치 기준 일간 수익률 절댓값 (기본 0.5 = 50%%)",
    )
    parser.add_argument(
        "--max-details",
        type=int,
        default=30,
        help="이상치 상세 최대 건수 (기본 30)",
    )
    args = parser.parse_args(argv)

    if args.threshold <= 0:
        print("[인자 오류] --threshold는 0보다 커야 합니다", file=sys.stderr)
        return 2
    if args.max_details < 0:
        print("[인자 오류] --max-details는 0 이상이어야 합니다", file=sys.stderr)
        return 2

    data_dir = args.data_dir if args.data_dir is not None else qd.DATA_DIR
    if not data_dir.is_dir():
        print(f"[오류] 캐시 디렉터리가 없습니다: {data_dir}", file=sys.stderr)
        return 1

    entries, unknown = discover_cache_files(data_dir)
    if not entries:
        print(f"[오류] 해석 가능한 parquet 캐시가 없습니다: {data_dir}", file=sys.stderr)
        if unknown:
            print(f"  무시한 파일: {', '.join(path.name for path in unknown)}", file=sys.stderr)
        return 1

    stats: list[CacheStats] = []
    failures: list[tuple[CacheEntry, str]] = []
    for entry in entries:
        try:
            frame = pd.read_parquet(entry.path)
            stats.append(compute_stats(entry, frame, threshold=args.threshold))
        except Exception as e:
            failures.append((entry, f"{type(e).__name__}: {e}"))

    _print_report(stats, unknown, failures, data_dir, args.threshold, args.max_details)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
