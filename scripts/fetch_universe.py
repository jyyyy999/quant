"""유니버스 YAML → parquet 캐시 수집.

`research/universes/*.yaml`에 정의된 종목의 OHLCV(1d, 크립토는 4h)와
크립토 USDT-M 펀딩비를 기존 로더(`quant.data`)로 받아 `data/*.parquet` 캐시를 채운다.
네트워크가 필요하며, 실패한 작업은 모아서 마지막에 출력한다.

예) ::

    python scripts/fetch_universe.py
    python scripts/fetch_universe.py research/universes/crypto_major.yaml --refresh
    python scripts/fetch_universe.py --data-dir /tmp/quant-cache
"""

# ruff: noqa: E402  (스크립트를 `python scripts/...`로 직접 실행할 때 프로젝트 루트를 sys.path에 추가)

from __future__ import annotations

import argparse
import re
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quant.data as qd
from scripts.universes import (
    DATASET_FUNDING,
    Job,
    Universe,
    build_jobs,
    dedupe_jobs,
    discover_universe_files,
    load_universe_file,
)

# 로더는 네트워크 실패 시 기존 캐시를 반환하면서 이 형식의 경고를 stdout에 남긴다.
_STALE_CACHE_RE = re.compile(r"^\[data\].*실패.*캐시 사용.*$", re.MULTILINE)


class StaleCacheError(RuntimeError):
    """로더가 네트워크/API 실패 후 오래된 캐시를 반환한 경우."""


@dataclass(frozen=True)
class FetchFailure:
    job: Job
    error: str


@dataclass
class FetchSummary:
    cache_dir: Path
    total: int
    successes: int
    failures: list[FetchFailure]

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def failed_jobs(self) -> list[Job]:
        return [failure.job for failure in self.failures]


@contextmanager
def _data_dir_override(data_dir: str | Path | None):
    """호출 동안만 `quant.data.DATA_DIR`을 바꾸고 복원한다."""
    if data_dir is None:
        yield qd.DATA_DIR
        return
    old = qd.DATA_DIR
    qd.DATA_DIR = Path(data_dir)
    try:
        yield qd.DATA_DIR
    finally:
        qd.DATA_DIR = old


def _stale_cache_warning(output: str) -> str | None:
    """로더 출력에서 '오래된 캐시 사용' 폴백 경고를 찾는다."""
    match = _STALE_CACHE_RE.search(output)
    return match.group(0).strip() if match else None


def _load_job(job: Job, refresh: bool):
    """기존 로더로 한 작업을 받아 캐시에 쓴다.

    로더는 네트워크 실패 시 예외 대신 기존 캐시를 반환하며 stdout에
    `[data] ... 캐시 사용: ...` 경고를 출력한다. 이를 성공으로 세지 않도록
    출력을 캡처해 경고가 있으면 `StaleCacheError`로 알린다.
    """
    buffer = StringIO()
    with redirect_stdout(buffer):
        if job.dataset == DATASET_FUNDING:
            df = qd.load_binance_funding(job.symbol, refresh=refresh)
        elif job.market == "stock":
            df = qd.load_yfinance(job.symbol, job.interval, refresh=refresh)
        else:
            df = qd.load_binance(job.symbol, job.interval, job.market, refresh=refresh)

    captured = buffer.getvalue()
    warning = _stale_cache_warning(captured)
    if warning is not None:
        raise StaleCacheError(warning)
    if captured:  # 폴백 경고가 아닌 로더 출력은 그대로 보여준다
        sys.stdout.write(captured)
    return df


def _describe(job: Job, df) -> str:
    if df is None or len(df) == 0:
        return "0 rows"
    start = df.index[0].strftime("%Y-%m-%d")
    end = df.index[-1].strftime("%Y-%m-%d")
    if job.dataset == DATASET_FUNDING:
        return f"{len(df)}회 정산 {start}~{end}"
    return f"{len(df)} bars {start}~{end}"


def _short_error(exc: Exception, limit: int = 300) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _progress_line(index: int, total: int, job: Job, status: str, detail: str) -> str:
    percent = int(round(100 * index / total)) if total else 100
    label = job.interval or job.dataset
    head = f"[{index:>3}/{total}] {percent:>3}%  {job.symbol:<10} {label:<8}"
    return f"{head} {status:<4} {detail}".rstrip()


def fetch_universes(
    universes: list[Universe],
    *,
    refresh: bool = False,
    progress: bool = True,
    data_dir: str | Path | None = None,
) -> FetchSummary:
    """유니버스 목록의 모든 작업을 수집하고 요약을 돌려준다.

    실패한 작업이 있어도 나머지를 계속 진행한다. `refresh=True`면 기존 캐시를
    무시하고 전체 이력을 다시 받아 덮어쓴다.
    """
    jobs = dedupe_jobs([job for universe in universes for job in build_jobs(universe)])
    failures: list[FetchFailure] = []
    successes = 0

    with _data_dir_override(data_dir) as cache_dir:
        if progress:
            print(
                f"유니버스 {len(universes)}개 · 수집 작업 {len(jobs)}개 · 캐시: {cache_dir}",
                flush=True,
            )
        for index, job in enumerate(jobs, start=1):
            try:
                df = _load_job(job, refresh)
            except Exception as e:
                error = _short_error(e)
                failures.append(FetchFailure(job, error))
                if progress:
                    status = "STALE" if isinstance(e, StaleCacheError) else "FAIL"
                    print(_progress_line(index, len(jobs), job, status, error), flush=True)
            else:
                successes += 1
                if progress:
                    print(_progress_line(index, len(jobs), job, "ok", _describe(job, df)), flush=True)

        if failures:
            print(f"완료: {successes}/{len(jobs)} 성공, {len(failures)} 실패", flush=True)
            print("실패 목록:", flush=True)
            for failure in failures:
                print(f"  - {failure.job.symbol} {failure.job.label}: {failure.error}", flush=True)
        else:
            print(f"완료: {successes}/{len(jobs)} 성공 (실패 없음)", flush=True)

        return FetchSummary(
            cache_dir=Path(cache_dir),
            total=len(jobs),
            successes=successes,
            failures=failures,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="유니버스 YAML → parquet 캐시 수집")
    parser.add_argument(
        "universes",
        nargs="*",
        help="유니버스 YAML 파일/디렉터리 (기본: research/universes)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="캐시 디렉터리 (기본: quant.data.DATA_DIR)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="캐시를 무시하고 전체 이력을 다시 받는다",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="작업별 진행률을 출력하지 않는다",
    )
    args = parser.parse_args(argv)

    try:
        paths = discover_universe_files(args.universes or None)
        universes = [load_universe_file(path) for path in paths]
    except (OSError, ValueError) as e:
        print(f"[설정 오류] {e}", file=sys.stderr)
        return 2

    summary = fetch_universes(
        universes,
        refresh=args.refresh,
        progress=not args.no_progress,
        data_dir=args.data_dir,
    )
    return 0 if summary.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
