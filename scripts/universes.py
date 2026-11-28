"""유니버스 YAML 로딩·검증과 수집 작업(job) 정의.

`research/universes/*.yaml` 스키마::

    name: 유니버스 이름 (생략하면 파일명)
    description: 설명 (선택)
    market: futures | spot | stock   # futures/spot = Binance, stock = yfinance
    intervals: [1d, 4h]              # 주식은 1d만, 크립토는 1d/4h
    funding: true | false            # 크립토만 true 가능
    survivorship_bias: true | false  # 생존편향 표시 (선택)
    symbols: [BTCUSDT, ...]

이 모듈은 네트워크를 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CRYPTO_MARKETS = ("futures", "spot")
MARKETS = (*CRYPTO_MARKETS, "stock")
SUPPORTED_INTERVALS = ("1d", "4h")
DEFAULT_UNIVERSE_DIR = Path(__file__).resolve().parent.parent / "research" / "universes"

DATASET_OHLCV = "ohlcv"
DATASET_FUNDING = "funding"


@dataclass(frozen=True)
class Universe:
    """검증된 유니버스 정의."""

    name: str
    path: Path
    market: str
    intervals: tuple[str, ...]
    funding: bool
    symbols: tuple[str, ...]
    description: str = ""
    survivorship_bias: bool = False

    @property
    def asset_class(self) -> str:
        return "stock" if self.market == "stock" else "crypto"


@dataclass(frozen=True)
class Job:
    """한 종목·데이터셋·간격의 수집 작업."""

    universe: str
    market: str
    symbol: str
    dataset: str
    interval: str | None

    @property
    def label(self) -> str:
        return self.interval or self.dataset

    @property
    def key(self) -> tuple[str, str, str, str | None]:
        """유니버스가 달라도 같은 데이터를 가리키는지 판별하는 키."""
        return (self.market, self.symbol, self.dataset, self.interval)


def _parse_bool(data: dict, key: str, default: bool = False) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key}는 true/false여야 합니다: {value!r}")
    return value


def _parse_symbols(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("symbols는 비어 있지 않은 리스트여야 합니다")
    symbols: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"심볼은 비어 있지 않은 문자열이어야 합니다: {item!r}")
        symbol = item.strip().upper()
        if any(ch.isspace() for ch in symbol):
            raise ValueError(f"심볼에 공백이 있습니다: {item!r}")
        if symbol in symbols:
            raise ValueError(f"중복 심볼: {symbol}")
        symbols.append(symbol)
    return tuple(symbols)


def _parse_intervals(raw: object, market: str) -> tuple[str, ...]:
    if raw is None:
        return ("1d", "4h") if market in CRYPTO_MARKETS else ("1d",)
    if not isinstance(raw, list) or not raw:
        raise ValueError("intervals는 비어 있지 않은 리스트여야 합니다")
    intervals: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"interval은 문자열이어야 합니다: {item!r}")
        interval = item.strip()
        if interval not in SUPPORTED_INTERVALS:
            supported = ", ".join(SUPPORTED_INTERVALS)
            raise ValueError(f"지원하지 않는 interval: {interval!r} (지원: {supported})")
        if interval in intervals:
            raise ValueError(f"중복 interval: {interval}")
        intervals.append(interval)
    if market == "stock" and intervals != ["1d"]:
        raise ValueError("주식 유니버스는 1d만 지원합니다")
    if "1d" not in intervals:
        raise ValueError("intervals에 1d가 포함되어야 합니다")
    return tuple(intervals)


def load_universe_file(path: str | Path) -> Universe:
    """유니버스 YAML 하나를 읽어 검증하고 `Universe`로 반환한다."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"유니버스 파일을 읽을 수 없습니다: {path} ({e})") from e
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"유니버스 YAML 파싱 실패: {path} ({e})") from e
    if not isinstance(raw, dict):
        raise ValueError(f"유니버스 YAML 최상위는 매핑이어야 합니다: {path}")

    market = raw.get("market")
    if market not in MARKETS:
        raise ValueError(f"market은 {', '.join(MARKETS)} 중 하나여야 합니다: {market!r} ({path})")

    name = raw.get("name", path.stem)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name은 비어 있지 않은 문자열이어야 합니다: {name!r} ({path})")

    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"description은 문자열이어야 합니다: {description!r} ({path})")

    funding = _parse_bool(raw, "funding", default=False)
    if market == "stock" and funding:
        raise ValueError(f"주식 유니버스는 펀딩비를 지원하지 않습니다: {path}")
    survivorship_bias = _parse_bool(raw, "survivorship_bias", default=False)
    symbols = _parse_symbols(raw.get("symbols"))
    intervals = _parse_intervals(raw.get("intervals"), market)

    return Universe(
        name=name.strip(),
        path=path,
        market=market,
        intervals=intervals,
        funding=funding,
        symbols=symbols,
        description=description,
        survivorship_bias=survivorship_bias,
    )


def _yaml_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"유니버스 디렉터리가 없습니다: {directory}")
    return sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")])


def discover_universe_files(
    paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    universe_dir: str | Path = DEFAULT_UNIVERSE_DIR,
) -> list[Path]:
    """유니버스 YAML 경로를 결정한다. 경로가 없으면 기본 디렉터리를 스캔한다."""
    if paths is None:
        candidates = _yaml_files(Path(universe_dir))
    else:
        if isinstance(paths, (str, Path)):
            raise TypeError("paths는 경로 리스트여야 합니다")
        candidates = []
        for raw in paths:
            path = Path(raw)
            if path.is_dir():
                candidates.extend(_yaml_files(path))
            elif path.is_file():
                candidates.append(path)
            else:
                raise ValueError(f"유니버스 경로가 없습니다: {path}")
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    if not unique:
        raise ValueError(f"유니버스 YAML 파일을 찾지 못했습니다: {universe_dir}")
    return unique


def build_jobs(universe: Universe) -> list[Job]:
    """유니버스 하나의 수집 작업을 종목 순서대로 만든다 (1d → 4h → 펀딩)."""
    jobs: list[Job] = []
    for symbol in universe.symbols:
        for interval in universe.intervals:
            jobs.append(Job(universe.name, universe.market, symbol, DATASET_OHLCV, interval))
        if universe.funding:
            jobs.append(Job(universe.name, universe.market, symbol, DATASET_FUNDING, None))
    return jobs


def dedupe_jobs(jobs: list[Job]) -> list[Job]:
    """여러 유니버스에 같은 작업이 있으면 처음 것만 남긴다."""
    seen: set[tuple[str, str, str, str | None]] = set()
    unique: list[Job] = []
    for job in jobs:
        if job.key in seen:
            continue
        seen.add(job.key)
        unique.append(job)
    return unique
