"""데이터 로더.

OHLCV 로더는 모두 동일한 형식을 반환한다:
    - index  : UTC tz-aware DatetimeIndex (바 시작 시각), 오름차순, 중복 없음
    - columns: open, high, low, close, volume (float)
    - df.attrs["market"]: "crypto" 또는 "stock" (연율화 기준에 사용)

펀딩비 로더(`load_binance_funding`)는 정산 시각 인덱스와 funding_rate(필요 시 mark_price)
컬럼을 반환한다. 캐시는 data/*.parquet(pyarrow)이며, 마지막 봉/정산 이후분만 증분 갱신한다.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_SUFFIX = ".parquet"

BINANCE_ENDPOINTS = {
    # USDT-M 선물 (fapi) / 현물 (api). 공개 엔드포인트라 API 키 불필요.
    "futures": ("https://fapi.binance.com/fapi/v1/klines", 1500),
    "spot": ("https://api.binance.com/api/v3/klines", 1000),
}
BINANCE_MARKETS = tuple(BINANCE_ENDPOINTS)
BINANCE_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w", "1M",
}
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
BINANCE_FUNDING_LIMIT = 1000


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------
def interval_to_timedelta(interval: str) -> pd.Timedelta:
    """'4h', '1d', '1w', '15m' 같은 문자열을 Timedelta로 변환한다."""
    s = interval.strip()
    if s == "1M":  # 월봉 (대략값)
        return pd.Timedelta(days=30)
    if s.endswith("wk"):
        return pd.Timedelta(weeks=int(s[:-2] or 1))
    if s.endswith("mo"):
        return pd.Timedelta(days=30 * int(s[:-2] or 1))
    unit = s[-1].lower()
    n = int(s[:-1]) if s[:-1] else 1
    mapping = {"m": "min", "h": "h", "d": "D", "w": "W"}
    if unit not in mapping:
        raise ValueError(f"알 수 없는 interval: {interval}")
    return pd.Timedelta(n, unit=mapping[unit])


def normalize_ohlcv(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """컬럼명을 소문자로, 인덱스를 UTC로, 값을 float로 정규화한다."""
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in OHLCV if c not in out.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing}")
    out = out[OHLCV].astype(float)
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    out.attrs["market"] = market
    return out


def _utc_timestamp(value: str | pd.Timestamp | None) -> pd.Timestamp | None:
    """문자열/naive/aware Timestamp를 UTC tz-aware Timestamp로 변환한다. 빈 문자열은 None."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def _filter_dates(df: pd.DataFrame, start: str | pd.Timestamp | None,
                  end: str | pd.Timestamp | None) -> pd.DataFrame:
    attrs = dict(df.attrs)
    start_ts = _utc_timestamp(start)
    end_ts = _utc_timestamp(end)
    if start_ts is not None:
        df = df[df.index >= start_ts]
    if end_ts is not None:
        df = df[df.index < end_ts]
    df = df.copy()
    df.attrs.update(attrs)
    return df


def _cache_path(name: str) -> Path:
    safe = name.replace("/", "-").replace("^", "")
    return DATA_DIR / f"{safe}{CACHE_SUFFIX}"


def _read_cache(path: Path, market: str) -> pd.DataFrame:
    """parquet 캐시를 읽어 OHLCV 형식으로 정규화한다."""
    return normalize_ohlcv(pd.read_parquet(path), market)


def _write_cache(df: pd.DataFrame, path: Path) -> None:
    """OHLCV/펀딩비 DataFrame을 parquet으로 저장한다 (attrs는 parquet에 보존되지 않음)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=True)


# ---------------------------------------------------------------------------
# Binance
# ---------------------------------------------------------------------------
def _http_get_json(url: str, params: dict, retries: int = 3) -> list:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": "quant-lab/0.1"})
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (418, 429):  # 레이트 리밋: 길게 대기 후 재시도
                time.sleep(5 * (attempt + 1))
            elif e.code >= 500:
                time.sleep(1 + attempt)
            else:
                body = e.read().decode(errors="replace")
                raise RuntimeError(f"Binance HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(1 + attempt)
    raise RuntimeError(f"Binance 요청 실패: {last_err}")


def fetch_binance(
    symbol: str,
    interval: str = "1d",
    market: str = "futures",
    start: str | None = None,
    end: str | None = None,
    sleep: float = 0.25,
) -> pd.DataFrame:
    """Binance 공개 kline API에서 OHLCV를 받아온다.

    - startTime 기반 페이지네이션 (응답의 마지막 open time + 1ms부터 다음 요청)
    - 요청 사이 `sleep`초 대기 (레이트 리밋 배려)
    - 아직 마감되지 않은 마지막 바(close_time > 현재시각)는 제거 → 미완성 바로 인한 왜곡 방지
    """
    if market not in BINANCE_ENDPOINTS:
        raise ValueError("market은 'futures' 또는 'spot'")
    if interval not in BINANCE_INTERVALS:
        raise ValueError(f"Binance 미지원 interval: {interval}")
    url, limit = BINANCE_ENDPOINTS[market]
    start_ts = _utc_timestamp(start)
    end_ts = _utc_timestamp(end)
    start_ms = int(start_ts.timestamp() * 1000) if start_ts is not None else 0
    end_ms = int(end_ts.timestamp() * 1000) if end_ts is not None else None

    rows: list[list] = []
    cursor = start_ms
    while True:
        params = {"symbol": symbol.upper(), "interval": interval, "limit": limit, "startTime": cursor}
        if end_ms is not None:
            params["endTime"] = end_ms - 1
        batch = _http_get_json(url, params)
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if len(batch) < limit or (end_ms is not None and last_open >= end_ms):
            break
        cursor = last_open + 1
        time.sleep(sleep)

    if not rows:
        raise RuntimeError(f"Binance에서 데이터 없음: {symbol} {interval} ({market})")

    raw = pd.DataFrame(
        rows,
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "qav", "trades", "tbbav", "tbqav", "ignore"],
    )
    now_ms = int(time.time() * 1000)
    raw = raw[raw["close_time"].astype("int64") < now_ms]  # 미마감 바 제거
    if raw.empty:
        raise RuntimeError(f"Binance에서 마감된 데이터 없음: {symbol} {interval} ({market})")
    raw.index = pd.to_datetime(raw["open_time"].astype("int64"), unit="ms", utc=True)
    return normalize_ohlcv(raw[OHLCV], market="crypto")


def _update_binance_cache(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    market: str,
    path: Path,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """캐시의 마지막 봉 *이후*만 요청해 parquet 캐시를 증분 갱신한다.

    마지막 봉의 다음 봉이 아직 마감 전일 수 있으므로, 마지막 봉이 두 바 간격보다
    최근이면 요청하지 않는다. 실제 미마감 바 제거는 fetch_binance가 담당한다.
    """
    if df.empty:
        return df
    step = interval_to_timedelta(interval)
    last = df.index[-1]
    end_ts = _utc_timestamp(end)
    if end_ts is not None and last + step >= end_ts:
        return df  # 캐시가 요청 구간의 끝을 이미 덮고 있음
    if last + 2 * step >= pd.Timestamp.now(tz="UTC"):
        return df
    new = fetch_binance(symbol, interval, market, start=last + step, end=end)
    merged = normalize_ohlcv(pd.concat([df, new]), "crypto")
    _write_cache(merged, path)
    return merged


def load_binance(
    symbol: str,
    interval: str = "1d",
    market: str = "futures",
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """parquet 캐시(data/*.parquet)를 우선 사용하고, 없거나 refresh=True면 전체 이력을 받아 저장한다.

    캐시가 있으면 마지막 봉 이후분만 추가로 받아 갱신한다(증분 업데이트).
    """
    path = _cache_path(f"binance_{market}_{symbol.upper()}_{interval}")
    if use_cache and path.exists() and not refresh:
        df = _read_cache(path, "crypto")
        try:
            df = _update_binance_cache(df, symbol, interval, market, path, end)
        except RuntimeError as e:  # 네트워크 불가 시 캐시만 사용
            print(f"[data] 증분 업데이트 실패, 캐시 사용: {e}")
    else:
        df = fetch_binance(symbol, interval, market)
        if use_cache:
            _write_cache(df, path)
    df.attrs["market"] = "crypto"
    return _filter_dates(df, start, end)


# ---------------------------------------------------------------------------
# Binance 펀딩비 (fapi/v1/fundingRate)
# ---------------------------------------------------------------------------
def _empty_funding() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="time")
    out = pd.DataFrame({"funding_rate": pd.Series(dtype=float)}, index=idx)
    out.attrs["market"] = "crypto"
    return out


def _normalize_funding(df: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    """펀딩비 API 응답/캐시를 UTC 정산시각 인덱스 + funding_rate(, mark_price)로 정규화한다."""
    out = df.copy()
    if "fundingTime" in out.columns:
        out.index = pd.to_datetime(out["fundingTime"].astype("int64"), unit="ms", utc=True)
        out = out.drop(columns=["fundingTime"])
    else:
        idx = pd.DatetimeIndex(out.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        out.index = idx
    out = out.rename(columns={"fundingRate": "funding_rate", "markPrice": "mark_price"})
    if "funding_rate" not in out.columns:
        raise ValueError("펀딩비 데이터에 fundingRate/funding_rate 컬럼이 없습니다")
    cols = ["funding_rate"] + (["mark_price"] if "mark_price" in out.columns else [])
    out = out[cols].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["funding_rate"])
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.attrs["market"] = "crypto"
    if symbol:
        out.attrs["symbol"] = symbol.upper()
    return out


def _read_funding_cache(path: Path, symbol: str) -> pd.DataFrame:
    return _normalize_funding(pd.read_parquet(path), symbol)


def _fetch_binance_funding(
    symbol: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    limit: int = BINANCE_FUNDING_LIMIT,
    sleep: float = 0.25,
) -> pd.DataFrame:
    """펀딩비를 받아 정규화한다. 결과가 없으면 빈 DataFrame을 반환한다(내부용).

    Binance는 startTime=0을 "지정 안 함"으로 취급해 최신 펀딩만 주므로,
    start가 없으면 1ms부터 순방향으로 페이지네이션해 전체 이력을 받는다.
    """
    if not 1 <= limit <= BINANCE_FUNDING_LIMIT:
        raise ValueError(f"limit은 1~{BINANCE_FUNDING_LIMIT} 사이여야 합니다")
    start_ts = _utc_timestamp(start)
    end_ts = _utc_timestamp(end)
    start_ms = int(start_ts.timestamp() * 1000) if start_ts is not None else None
    end_ms = int(end_ts.timestamp() * 1000) if end_ts is not None else None

    rows: list[dict] = []
    cursor = start_ms if start_ms is not None and start_ms > 0 else 1
    while True:
        params = {"symbol": symbol.upper(), "limit": limit, "startTime": cursor}
        if end_ms is not None:
            params["endTime"] = end_ms - 1
        batch = _http_get_json(BINANCE_FUNDING_URL, params)
        if not batch:
            break
        rows.extend(batch)
        last = int(batch[-1]["fundingTime"])
        if len(batch) < limit or (end_ms is not None and last >= end_ms):
            break
        if last < cursor:  # API가 startTime을 무시해 전진하지 않으면 무한 루프 방지
            break
        cursor = last + 1
        time.sleep(sleep)

    if not rows:
        return _empty_funding()
    out = _normalize_funding(pd.DataFrame(rows), symbol)
    if start_ts is not None:
        out = out[out.index >= start_ts]
    if end_ts is not None:
        out = out[out.index < end_ts]
    out.attrs["market"] = "crypto"
    if symbol:
        out.attrs["symbol"] = symbol.upper()
    return out


def fetch_binance_funding(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    limit: int = BINANCE_FUNDING_LIMIT,
    sleep: float = 0.25,
) -> pd.DataFrame:
    """Binance USDT-M 펀딩비 히스토리를 받아온다 (fapi/v1/fundingRate).

    - index  : UTC tz-aware DatetimeIndex (펀딩 정산 시각), 오름차순, 중복 없음
    - columns: funding_rate (float, 0.0001 = 0.01%), markPrice가 있으면 mark_price
    - start가 없으면 가장 이른 시점부터 순방향으로 전체 이력을 페이지네이션한다.
    - end는 미포함(exclusive).
    """
    out = _fetch_binance_funding(symbol, start=start, end=end, limit=limit, sleep=sleep)
    if out.empty:
        raise RuntimeError(f"Binance 펀딩비 데이터 없음: {symbol}")
    return out


def _update_funding_cache(
    df: pd.DataFrame,
    symbol: str,
    path: Path,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """캐시의 마지막 정산 시각 *이후*만 요청해 parquet 캐시를 증분 갱신한다."""
    if df.empty:
        return df
    end_ts = _utc_timestamp(end)
    if end_ts is not None and df.index[-1] >= end_ts:
        return df
    new = _fetch_binance_funding(symbol, start=df.index[-1] + pd.Timedelta(milliseconds=1), end=end)
    if new.empty:
        return df
    merged = _normalize_funding(pd.concat([df, new]), symbol)
    _write_cache(merged, path)
    return merged


def load_binance_funding(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """펀딩비 히스토리를 parquet 캐시와 함께 로드한다.

    캐시가 있으면 마지막 정산 이후분만 추가로 받아 갱신한다(증분 업데이트).
    캐시가 없으면 전체 이력을 받아 저장하고, start/end는 반환 시점에 필터링한다.
    """
    path = _cache_path(f"binance_funding_{symbol.upper()}")
    if use_cache and path.exists() and not refresh:
        df = _read_funding_cache(path, symbol)
        try:
            df = _update_funding_cache(df, symbol, path, end)
        except RuntimeError as e:  # 네트워크 불가 시 캐시만 사용
            print(f"[data] 펀딩비 증분 업데이트 실패, 캐시 사용: {e}")
    else:
        # 캐시를 만들 때는 전체 이력을 저장해 이후 구간 요청도 캐시로 처리한다.
        if use_cache:
            df = fetch_binance_funding(symbol)
            _write_cache(df, path)
        else:
            df = fetch_binance_funding(symbol, start=start, end=end)
    df.attrs["market"] = "crypto"
    df.attrs["symbol"] = symbol.upper()
    return _filter_dates(df, start, end)


# ---------------------------------------------------------------------------
# yfinance
# ---------------------------------------------------------------------------
def fetch_yfinance(symbol: str, interval: str = "1d", start: str | None = None,
                   end: str | None = None) -> pd.DataFrame:
    """yfinance로 미국 주식 OHLCV를 받는다 (auto_adjust=True: 배당/분할 수정 가격)."""
    import yfinance as yf  # 선택적 의존성: 필요할 때만 import

    yf_interval = {"1w": "1wk", "1M": "1mo"}.get(interval, interval)
    kwargs: dict = {"interval": yf_interval, "auto_adjust": True, "progress": False}
    if start or end:
        kwargs.update(start=start, end=end)
    else:
        kwargs["period"] = "max"
    raw = yf.download(symbol, **kwargs)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance에서 데이터 없음: {symbol} {interval}")
    if isinstance(raw.columns, pd.MultiIndex):
        # 최신 yfinance는 (Price, Ticker) MultiIndex를 반환 → 가격 레벨만 남긴다
        lvl = 0 if "Close" in raw.columns.get_level_values(0) else 1
        raw.columns = raw.columns.get_level_values(lvl)
    return normalize_ohlcv(raw, market="stock")


def load_yfinance(symbol: str, interval: str = "1d", start: str | None = None,
                  end: str | None = None, use_cache: bool = True,
                  refresh: bool = False, max_age_hours: float = 12.0) -> pd.DataFrame:
    """yfinance 로더 + parquet 캐시. 캐시가 max_age_hours보다 오래되면 다시 받는다."""
    path = _cache_path(f"yfinance_{symbol.upper()}_{interval}")
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
    if use_cache and fresh and not refresh:
        df = _read_cache(path, "stock")
    else:
        try:
            df = fetch_yfinance(symbol, interval)
        except Exception as e:
            if use_cache and path.exists():
                print(f"[data] yfinance 다운로드 실패, 오래된 캐시 사용: {e}")
                df = _read_cache(path, "stock")
            else:
                raise
        else:
            if use_cache:
                _write_cache(df, path)
    df.attrs["market"] = "stock"
    return _filter_dates(df, start, end)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def load_csv(path: str | Path, market: str = "crypto", start: str | None = None,
             end: str | None = None) -> pd.DataFrame:
    """첫 컬럼(또는 time/date/timestamp 컬럼)을 시각으로 하는 OHLCV CSV를 읽는다."""
    raw = pd.read_csv(path)
    lower = {c.lower(): c for c in raw.columns}
    time_col = next((lower[c] for c in ("time", "date", "datetime", "timestamp", "open_time")
                     if c in lower), raw.columns[0])
    ts = raw[time_col]
    if pd.api.types.is_numeric_dtype(ts):  # 유닉스 타임스탬프(ms 또는 s)
        unit = "ms" if ts.max() > 1e11 else "s"
        idx = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(ts, utc=True)
    raw = raw.drop(columns=[time_col])
    raw.index = idx
    return _filter_dates(normalize_ohlcv(raw, market), start, end)


# ---------------------------------------------------------------------------
# 합성 데이터 (오프라인 테스트용)
# ---------------------------------------------------------------------------
def generate_synthetic(
    n_bars: int = 2000,
    interval: str = "1d",
    market: str = "crypto",
    seed: int = 42,
    start: str = "2018-01-01",
    annual_vol: float | None = None,
    s0: float = 100.0,
) -> pd.DataFrame:
    """추세/횡보 레짐이 섞인 GBM으로 합성 OHLCV를 만든다.

    레짐은 마르코프 체인으로 전환된다:
        0 = 상승 추세, 1 = 하락 추세, 2 = 횡보(평균회귀)
    전략 로직 검증용일 뿐, 실제 시장 통계와는 다르다.
    """
    rng = np.random.default_rng(seed)
    step = interval_to_timedelta(interval)
    if market == "stock" and step >= pd.Timedelta(days=1):
        idx = pd.bdate_range(start=start, periods=n_bars, freq="B", tz="UTC")
        ppy = 252.0
    else:
        idx = pd.date_range(start=start, periods=n_bars, freq=step, tz="UTC")
        ppy = 365.0 * 86400 / step.total_seconds() if market == "crypto" else 252 * 6.5 * 3600 / step.total_seconds()
    vol = annual_vol if annual_vol is not None else (0.6 if market == "crypto" else 0.18)
    sigma = vol / np.sqrt(ppy)

    # 레짐별 연 드리프트
    drift = {0: 0.8 if market == "crypto" else 0.25, 1: -0.6 if market == "crypto" else -0.2, 2: 0.0}
    trans = np.array([[0.985, 0.005, 0.010],
                      [0.007, 0.983, 0.010],
                      [0.008, 0.008, 0.984]])
    # 바 간격이 짧을수록 레짐 전환 확률 축소 (일봉 기준으로 정의)
    scale = min(1.0, step.total_seconds() / 86400)
    trans_scaled = np.eye(3) * (1 - scale) + trans * scale

    regime = 2
    logp = np.empty(n_bars)
    lp = np.log(s0)
    anchor = lp
    for i in range(n_bars):
        regime = rng.choice(3, p=trans_scaled[regime])
        if regime == 2:
            # 횡보: 기준점으로 당기는 OU형 평균회귀 항
            mu = -0.05 * (lp - anchor)
        else:
            anchor = lp
            mu = drift[regime] / ppy - 0.5 * sigma**2
        lp = lp + mu + sigma * rng.standard_normal()
        logp[i] = lp

    close = np.exp(logp)
    prev = np.concatenate([[s0], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, sigma * 0.1, n_bars))
    wick = np.abs(rng.normal(0, sigma * 0.5, n_bars))
    high = np.maximum(open_, close) * np.exp(wick)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma * 0.5, n_bars)))
    volume = rng.lognormal(10, 0.5, n_bars)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return normalize_ohlcv(df, market)


def generate_synthetic_universe(symbols: list[str], n_bars: int = 2000, seed: int = 7,
                                market: str = "stock") -> dict[str, pd.DataFrame]:
    """크로스섹션 전략 테스트용 다종목 합성 데이터."""
    return {s: generate_synthetic(n_bars=n_bars, market=market, seed=seed + i * 101)
            for i, s in enumerate(symbols)}


def closes_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """종목별 OHLCV dict → 종가 패널(DataFrame, 컬럼=종목). 상장 전 구간은 NaN."""
    panel = pd.DataFrame({s: f["close"] for s, f in frames.items()}).sort_index()
    market = next(iter(frames.values())).attrs.get("market", "stock")
    panel.attrs["market"] = market
    return panel


def load_universe(
    symbols: list[str],
    interval: str = "1d",
    market: str = "futures",
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """여러 종목을 한 번에 로드해 종가 패널(컬럼=종목)로 반환한다.

    market:
        - "futures" / "spot": Binance OHLCV (`load_binance`)
        - "stock": yfinance OHLCV (`load_yfinance`)
    심볼은 공백 제거·대문자화하며, 중복은 처음 등장한 순서만 남긴다.
    상장 전 구간은 NaN으로 유지된다.
    """
    if isinstance(symbols, str):
        raise TypeError("symbols는 문자열이 아니라 심볼 리스트여야 합니다")
    if not symbols:
        raise ValueError("symbols가 비어 있습니다")
    normalized: list[str] = []
    for raw in symbols:
        if not isinstance(raw, str):
            raise TypeError("각 심볼은 문자열이어야 합니다")
        symbol = raw.strip().upper()
        if not symbol:
            raise ValueError("빈 심볼이 있습니다")
        if symbol not in normalized:
            normalized.append(symbol)

    frames: dict[str, pd.DataFrame] = {}
    if market in BINANCE_MARKETS:
        for symbol in normalized:
            try:
                frames[symbol] = load_binance(symbol, interval, market, start, end, use_cache, refresh)
            except Exception as e:
                raise RuntimeError(f"{symbol} 로드 실패: {e}") from e
        asset_market = "crypto"
    elif market == "stock":
        for symbol in normalized:
            try:
                frames[symbol] = load_yfinance(symbol, interval, start, end, use_cache, refresh)
            except Exception as e:
                raise RuntimeError(f"{symbol} 로드 실패: {e}") from e
        asset_market = "stock"
    else:
        raise ValueError("market은 'futures', 'spot', 'stock' 중 하나여야 합니다")

    panel = closes_panel(frames)
    panel.attrs["market"] = asset_market
    return panel
