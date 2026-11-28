"""데이터 로더.

모든 로더는 동일한 형식을 반환한다:
    - index  : UTC tz-aware DatetimeIndex (바 시작 시각), 오름차순, 중복 없음
    - columns: open, high, low, close, volume (float)
    - df.attrs["market"]: "crypto" 또는 "stock" (연율화 기준에 사용)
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

BINANCE_ENDPOINTS = {
    # USDT-M 선물 (fapi) / 현물 (api). 공개 엔드포인트라 API 키 불필요.
    "futures": ("https://fapi.binance.com/fapi/v1/klines", 1500),
    "spot": ("https://api.binance.com/api/v3/klines", 1000),
}
BINANCE_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w", "1M",
}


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


def _filter_dates(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    attrs = dict(df.attrs)
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index < pd.Timestamp(end, tz="UTC")]
    df = df.copy()
    df.attrs.update(attrs)
    return df


def _cache_path(name: str) -> Path:
    safe = name.replace("/", "-").replace("^", "")
    return DATA_DIR / f"{safe}.csv"


def _read_cache(path: Path, market: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return normalize_ohlcv(df, market)


def _write_cache(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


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
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000) if start else 0
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000) if end else None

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
    raw.index = pd.to_datetime(raw["open_time"].astype("int64"), unit="ms", utc=True)
    return normalize_ohlcv(raw[OHLCV], market="crypto")


def load_binance(
    symbol: str,
    interval: str = "1d",
    market: str = "futures",
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """캐시(data/*.csv)를 우선 사용하고, 없거나 refresh=True면 전체 이력을 받아 저장한다.

    캐시가 있으면 마지막 바 이후분만 추가로 받아 갱신한다(증분 업데이트).
    """
    path = _cache_path(f"binance_{market}_{symbol.upper()}_{interval}")
    if use_cache and path.exists() and not refresh:
        df = _read_cache(path, "crypto")
        try:
            step = interval_to_timedelta(interval)
            nxt = (df.index[-1] + step).strftime("%Y-%m-%d %H:%M:%S")
            if df.index[-1] + 2 * step < pd.Timestamp.now(tz="UTC"):
                new = fetch_binance(symbol, interval, market, start=nxt)
                df = normalize_ohlcv(pd.concat([df, new]), "crypto")
                _write_cache(df, path)
        except RuntimeError as e:  # 네트워크 불가 시 캐시만 사용
            print(f"[data] 증분 업데이트 실패, 캐시 사용: {e}")
    else:
        df = fetch_binance(symbol, interval, market)
        if use_cache:
            _write_cache(df, path)
    df.attrs["market"] = "crypto"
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
    """yfinance 로더 + CSV 캐시. 캐시가 max_age_hours보다 오래되면 다시 받는다."""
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
