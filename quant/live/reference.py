"""Unadjusted session opens used to split live fill costs into overnight gap and execution slippage.

Market orders submitted after the close fill at the next session's open, so the fill price is compared
with that session's *actual* (unadjusted) open. Dividend/split-adjusted opens are not comparable with fill
prices and must not be used here.

Sources, in order:
1. Alpaca market data API daily bar (`adjustment=raw`, SIP feed). This is a read-only market data
   endpoint; orders still go only through the fixed paper trading endpoint in `broker.py`.
2. yfinance daily bar with `auto_adjust=False` (dividend-unadjusted). yfinance still back-adjusts for
   splits, so a split between the fill session and the lookup would distort it; the runner looks the open up
   on the first run after the fill, which keeps that window short.

Every source returns None when the open is unavailable; the runner then leaves the journal value NULL and
retries on the next run.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from math import isfinite
from urllib.parse import quote, urlencode
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd

from .broker import _NoRedirect

DATA_URL = "https://data.alpaca.markets"
MARKET_TZ = "America/New_York"

OpenSource = Callable[[str, date], "float | None"]


def _valid(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) and value > 0 else None


class AlpacaDailyBars:
    """Read-only client for Alpaca raw daily bars (market data API, no trading calls)."""

    def __init__(self) -> None:
        key = os.environ.get("APCA_API_KEY_ID")
        secret = os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise ValueError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY to read Alpaca market data")
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def session_open(self, symbol: str, day: date) -> float | None:
        # Daily bars are stamped at midnight ET; ending at 12:00 UTC keeps the request before the open,
        # so the free plan's "no SIP data from the last 15 minutes" limit never applies.
        params = {"timeframe": "1Day", "start": f"{day.isoformat()}T00:00:00Z",
                  "end": f"{day.isoformat()}T12:00:00Z", "adjustment": "raw", "feed": "sip", "limit": 10}
        url = f"{DATA_URL}/v2/stocks/{quote(symbol, safe='')}/bars?{urlencode(params)}"
        with self._opener.open(Request(url, headers=self._headers), timeout=15) as response:
            payload = json.load(response)
        for bar in payload.get("bars") or []:
            if pd.Timestamp(bar["t"]).tz_convert(MARKET_TZ).date() == day:
                return _valid(bar.get("o"))
        return None


def alpaca_session_open(symbol: str, day: date) -> float | None:
    return AlpacaDailyBars().session_open(symbol, day)


def yfinance_session_open(symbol: str, day: date) -> float | None:
    import yfinance as yf  # optional dependency, imported only when needed

    raw = yf.download(symbol, start=day.isoformat(), end=(day + timedelta(days=1)).isoformat(), interval="1d",
                      auto_adjust=False, actions=False, progress=False)
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        level = 0 if "Open" in raw.columns.get_level_values(0) else 1
        raw.columns = raw.columns.get_level_values(level)
    rows = raw.loc[pd.DatetimeIndex(raw.index).date == day]
    return _valid(rows["Open"].iloc[0]) if len(rows) else None


DEFAULT_SOURCES: tuple[OpenSource, ...] = (alpaca_session_open, yfinance_session_open)


def reference_open(symbol: str, day: date, sources: Iterable[OpenSource] | None = None) -> float | None:
    """Return the unadjusted open of `symbol` on session `day`, or None if no source has it yet."""
    for source in DEFAULT_SOURCES if sources is None else sources:
        try:
            value = _valid(source(symbol, day))
        except Exception:  # noqa: BLE001 - a missing open is retried on the next run, never fatal
            continue
        if value is not None:
            return value
    return None
