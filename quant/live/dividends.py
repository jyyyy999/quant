"""Ex-dividend events used to record the dividends the paper account should have received.

Alpaca paper accounts do not credit cash dividends, while the backtest uses dividend-adjusted closes, so
paper equity drifts below the backtest by the dividends. The runner records the expected cash per ex-date in
live.db (`expected_dividends`) so the two can be compared; nothing is credited to the paper account.

Every lookup failure returns an empty result: the runner retries ex-dates inside its lookback window on the
next run and never fails a session because dividend data is unavailable.
"""

from __future__ import annotations

from datetime import date
from math import isfinite

import pandas as pd

MARKET_TZ = "America/New_York"


def yfinance_dividends(symbol: str, start: date, end: date) -> dict[date, float]:
    """Cash dividend per share keyed by ex-date for start <= ex-date <= end (yfinance `Ticker.dividends`)."""
    import yfinance as yf  # optional dependency, imported only when needed

    series = yf.Ticker(symbol).dividends
    if series is None or series.empty:
        return {}
    index = pd.DatetimeIndex(series.index)
    if index.tz is not None:
        index = index.tz_convert(MARKET_TZ)
    out = {}
    for ts, amount in zip(index, series.to_numpy(), strict=True):
        amount = float(amount)
        if start <= ts.date() <= end and isfinite(amount) and amount > 0:
            out[ts.date()] = amount
    return out


def dividend_events(symbol: str, start: date, end: date) -> dict[date, float]:
    try:
        return yfinance_dividends(symbol, start, end)
    except Exception:  # noqa: BLE001 - missing data is retried on the next run, never fatal
        return {}
