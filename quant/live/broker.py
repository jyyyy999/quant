"""Alpaca Trading API v2 adapter with a fixed paper endpoint."""

from __future__ import annotations

import json
import os
from datetime import date
from decimal import Decimal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PAPER_URL = "https://paper-api.alpaca.markets"


class BrokerError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class AlpacaPaperBroker:
    def __init__(self, base_url: str | None = None) -> None:
        for configured in (base_url, os.environ.get("APCA_API_BASE_URL")):
            if configured is not None and configured.rstrip("/") != PAPER_URL:
                raise ValueError(f"Alpaca base URL must be {PAPER_URL}")
        key = os.environ.get("APCA_API_KEY_ID")
        secret = os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise ValueError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY for an Alpaca paper account")
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _request(self, path: str, *, params: dict | None = None, body: dict | None = None):
        url = f"{PAPER_URL}/v2/{path}"
        if params:
            url += "?" + urlencode(params)
        request = Request(url, headers=self._headers)
        if body is not None:
            request.data = json.dumps(body).encode("utf-8")
            request.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as exc:
            raise BrokerError(f"Alpaca paper {request.get_method()} {path}: HTTP {exc.code}", exc.code) from None
        except (URLError, TimeoutError, ValueError):
            raise BrokerError(f"Alpaca paper {request.get_method()} {path}: request or response failed") from None

    def get_account(self) -> dict:
        """Return paper account balances, including cash, equity and last equity."""
        return self._request("account")

    def get_positions(self) -> list[dict]:
        return self._request("positions")

    def get_session(self, day: date) -> dict | None:
        sessions = self._request("calendar", params={"start": day, "end": day})
        return sessions[0] if sessions else None

    def get_open_orders(self, symbols: list[str]) -> list[dict]:
        orders = self._request("orders", params={"status": "open", "symbols": ",".join(symbols), "limit": 500})
        if len(orders) == 500:
            raise BrokerError("Open order list may be incomplete")
        return orders

    def get_order(self, client_order_id: str) -> dict | None:
        try:
            return self._request("orders:by_client_order_id", params={"client_order_id": client_order_id})
        except BrokerError as exc:
            if exc.status == 404:
                return None
            raise

    def submit_order(self, symbol: str, side: str, qty: Decimal, client_order_id: str) -> dict:
        return self._request("orders", body={
            "symbol": symbol, "side": side, "qty": format(qty, "f"), "client_order_id": client_order_id,
            "type": "market", "time_in_force": "day", "extended_hours": False,
        })

    def get_fills(self, order_id: str):
        params = {"order_id": order_id, "direction": "asc", "page_size": 100}
        while page := self._request("account/activities/FILL", params=params):
            yield from (fill for fill in page if fill["order_id"] == order_id)
            if len(page) < params["page_size"]:
                break
            token = page[-1]["id"]
            if token == params.get("page_token"):
                raise BrokerError("Alpaca fill pagination did not advance")
            params["page_token"] = token
