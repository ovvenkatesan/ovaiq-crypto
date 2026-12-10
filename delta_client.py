"""Signed REST client for Delta Exchange India: public GETs, account reads, IOC limit orders.

Signing follows the docs' "Signing a Message": hex HMAC-SHA256, keyed with the API secret,
over method + timestamp + path + query string + body.
"""
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any
from urllib.parse import quote, urlencode

import requests

import delta_data

USER_AGENT = "ovaiq-crypto/0.1"  # the venue's CDN rejects requests that carry none
TIMEOUT = (3.05, 10.0)  # connect, read (seconds)
GET_TRIES = 3
RESOLVE_WAITS = (1.0, 2.0, 3.0)  # 6 s in all: longer than the 5 s life of the order's signature
TERMINAL_STATES = ("closed", "cancelled")  # where an immediate-or-cancel order must end up

log = logging.getLogger("delta_client")


class DeltaError(Exception):
    """No usable answer from the venue: transport failure, garbled reply or missing keys."""


class DeltaAPIError(DeltaError):
    """The venue answered with an error. `code` is its error code, `status` the HTTP status."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(f"HTTP {status} {code}: {detail}")
        self.status = status
        self.code = code


class OrderOutcomeUnknown(DeltaError):
    """An order may be resting or filled at the venue without the ledger knowing about it."""

    def __init__(self, client_order_id: str, reason: str, last_seen: dict | None = None) -> None:
        super().__init__(
            f"order {client_order_id}: {reason}; last seen at the venue: {last_seen}. "
            "Halt and reconcile by hand before trading again."
        )
        self.client_order_id = client_order_id
        self.last_seen = last_seen


class DeltaClient:
    def __init__(self, base_url: str, api_key: str = "", api_secret: str = "",
                 session: requests.Session | None = None) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("base_url must be https: the API key and signatures travel in headers")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._api_secret = api_secret
        self._session = session or requests.Session()

    def __repr__(self) -> str:
        return f"DeltaClient(base_url={self.base_url!r}, has_keys={self.has_keys})"

    @classmethod
    def from_env(cls, env: str) -> "DeltaClient":
        """env is "demo" or "prod": host from delta_data.HOSTS[env], keys from <project root>/.env.<env>."""
        if env not in delta_data.HOSTS:
            raise ValueError(f"unknown environment {env!r}: expected one of {sorted(delta_data.HOSTS)}")
        # Host and keys are both chosen by `env` and by nothing else (no process variables), so a
        # demo key can never be paired with the production host, or the reverse.
        values: dict[str, str] = {}
        path = os.path.join(delta_data.ROOT, f".env.{env}")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    name, sep, value = line.strip().partition("=")
                    if sep and not name.startswith("#"):
                        values[name.strip()] = value.strip().strip("\"'")
        key, secret = values.get("DELTA_API_KEY", ""), values.get("DELTA_API_SECRET", "")
        if not (key and secret) or key.startswith("PASTE_") or secret.startswith("PASTE_"):
            key = secret = ""  # not filled in yet: no keys, so paper mode and public calls still work
        return cls(delta_data.HOSTS[env], key, secret)

    @property
    def has_keys(self) -> bool:
        return bool(self._api_key and self._api_secret)

    def public_get(self, path: str, params: dict | None = None) -> Any:
        return self._request("GET", path, params)

    def ticker(self, symbol: str) -> dict:
        return self.public_get(f"/v2/tickers/{quote(symbol, safe='')}")

    def wallet_balances(self) -> list[dict]:
        return self._request("GET", "/v2/wallet/balances", signed=True)

    def positions(self) -> list[dict]:
        return self._request("GET", "/v2/positions/margined", signed=True)

    def place_order(self, product_id: int, side: str, size: int, limit_price: str,
                    client_order_id: str, reduce_only: bool = False) -> dict:
        """Send one immediate-or-cancel limit order; return it once the venue shows it finished.

        The POST goes out exactly once. If its outcome is unknown, or the order is not yet in a
        terminal state, the order is looked up by client_order_id; if that cannot settle it,
        OrderOutcomeUnknown is raised so the caller halts instead of guessing.
        """
        if not self.has_keys:
            raise DeltaError("placing orders needs DELTA_API_KEY and DELTA_API_SECRET")
        if (side not in ("buy", "sell") or type(size) is not int or size <= 0
                or not float(limit_price) > 0 or not 0 < len(client_order_id) <= 32):
            raise ValueError(f"bad order: side={side!r} size={size!r} limit_price={limit_price!r} "
                             f"client_order_id={client_order_id!r}")
        body = {"product_id": product_id, "size": size, "side": side, "order_type": "limit_order",
                "limit_price": str(limit_price), "time_in_force": "ioc", "reduce_only": reduce_only,
                "client_order_id": client_order_id}
        # written before the order exists, so a crash after this line still leaves its id to look up
        log.info("order %s: %s %d of product %s, limit %s, ioc, reduce_only=%s",
                 client_order_id, side, size, product_id, limit_price, reduce_only)
        order = None
        try:
            order = self._request("POST", "/v2/orders", body=body, signed=True)
        except DeltaError as exc:
            if isinstance(exc, DeltaAPIError) and exc.status < 500:
                raise  # the venue said no: nothing was placed
            log.warning("order %s: outcome of the POST is unknown (%s); resolving by lookup",
                        client_order_id, exc)
        waits = iter(RESOLVE_WAITS)
        # finished means: it is the order we sent, and the venue has closed or cancelled it
        while not (isinstance(order, dict) and order.get("state") in TERMINAL_STATES
                   and order.get("client_order_id") == client_order_id):
            wait = next(waits, None)
            if wait is None:
                raise OrderOutcomeUnknown(client_order_id, "no terminal state at the venue", order)
            time.sleep(wait)
            try:
                order = self.order_by_client_id(client_order_id) or order
            except DeltaError as exc:
                raise OrderOutcomeUnknown(client_order_id, f"lookup failed ({exc})", order) from exc
        return order

    def order_by_client_id(self, client_order_id: str) -> dict | None:
        """The order, or None when the venue reports none (HTTP 404 or an empty result).

        None is not proof that no order exists: the docs do not say what this endpoint
        returns for an unknown id, nor whether it still finds closed or cancelled orders.
        """
        path = "/v2/orders/client_order_id/" + quote(client_order_id, safe="")
        try:
            return self._request("GET", path, signed=True)
        except DeltaAPIError as exc:
            if exc.status == 404:
                return None
            raise

    def _sign(self, method: str, timestamp: str, path: str, query: str, body: str) -> str:
        message = method + timestamp + path + query + body
        return hmac.new(self._api_secret.encode(), message.encode(), hashlib.sha256).hexdigest()

    def _request(self, method: str, path: str, params: dict | None = None,
                 body: dict | None = None, signed: bool = False) -> Any:
        """Make one API call and return its "result". Only GETs are ever sent more than once."""
        if signed and not self.has_keys:
            raise DeltaError(f"{method} {path} needs DELTA_API_KEY and DELTA_API_SECRET")
        query = "?" + urlencode(params) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        tries = GET_TRIES if method == "GET" else 1
        for attempt in range(tries):
            if attempt:
                time.sleep(0.5 * 2 ** attempt)
            headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
            if payload:
                headers["Content-Type"] = "application/json"
            if signed:
                timestamp = str(int(time.time()))  # fresh on every attempt: a signature lives 5 s
                headers |= {"api-key": self._api_key, "timestamp": timestamp,
                            "signature": self._sign(method, timestamp, path, query, payload)}
            try:
                # The URL and body are built here, not by requests, so what is signed is what is
                # sent. Redirects are not followed: a signed request must never be re-sent elsewhere.
                reply = self._session.request(
                    method, self.base_url + path + query, data=payload.encode() or None,
                    headers=headers, timeout=TIMEOUT, allow_redirects=False)
            except requests.RequestException as exc:
                error: DeltaError = DeltaError(f"{method} {path}: {type(exc).__name__}")
                error.__cause__ = exc
            else:
                try:
                    data = reply.json()
                except ValueError:
                    data = None
                data = data if isinstance(data, dict) else {}
                if reply.status_code < 300 and data.get("success") is True:
                    return data.get("result")
                error = self._failure(method, path, reply.status_code, data, reply.text)
                if isinstance(error, DeltaAPIError) and error.status < 500 and error.status != 429:
                    raise error  # a definite "no" is not worth asking again
            log.warning("%s (attempt %d of %d)", error, attempt + 1, tries)
        raise error

    def _failure(self, method: str, path: str, status: int, data: dict, text: str) -> DeltaError:
        """Turn a reply that is not a success into an exception naming the venue's error code."""
        err = data.get("error")
        if isinstance(err, dict):  # {"success": false, "error": {"code": ..., "context": ...}}
            code = str(err.get("code") or f"http_{status}")
        elif isinstance(err, str):  # {"error": "SignatureExpired", "message": ...}
            code = err
        elif status >= 400:
            code = f"http_{status}"
        else:  # a 2xx/3xx that is not an API answer says nothing about what happened
            return DeltaError(f"{method} {path}: unusable reply (HTTP {status})")
        for secret in (self._api_secret, self._api_key):  # in case the venue echoes them back
            if secret:
                text = text.replace(secret, "***")  # before truncating, so no fragment survives
        # the reply as the venue sent it: error context, server time, the IP it saw
        return DeltaAPIError(status, code, f"{method} {path} {text[:300]}")
