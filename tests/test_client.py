"""DeltaClient against a fake venue: signing, the order request, retries, unknown outcomes.

Nothing here can reach a real host. Every request ends in FakeVenue, the base URL is on the
reserved .invalid domain, and the machine's own key files are never read.
"""
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path

import pytest
import requests
import requests.adapters

import delta_client
import delta_data
from delta_client import DeltaAPIError, DeltaClient, DeltaError, OrderOutcomeUnknown

BASE = "https://venue.invalid"
KEY = "test-key-a1b2c3"
SECRET = "test-secret-d4e5f6"

# The worked example in the docs' "Signing a Message" section.
DOCS_KEY = "a207900b7693435a8fa9230a38195d"
DOCS_SECRET = "7b6f39dcf660ec1c7c664f612c60410a2bd0c258416b498bf0311f94228f"
DOCS_QUERY = "?product_id=1&state=open"
DOCS_SIGNATURE = "ad767fead0bdbe91ba1e4feb142079245fecd66aa5e47a70b40ba1a4c9b4e3db"
# What the docs' own command prints when it is run verbatim (checked with openssl 3):
#   echo -n "GET1542110948/v2/orders?product_id=1&state=open" | openssl dgst -sha256 -hmac <DOCS_SECRET>
OPENSSL_SIGNATURE = "4e38dda3e6477092f360ba70399266d8145630b22bcc34c0ec7f804d5746877a"


class FakeVenue(requests.adapters.BaseAdapter):
    """Replaces the network under a real requests.Session, so a test sees exactly what requests
    would put on the wire: the final URL, the headers and the body bytes."""

    def __init__(self, *replies: object) -> None:
        super().__init__()
        # each reply: (status, payload[, headers]), an exception to raise, or a function of the request
        self.replies = list(replies)
        self.sent: list[requests.PreparedRequest] = []
        self.timeouts: list = []

    def send(self, request: requests.PreparedRequest, stream: bool = False, timeout: object = None,
             verify: object = True, cert: object = None, proxies: object = None) -> requests.Response:
        self.sent.append(request)
        self.timeouts.append(timeout)
        assert self.replies, f"unexpected request: {request.method} {request.url}"
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(request)
        if isinstance(reply, Exception):
            raise reply
        status, payload, *headers = reply
        response = requests.Response()
        response.status_code = status
        response.raw = io.BytesIO(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        response.encoding = "utf-8"
        response.headers.update(headers[0] if headers else {})
        response.url = request.url
        response.request = request
        return response

    def close(self) -> None:
        pass


def client_with(*replies: object, key: str = KEY,
                secret: str = SECRET) -> tuple[DeltaClient, FakeVenue]:
    venue = FakeVenue(*replies)
    session = requests.Session()
    session.mount("https://", venue)
    return DeltaClient(BASE, key, secret, session=session), venue


def wire_signature(secret: str, request: requests.PreparedRequest) -> str:
    """The signature the venue would compute from what was actually sent."""
    message = (request.method.encode() + request.headers["timestamp"].encode()
               + request.path_url.encode() + (request.body or b""))
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def ok(result: object) -> tuple[int, dict]:
    return 200, {"success": True, "result": result}


def order(client_order_id: str, size: int, unfilled: int, state: str, **fields: object) -> dict:
    """An order as the docs' Order schema shows it (only the fields this code reads)."""
    return {"id": 123, "client_order_id": client_order_id, "size": size, "unfilled_size": unfilled,
            "state": state, "average_fill_price": "11.5", "paid_commission": "0.0123", **fields}


TIMED_OUT = requests.exceptions.ReadTimeout("read timed out")
DOWN = requests.exceptions.ConnectionError("connection reset")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[float]:
    """No real sleeping, never this machine's real key files, and live trading never armed."""
    sleeps: list[float] = []
    monkeypatch.setattr(delta_client.time, "sleep", sleeps.append)
    monkeypatch.setattr(delta_data, "ROOT", str(tmp_path))  # from_env looks for .env.<env> here
    monkeypatch.delenv("DELTA_LIVE_TRADING", raising=False)
    return sleeps


# --- signing -------------------------------------------------------------------------------

def docs_signature(path: str) -> str:
    return DeltaClient(BASE, DOCS_KEY, DOCS_SECRET)._sign("GET", "1542110948", path, DOCS_QUERY, "")


def test_published_signature_reproduces_for_the_path_it_was_made_with():
    # The signature printed in the docs is the HMAC of the example with the path /orders, which
    # is how the sample is headed ("# GET /orders"). It pins the algorithm, the key encoding and
    # the order method + timestamp + path + query. See the next two tests for the /v2 path.
    assert docs_signature("/orders") == DOCS_SIGNATURE


def test_docs_command_as_printed_matches_openssl():
    assert docs_signature("/v2/orders") == OPENSSL_SIGNATURE


@pytest.mark.xfail(strict=True, reason="the docs' worked example is stale: its printed prehash uses "
                   "/v2/orders but its published signature was computed with /orders")
def test_published_example_as_printed():
    assert docs_signature("/v2/orders") == DOCS_SIGNATURE


def test_docs_sample_request_end_to_end(monkeypatch):
    monkeypatch.setattr(delta_client.time, "time", lambda: 1542110948.9)
    client, venue = client_with(ok([]), key=DOCS_KEY, secret=DOCS_SECRET)
    assert client._request("GET", "/v2/orders", {"product_id": 1, "state": "open"}, signed=True) == []
    (sent,) = venue.sent
    assert (sent.method, sent.url, sent.body) == ("GET", BASE + "/v2/orders" + DOCS_QUERY, None)
    assert sent.headers["api-key"] == DOCS_KEY and sent.headers["timestamp"] == "1542110948"
    assert sent.headers["signature"] == OPENSSL_SIGNATURE == wire_signature(DOCS_SECRET, sent)


# --- the order request ---------------------------------------------------------------------

def test_place_order_sends_one_signed_ioc_limit_order(monkeypatch, caplog):
    monkeypatch.setattr(delta_client.time, "time", lambda: 1796558000.4)
    client, venue = client_with(ok(order("cid-1", 5, 0, "closed")))
    with caplog.at_level(logging.INFO):
        assert client.place_order(166381, "buy", 5, "12", "cid-1")["state"] == "closed"
    assert "order cid-1: buy 5 of product 166381" in caplog.text  # the id is on record
    assert KEY not in caplog.text and SECRET not in caplog.text
    (sent,) = venue.sent  # exactly one request: the POST
    assert (sent.method, sent.url) == ("POST", BASE + "/v2/orders")
    assert isinstance(sent.body, bytes) and json.loads(sent.body) == {
        "product_id": 166381, "size": 5, "side": "buy", "order_type": "limit_order",
        "limit_price": "12", "time_in_force": "ioc", "reduce_only": False, "client_order_id": "cid-1"}
    assert sent.headers["Content-Type"] == "application/json"
    assert sent.headers["User-Agent"] == delta_client.USER_AGENT
    assert sent.headers["api-key"] == KEY and sent.headers["timestamp"] == "1796558000"
    assert sent.headers["signature"] == wire_signature(SECRET, sent)  # signed bytes are the sent bytes
    assert venue.timeouts == [delta_client.TIMEOUT]


def test_the_order_id_is_logged_before_the_post_so_a_crash_leaves_a_trail(caplog):
    def crash(request: requests.PreparedRequest) -> None:
        raise KeyboardInterrupt  # the process dies while the order is in flight

    client, venue = client_with(crash)
    with caplog.at_level(logging.INFO), pytest.raises(KeyboardInterrupt):
        client.place_order(166381, "buy", 5, "12", "cid-1")
    assert "order cid-1: buy 5 of product 166381" in caplog.text and len(venue.sent) == 1


def test_reduce_only_sell_body():
    client, venue = client_with(ok(order("cid-2", 2, 0, "closed")))
    client.place_order(166381, "sell", 2, "10.2", "cid-2", reduce_only=True)
    body = json.loads(venue.sent[0].body)
    assert (body["side"], body["limit_price"], body["reduce_only"]) == ("sell", "10.2", True)
    assert (body["order_type"], body["time_in_force"]) == ("limit_order", "ioc")


@pytest.mark.parametrize("args", [
    (1, "short", 1, "1", "x"), (1, "buy", 0, "1", "x"), (1, "buy", 1.5, "1", "x"),
    (1, "buy", 1, "0", "x"), (1, "buy", 1, "nan", "x"), (1, "buy", 1, "1", ""),
    (1, "buy", 1, "1", "x" * 33),
])
def test_malformed_orders_are_refused_before_anything_is_sent(args):
    client, venue = client_with()
    with pytest.raises(ValueError):
        client.place_order(*args)
    assert venue.sent == []


# --- an order POST is sent once; an unknown outcome is looked up, never guessed -------------

@pytest.mark.parametrize("failure", [
    TIMED_OUT, DOWN, (502, b"<html>bad gateway</html>"), (200, b"not json"),
    (307, b"", {"Location": "https://elsewhere.invalid/v2/orders"}),
], ids=["timeout", "connection-dropped", "http-502", "garbled-200", "redirect"])
def test_unknown_post_outcome_is_resolved_by_lookup_never_by_resending(failure):
    filled = order("cid-1", 5, 2, "cancelled")
    client, venue = client_with(failure, ok(filled))
    assert client.place_order(166381, "buy", 5, "12", "cid-1") == filled
    assert [(r.method, r.url) for r in venue.sent] == [
        ("POST", BASE + "/v2/orders"), ("GET", BASE + "/v2/orders/client_order_id/cid-1")]
    assert venue.sent[1].headers["signature"] == wire_signature(SECRET, venue.sent[1])


def test_unknown_outcome_raises_when_the_lookup_also_fails():
    client, venue = client_with(TIMED_OUT, *[DOWN] * delta_client.GET_TRIES)
    with pytest.raises(OrderOutcomeUnknown) as caught:
        client.place_order(166381, "buy", 5, "12", "cid-1")
    assert caught.value.client_order_id == "cid-1"
    assert [r.method for r in venue.sent] == ["POST"] + ["GET"] * delta_client.GET_TRIES


@pytest.mark.parametrize("answer", [
    (404, b"Not Found"), ok(None), ok(order("someone-elses", 5, 0, "closed")),
], ids=["http-404", "empty-result", "another-order"])
def test_unknown_outcome_raises_when_the_venue_never_shows_our_order(answer, offline):
    client, venue = client_with(TIMED_OUT, *[answer] * len(delta_client.RESOLVE_WAITS))
    with pytest.raises(OrderOutcomeUnknown):
        client.place_order(166381, "buy", 5, "12", "cid-1")
    assert [r.method for r in venue.sent].count("POST") == 1
    assert sum(offline) > 5  # it kept looking for longer than a signature stays valid


def test_an_order_left_open_is_followed_to_its_end_or_reported_unknown():
    resting = ok(order("cid-1", 5, 5, "open"))
    client, venue = client_with(resting, resting, ok(order("cid-1", 5, 5, "cancelled")))
    assert client.place_order(166381, "buy", 5, "12", "cid-1")["state"] == "cancelled"
    client, venue = client_with(resting, *[resting] * len(delta_client.RESOLVE_WAITS))
    with pytest.raises(OrderOutcomeUnknown) as caught:
        client.place_order(166381, "buy", 5, "12", "cid-1")
    assert caught.value.last_seen["state"] == "open"  # it is resting at the venue: say so
    assert [r.method for r in venue.sent].count("POST") == 1


@pytest.mark.parametrize("status,payload,code", [
    (400, {"success": False, "error": {"code": "insufficient_margin",
                                       "context": {"additional_margin_required": "0.121"}}},
     "insufficient_margin"),
    (401, {"error": "SignatureExpired", "message": "your signature has expired"}, "SignatureExpired"),
    (200, {"success": False, "error": {"code": "order_size_exceed_available"}},
     "order_size_exceed_available"),
    (403, b"<html>Request blocked by CDN</html>", "http_403"),
    (429, {"success": False, "error": {"code": "rate_limit_exceeded"}}, "rate_limit_exceeded"),
])
def test_a_rejected_order_raises_the_venue_code_and_is_neither_resent_nor_looked_up(
        status, payload, code):
    client, venue = client_with((status, payload))
    with pytest.raises(DeltaAPIError) as caught:
        client.place_order(166381, "buy", 5, "12", "cid-1")
    assert (caught.value.code, caught.value.status) == (code, status) and code in str(caught.value)
    assert len(venue.sent) == 1


# --- GETs -----------------------------------------------------------------------------------

def test_get_retries_with_backoff_and_sends_nothing_secret_when_public(offline):
    client, venue = client_with(requests.exceptions.ConnectTimeout("slow"), (503, b"maintenance"),
                                ok({"symbol": "X"}))
    assert client.public_get("/v2/tickers/X", {"a": "b c"}) == {"symbol": "X"}
    assert offline == [1.0, 2.0] and venue.timeouts == [delta_client.TIMEOUT] * 3
    for sent in venue.sent:
        assert sent.url == BASE + "/v2/tickers/X?a=b+c"
        assert sent.headers["User-Agent"] == delta_client.USER_AGENT
        assert not {"api-key", "signature", "timestamp"} & {name.lower() for name in sent.headers}


def test_get_gives_up_after_its_tries_and_does_not_retry_a_definite_no():
    client, venue = client_with(*[DOWN] * delta_client.GET_TRIES)
    with pytest.raises(DeltaError):
        client.public_get("/v2/tickers/X")
    assert len(venue.sent) == delta_client.GET_TRIES
    client, venue = client_with((400, {"success": False, "error": {"code": "invalid_contract"}}))
    with pytest.raises(DeltaAPIError, match="invalid_contract"):
        client.public_get("/v2/products/X")
    assert len(venue.sent) == 1


def test_account_reads_use_the_documented_paths_and_a_retry_is_signed_afresh(monkeypatch):
    now = [1000.0]

    def tick() -> float:
        now[0] += 7
        return now[0]

    monkeypatch.setattr(delta_client.time, "time", tick)
    client, venue = client_with((500, b"oops"), ok([{"asset_symbol": "USD"}]), ok([{"size": 3}]))
    assert client.wallet_balances() == [{"asset_symbol": "USD"}]
    assert client.positions() == [{"size": 3}]
    assert [r.path_url for r in venue.sent] == ["/v2/wallet/balances"] * 2 + ["/v2/positions/margined"]
    assert len({r.headers["timestamp"] for r in venue.sent}) == 3  # never a stale timestamp
    assert all(r.headers["signature"] == wire_signature(SECRET, r) for r in venue.sent)


def test_order_lookup_is_none_only_when_the_venue_reports_no_order():
    client, venue = client_with((404, b"Not Found"), ok(None), ok(order("a/b c", 1, 0, "closed")),
                                (401, {"success": False, "error": {"code": "invalid_api_key"}}))
    assert client.order_by_client_id("x") is None
    assert client.order_by_client_id("x") is None
    assert client.order_by_client_id("a/b c")["state"] == "closed"
    assert venue.sent[2].path_url == "/v2/orders/client_order_id/a%2Fb%20c"
    assert venue.sent[2].headers["signature"] == wire_signature(SECRET, venue.sent[2])
    with pytest.raises(DeltaAPIError, match="invalid_api_key"):
        client.order_by_client_id("x")


def test_ticker_uses_public_endpoint_and_url_encodes_symbol():
    client, venue = client_with(ok({"symbol": "C-BTC-50000-181226", "quotes": {"best_ask": "1200", "best_bid": "1190"}}))
    out = client.ticker("C-BTC-50000-181226")
    assert out["quotes"]["best_ask"] == "1200"
    assert len(venue.sent) == 1
    assert venue.sent[0].path_url == "/v2/tickers/C-BTC-50000-181226"
    assert not {"api-key", "signature", "timestamp"} & {name.lower() for name in venue.sent[0].headers}


# --- keys and secrets -----------------------------------------------------------------------

def test_without_keys_nothing_authenticated_is_ever_sent():
    assert not client_with(key="k", secret="")[0].has_keys  # half a credential is none
    assert not client_with(key="", secret="s")[0].has_keys
    client, venue = client_with(key="", secret="")
    assert not client.has_keys
    for call in (client.wallet_balances, client.positions, lambda: client.order_by_client_id("x"),
                 lambda: client.place_order(1, "buy", 1, "1", "x")):
        with pytest.raises(DeltaError) as caught:
            call()
        assert not isinstance(caught.value, OrderOutcomeUnknown)  # nothing went out: it is known
    assert venue.sent == []


def test_secrets_stay_out_of_repr_logs_and_exceptions(caplog):
    echo = {"success": False, "error": {"code": "invalid_api_key",
                                        "context": {"api_key": KEY, "api_secret": SECRET}}}
    with caplog.at_level(logging.DEBUG):
        client, _ = client_with((401, echo))
        with pytest.raises(DeltaAPIError) as rejected:
            client.wallet_balances()
        client, _ = client_with(TIMED_OUT, *[(500, echo)] * delta_client.GET_TRIES)
        with pytest.raises(OrderOutcomeUnknown) as unknown:
            client.place_order(1, "buy", 1, "1", "cid-1")
        client, _ = client_with((403, ("x" * 290 + SECRET).encode()))  # cut off mid-secret
        with pytest.raises(DeltaAPIError) as cut:
            client.wallet_balances()
    assert "invalid_api_key" in str(rejected.value) and len(caplog.records) >= 3
    for text in (repr(client), str(client), str(rejected.value), str(unknown.value),
                 repr(unknown.value), str(cut.value), caplog.text):
        assert KEY not in text and SECRET not in text and SECRET[:6] not in text


# from_env: the project root is a temp directory here (see the offline fixture)

PROD_HOST, DEMO_HOST = "https://api.india.delta.exchange", "https://cdn-ind.testnet.deltaex.org"


def write_keys(root: Path, env: str, key: str, secret: str) -> None:
    (root / f".env.{env}").write_text(
        f"# {env} keys\nDELTA_API_KEY={key}\n\nDELTA_API_SECRET = '{secret}'\nnot a pair\n")


def credentials(client: DeltaClient) -> tuple[str, str, str]:
    return client.base_url, client._api_key, client._api_secret


def test_from_env_pairs_each_environment_with_its_own_host_and_key_file(tmp_path):
    write_keys(tmp_path, "demo", "demo-key", "demo-secret")
    assert credentials(DeltaClient.from_env("demo")) == (DEMO_HOST, "demo-key", "demo-secret")
    assert credentials(DeltaClient.from_env("prod")) == (PROD_HOST, "", "")  # demo keys stay in demo
    write_keys(tmp_path, "prod", "prod-key", "prod-secret")
    assert credentials(DeltaClient.from_env("prod")) == (PROD_HOST, "prod-key", "prod-secret")
    assert credentials(DeltaClient.from_env("demo")) == (DEMO_HOST, "demo-key", "demo-secret")


@pytest.mark.parametrize("key,secret", [
    ("PASTE_DEMO_API_KEY", "PASTE_DEMO_API_SECRET"), ("PASTE_DEMO_API_KEY", "real-secret"),
    ("real-key", "PASTE_DEMO_API_SECRET"), ("", "real-secret"), ("real-key", ""), (None, None),
], ids=["placeholders", "placeholder-key", "placeholder-secret", "no-key", "no-secret", "no-file"])
def test_from_env_without_filled_in_keys_gives_a_keyless_client_not_an_error(tmp_path, key, secret):
    if key is not None:
        write_keys(tmp_path, "demo", key, secret)
    client = DeltaClient.from_env("demo")
    assert credentials(client) == (DEMO_HOST, "", "") and not client.has_keys


def test_from_env_ignores_the_process_environment_and_leaves_it_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("DELTA_API_KEY", "env-key")
    monkeypatch.setenv("DELTA_API_SECRET", "env-secret")
    monkeypatch.setenv("DELTA_API_BASE", "https://elsewhere.invalid")
    assert credentials(DeltaClient.from_env("prod")) == (PROD_HOST, "", "")  # no file: no keys
    write_keys(tmp_path, "prod", "file-key", "file-secret")
    before = dict(os.environ)
    assert credentials(DeltaClient.from_env("prod")) == (PROD_HOST, "file-key", "file-secret")
    assert dict(os.environ) == before


@pytest.mark.parametrize("env", ["", "testnet", "PROD", "live", "prod "])
def test_from_env_refuses_an_unknown_environment(env):
    with pytest.raises(ValueError, match="unknown environment"):
        DeltaClient.from_env(env)


def test_plain_http_is_refused():
    with pytest.raises(ValueError):
        DeltaClient("http://api.india.delta.exchange", KEY, SECRET)
