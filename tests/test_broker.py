"""Money-path tests: the fee model, the ledger's accounting and both brokers.

The live broker only ever talks to FakeVenue (see test_client); no test can reach a real host.
"""
import dataclasses
import json
import os
import random
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import requests

from broker import Fill, Ledger, LiveBroker, PaperBroker, Position, _tick_down, fee_usd, product_fee_rate
from delta_client import DeltaAPIError, OrderOutcomeUnknown
from tests.test_client import (  # noqa: F401  (offline is an autouse fixture)
    BASE, DOWN, SECRET, TIMED_OUT, FakeVenue, client_with, offline, ok, order, wire_signature)

BTC, ETH = 0.001, 0.01  # contract values
SYM = "C-BTC-71000-111226"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ticker(symbol: str = SYM, bid: str | None = "10.2", ask: str | None = "12",
           bid_size: str | None = "305", ask_size: str | None = "1168",
           spot: str | None = "45111.7") -> dict:
    """The recorder's ticker from the brief. Mark (13.10) and mid (11.1) are neither bid nor ask."""
    return {"symbol": symbol, "product_id": 166381, "contract_type": "call_options",
            "strike_price": "71000", "mark_price": "13.0991632", "spot_price": spot,
            "quotes": {"ask_size": ask_size, "best_ask": ask, "best_bid": bid,
                       "bid_size": bid_size, "mark_iv": "1.47383833"},
            "underlying_asset_symbol": symbol.split("-")[1]}


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(str(tmp_path / "ledger.sqlite"))


# --- fees ----------------------------------------------------------------------------------

def test_fee_help_centre_example():
    # 300 BTC contracts, spot 90,000, premium 150
    notional, premium = 90_000 * 300 * BTC, 150 * 300 * BTC
    assert (notional, premium) == (pytest.approx(27_000), pytest.approx(45))
    assert 0.0001 * notional == pytest.approx(2.70)  # the uncapped fee
    assert fee_usd(notional, premium, gst=0.0) == pytest.approx(1.575)  # capped at 3.5% of premium
    assert fee_usd(notional, premium) == pytest.approx(1.8585)


def test_fee_uncapped_when_the_premium_is_large():
    # 10 BTC contracts, spot 90,000, premium 5,000: 0.01% of 900 is 0.09, far below the 1.75 cap
    assert fee_usd(900.0, 50.0, gst=0.0) == pytest.approx(0.09)
    assert fee_usd(900.0, 50.0) == pytest.approx(0.1062)


def test_fee_worthless_expiry_pays_nothing_and_negative_inputs_are_refused():
    assert fee_usd(27_000.0, 0.0) == 0.0
    for notional, premium in ((-1.0, 1.0), (1.0, -1.0)):
        with pytest.raises(ValueError):
            fee_usd(notional, premium)


# --- paper fills ---------------------------------------------------------------------------

def test_paper_buy_fills_at_the_ask_never_at_mark_or_mid(ledger):
    fill = PaperBroker(ledger).buy("s", ticker(), 5, BTC, ts=100)
    assert (fill.ts, fill.strategy, fill.symbol, fill.side) == (100, "s", SYM, "buy")
    assert (fill.contracts, fill.price, fill.contract_value, fill.mode) == (5, 12.0, BTC, "paper")
    # notional 45111.7 x 5 x 0.001 = 225.56 -> 0.0226; premium 0.06 -> cap 0.0021; x 1.18
    assert fill.fee == pytest.approx(0.002478)
    assert ledger.fills() == [fill]
    assert ledger.positions("s") == {SYM: Position(SYM, 5, 12.0, 100, BTC)}


def test_paper_fills_are_capped_by_the_displayed_size(ledger):
    paper = PaperBroker(ledger)
    assert paper.buy("s", ticker(ask_size="3"), 10, BTC, 1).contracts == 3
    assert paper.buy("s", ticker(ask_size="50"), 10, BTC, 2).contracts == 10
    sold = paper.sell("s", ticker(bid_size="4"), 13, BTC, 3)
    assert (sold.side, sold.contracts, sold.price) == ("sell", 4, 10.2)  # at the bid, for what it shows
    assert sold.fee == pytest.approx(0.035 * 10.2 * 4 * BTC * 1.18)
    assert ledger.positions("s")[SYM].contracts == 9


@pytest.mark.parametrize("bad", [
    ticker(ask=None), ticker(ask_size=None), ticker(ask_size="0"), ticker(ask="0"),
    ticker(ask="-1"), ticker(ask="nan"), ticker(ask="inf"), ticker(ask="n/a"), ticker(spot=None),
    {**ticker(), "quotes": None}, {k: v for k, v in ticker().items() if k != "quotes"},
], ids=["null-ask", "null-size", "zero-size", "zero-ask", "negative-ask", "nan-ask", "inf-ask",
        "text-ask", "null-spot", "null-quotes", "no-quotes"])
def test_paper_buy_without_a_usable_ask_does_nothing(ledger, bad):
    assert PaperBroker(ledger).buy("s", bad, 5, BTC, 1) is None
    assert ledger.fills() == []


def test_a_one_sided_quote_blocks_only_its_own_side(ledger):
    paper = PaperBroker(ledger)
    no_bid = ticker(bid=None, bid_size=None)  # 44 of the 1533 recorded tickers look like this
    assert paper.buy("s", no_bid, 2, BTC, 1).contracts == 2
    assert paper.sell("s", no_bid, 2, BTC, 2) is None
    assert paper.sell("s", ticker(bid_size="0"), 2, BTC, 2) is None
    assert paper.buy("s", ticker(), 0, BTC, 3) is None and paper.buy("s", ticker(), -4, BTC, 3) is None
    assert paper.sell("s", ticker(ask=None, ask_size=None), 1, BTC, 4).contracts == 1
    assert ledger.positions("s")[SYM].contracts == 1


# --- long-only, one book per strategy -------------------------------------------------------

def test_sell_never_exceeds_what_that_strategy_holds(ledger):
    paper = PaperBroker(ledger)
    assert paper.sell("s", ticker(), 5, BTC, 1) is None  # nothing held
    paper.buy("s", ticker(), 3, BTC, 2)
    paper.buy("other", ticker(), 7, BTC, 2)  # another book holding the same symbol
    assert paper.sell("s", ticker(), 10, BTC, 3).contracts == 3  # clamped to this book's 3
    assert paper.sell("s", ticker(), 10, BTC, 4) is None
    assert ledger.positions("s") == {}
    assert ledger.positions("other") == {SYM: Position(SYM, 7, 12.0, 2, BTC)}  # untouched


def test_the_ledger_itself_refuses_a_short_and_is_left_unchanged(ledger):
    PaperBroker(ledger).buy("s", ticker(), 3, BTC, 1)
    before = ledger.fills()
    for symbol, side, contracts in ((SYM, "sell", 4), (SYM, "settle", 4), ("P-BTC-60000-111226", "sell", 1)):
        with pytest.raises(ValueError, match="long-only"):
            ledger.record(Fill(2, "s", symbol, side, contracts, 10.0, 0.0, BTC, "paper"))
    with pytest.raises(ValueError, match="long-only"):  # another strategy's holding does not count
        ledger.record(Fill(2, "other", SYM, "sell", 1, 10.0, 0.0, BTC, "paper"))
    assert ledger.fills() == before
    ledger.record(Fill(3, "s", SYM, "sell", 3, 10.0, 0.0, BTC, "paper"))  # exactly the holding is fine
    assert ledger.positions("s") == {}


@pytest.mark.parametrize("change", [
    {"contracts": 0}, {"contracts": -1}, {"contracts": 1.5}, {"price": float("nan")},
    {"price": -1.0}, {"price": None}, {"fee": -0.01}, {"fee": float("inf")},
    {"contract_value": 0.0}, {"side": "short"}, {"mode": "sim"},
], ids=str)
def test_the_ledger_refuses_malformed_fills(ledger, change):
    good = Fill(1, "s", SYM, "buy", 1, 12.0, 0.01, BTC, "paper")
    with pytest.raises(ValueError, match="malformed"):
        ledger.record(dataclasses.replace(good, **change))
    assert ledger.fills() == []


def test_one_book_never_mixes_multipliers_or_paper_with_live(ledger):
    ledger.record(Fill(1, "s", SYM, "buy", 2, 12.0, 0.0, BTC, "paper"))
    with pytest.raises(ValueError, match="contract_value"):
        ledger.record(Fill(2, "s", SYM, "sell", 1, 12.0, 0.0, ETH, "paper"))
    with pytest.raises(ValueError, match="paper fills"):
        ledger.record(Fill(2, "s", SYM, "sell", 1, 12.0, 0.0, BTC, "live"))
    ledger.record(Fill(2, "live-book", SYM, "buy", 1, 12.0, 0.0, BTC, "live"))  # its own book is fine
    assert [f.mode for f in ledger.fills()] == ["paper", "live"]


# --- settlement ----------------------------------------------------------------------------

@pytest.mark.parametrize("symbol,spot,value", [
    ("C-BTC-71000-111226", 72_500.0, 1_500.0),  # call in the money
    ("C-BTC-71000-111226", 70_000.0, 0.0),  # call worthless
    ("P-BTC-71000-111226", 70_000.0, 1_000.0),  # put in the money
    ("P-BTC-71000-111226", 71_000.0, 0.0),  # put exactly at the strike: worthless
    ("C-ETH-2500-111226", 2_500.5, 0.5),  # barely in the money: the 3.5% cap binds
])
def test_settle_closes_at_intrinsic_and_charges_the_settlement_fee(ledger, symbol, spot, value):
    paper = PaperBroker(ledger)
    paper.buy("s", ticker(symbol), 10, BTC, 1)
    fill = paper.settle("s", symbol, spot, 2)
    assert (fill.side, fill.contracts, fill.price, fill.contract_value) == ("settle", 10, value, BTC)
    # 0.01% of notional, capped at 3.5% of the settlement value, plus 18% GST
    assert fill.fee == pytest.approx(min(0.0001 * spot * 10 * BTC, 0.035 * value * 10 * BTC) * 1.18)
    assert (fill.fee == 0) == (value == 0)
    assert ledger.positions("s") == {}
    assert paper.settle("s", symbol, spot, 3) is None  # nothing left to settle


def test_settle_refuses_a_bad_spot_and_buy_refuses_what_could_never_be_settled(ledger):
    paper = PaperBroker(ledger)
    paper.buy("s", ticker(), 1, BTC, 1)
    for bad in (0.0, -5.0, float("nan"), None):
        with pytest.raises(ValueError):
            paper.settle("s", SYM, bad, 2)
    for symbol in ("BTCUSD", "MV-BTC-71000-111226", "C-BTC-71000-991399"):
        with pytest.raises(ValueError):
            paper.buy("s", {**ticker(), "symbol": symbol}, 1, BTC, 3)
    assert len(ledger.fills()) == 1
    assert paper.settle("s", SYM, "72500", 4).price == 1_500.0  # a recorder-style string is fine


# --- accounting ----------------------------------------------------------------------------

def test_realized_pnl_at_average_cost_by_hand(ledger):
    ledger.record(Fill(10, "s", SYM, "buy", 10, 100.0, 0.30, BTC, "paper"))
    ledger.record(Fill(20, "s", SYM, "buy", 10, 200.0, 0.50, BTC, "paper"))
    assert ledger.positions("s") == {SYM: Position(SYM, 20, 150.0, 10, BTC)}
    assert ledger.realized_pnl("s") == 0.0  # nothing closed yet
    ledger.record(Fill(30, "s", SYM, "sell", 5, 300.0, 0.10, BTC, "paper"))
    # (300 - 150) x 5 x 0.001 = 0.75, less the 0.10 exit fee and 5/20 of the 0.80 entry fees
    assert ledger.realized_pnl("s") == pytest.approx(0.75 - 0.10 - 0.20)
    assert ledger.positions("s") == {SYM: Position(SYM, 15, pytest.approx(150.0), 10, BTC)}
    ledger.record(Fill(40, "s", SYM, "settle", 15, 0.0, 0.0, BTC, "paper"))
    # the rest expires worthless: -150 x 15 x 0.001 = -2.25, less the last 0.60 of entry fees
    assert ledger.realized_pnl("s", since_ts=40) == pytest.approx(-2.85)
    assert ledger.realized_pnl("s", since_ts=41) == 0.0
    # cash out (1.50 - 0.10) minus cash in (1.00 + 2.00 + 0.80)
    assert ledger.realized_pnl("s") == pytest.approx(1.40 - 3.80)
    # a position reopened after a full close starts a fresh average and entry time
    ledger.record(Fill(50, "s", SYM, "buy", 4, 10.0, 0.0, BTC, "paper"))
    assert ledger.positions("s") == {SYM: Position(SYM, 4, 10.0, 50, BTC)}


def test_the_book_follows_the_order_fills_were_recorded_in_not_their_timestamps(ledger):
    # if the clock steps back between a buy and its sell, the sell still comes second
    ledger.record(Fill(100, "s", SYM, "buy", 2, 100.0, 0.0, BTC, "paper"))
    ledger.record(Fill(50, "s", SYM, "sell", 2, 300.0, 0.0, BTC, "paper"))
    ledger.record(Fill(40, "s", SYM, "buy", 1, 500.0, 0.0, BTC, "paper"))
    assert ledger.realized_pnl("s") == pytest.approx(0.4)
    assert ledger.positions("s") == {SYM: Position(SYM, 1, 500.0, 40, BTC)}


SYMBOLS = {"C-BTC-71000-111226": BTC, "P-BTC-65000-111226": BTC,
           "C-ETH-2500-111226": ETH, "P-ETH-2300-111226": ETH}


@pytest.mark.parametrize("seed", range(6))
def test_accounting_identity_over_random_trading_in_two_books(ledger, seed):
    rng = random.Random(seed)
    paper = PaperBroker(ledger)
    cash = {"alpha": 0.0, "beta": 0.0}  # kept here from the returned fills, not by the ledger
    held = {(book, symbol): 0 for book in cash for symbol in SYMBOLS}

    def account(fill: Fill | None) -> None:
        if fill is None:
            return
        assert fill.contracts > 0 and fill.fee >= 0
        gross = fill.price * fill.contracts * fill.contract_value
        if fill.side == "buy":
            cash[fill.strategy] -= gross + fill.fee
            held[fill.strategy, fill.symbol] += fill.contracts
        else:
            cash[fill.strategy] += gross - fill.fee
            held[fill.strategy, fill.symbol] -= fill.contracts

    for step in range(250):
        book, symbol = rng.choice(list(cash)), rng.choice(list(SYMBOLS))
        spot = rng.uniform(55_000, 80_000) if "BTC" in symbol else rng.uniform(1_800, 3_000)
        bid = round(rng.uniform(0.5, 900), 1)
        quote = ticker(symbol, bid=str(bid), ask=str(round(bid * rng.uniform(1.0, 1.3) + 0.1, 1)),
                       bid_size=rng.choice([None, "0", "1", "7", "400"]),
                       ask_size=rng.choice([None, "0", "2", "9", "400"]), spot=str(spot))
        action = rng.random()
        if action < 0.5:
            account(paper.buy(book, quote, rng.randint(1, 20), SYMBOLS[symbol], step))
        elif action < 0.9:  # often asks for more than is held
            account(paper.sell(book, quote, rng.randint(1, 30), SYMBOLS[symbol], step))
        else:
            account(paper.settle(book, symbol, spot, step))
        assert min(held.values()) >= 0  # never short, and the ledger agrees with our own count
        for name in cash:
            assert {s: p.contracts for s, p in ledger.positions(name).items()} == {
                s: n for (b, s), n in held.items() if b == name and n}

    for (book, symbol), contracts in held.items():  # close the books: whatever is left expires
        if contracts:
            account(paper.settle(book, symbol, 70_000.0 if "BTC" in symbol else 2_400.0, 1_000))
    assert len(ledger.fills()) > 60 and {f.side for f in ledger.fills()} == {"buy", "sell", "settle"}
    for name in cash:
        assert ledger.positions(name) == {}
        assert ledger.realized_pnl(name) == pytest.approx(cash[name], abs=0.005)  # to the cent
    assert abs(cash["alpha"] - cash["beta"]) > 0.01  # two books, two results


# --- durability ----------------------------------------------------------------------------

def test_ledger_survives_reopen_mid_position(tmp_path):
    path = str(tmp_path / "ledger.sqlite")
    first = Ledger(path)
    PaperBroker(first).buy("s", ticker(), 5, BTC, 100)
    PaperBroker(first).sell("s", ticker(), 2, BTC, 200)
    again = Ledger(path)  # what a restarted process sees
    assert again.fills() == first.fills() and len(again.fills()) == 2
    assert again.positions("s") == {SYM: Position(SYM, 3, 12.0, 100, BTC)}
    assert again.realized_pnl("s") == first.realized_pnl("s") != 0
    assert PaperBroker(again).sell("s", ticker(), 99, BTC, 300).contracts == 3  # and trades on from it


def test_two_writers_cannot_interleave_a_check_and_an_insert(tmp_path):
    path = str(tmp_path / "ledger.sqlite")
    ours, theirs = Ledger(path), Ledger(path)
    theirs._db.execute("PRAGMA busy_timeout = 50")  # fail fast instead of waiting 5 s for the lock
    ours.record(Fill(1, "s", SYM, "buy", 1, 12.0, 0.0, BTC, "paper"))
    real_check = ours._check

    def check_then_race(fill: Fill) -> None:
        real_check(fill)  # we have verified that 1 is held...
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            theirs.record(Fill(2, "s", SYM, "sell", 1, 12.0, 0.0, BTC, "paper"))  # ...and it stays ours

    ours._check = check_then_race
    ours.record(Fill(2, "s", SYM, "sell", 1, 12.0, 0.0, BTC, "paper"))
    assert [f.side for f in theirs.fills()] == ["buy", "sell"] and theirs.positions("s") == {}


def test_ledger_survives_a_process_killed_mid_position(tmp_path):
    path = str(tmp_path / "ledger.sqlite")
    script = ("import json, os, sys\n"
              "from broker import Ledger, PaperBroker\n"
              "PaperBroker(Ledger(sys.argv[1])).buy('s', json.loads(sys.argv[2]), 5, 0.001, 100)\n"
              "os._exit(9)  # die at once: no close, no interpreter shutdown\n")
    done = subprocess.run([sys.executable, "-c", script, path, json.dumps(ticker())],
                          cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert done.returncode == 9, done.stderr
    assert Ledger(path).positions("s") == {SYM: Position(SYM, 5, 12.0, 100, BTC)}


# --- the live broker, against the fake venue -------------------------------------------------

@pytest.fixture
def armed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")


def live_with(ledger: Ledger, *replies: object) -> tuple[LiveBroker, FakeVenue]:
    client, venue = client_with(*replies)
    return LiveBroker(ledger, client), venue


def venue_fills(filled: int, of: int | None = None, **fields: object) -> Callable:
    """A reply: the venue fills `filled` contracts of the order and cancels the rest. Works for
    the POST (reads the order sent) and for the lookup GET (the order size is then `of`)."""
    def reply(request: requests.PreparedRequest) -> tuple[int, dict]:
        if request.method == "POST":
            sent = json.loads(request.body)
            client_order_id, size = sent["client_order_id"], sent["size"]
        else:
            client_order_id, size = request.path_url.rsplit("/", 1)[1], of
        report = order(client_order_id, size, size - filled, "closed" if filled == size else "cancelled",
                       average_fill_price="11.5" if filled else None,
                       paid_commission="0.0123" if filled else "0")
        return ok({**report, **fields})
    return reply


@pytest.mark.parametrize("value", [None, "", "yes", "YES ", " YES", "1", "true", "Y"])
def test_live_broker_refuses_to_exist_unless_armed_exactly(ledger, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("DELTA_LIVE_TRADING", value)
    with pytest.raises(RuntimeError, match="DELTA_LIVE_TRADING"):
        LiveBroker(ledger, client_with()[0])


def test_live_broker_refuses_a_client_without_keys_even_when_armed(ledger, armed):
    with pytest.raises(RuntimeError, match="DELTA_API_KEY"):
        LiveBroker(ledger, client_with(key="", secret="")[0])


def test_live_buy_sends_a_marketable_ioc_limit_and_books_what_the_venue_filled(ledger, armed):
    live, venue = live_with(ledger, venue_fills(3))
    fill = live.buy("s", ticker(), 5, BTC, ts=100)
    (sent,) = venue.sent
    body = json.loads(sent.body)
    client_order_id = body.pop("client_order_id")
    assert (sent.method, sent.url) == ("POST", BASE + "/v2/orders")
    assert body == {"product_id": 166381, "size": 5, "side": "buy", "order_type": "limit_order",
                    "limit_price": "12", "time_in_force": "ioc", "reduce_only": False}
    assert len(client_order_id) == 32
    assert sent.headers["signature"] == wire_signature(SECRET, sent)
    # asked for 5 at 12; the venue filled 3 at 11.5 and charged 0.0123: that is what is booked
    assert fill == Fill(100, "s", SYM, "buy", 3, 11.5, 0.0123, BTC, "live")
    assert ledger.fills() == [fill]
    assert ledger.positions("s") == {SYM: Position(SYM, 3, 11.5, 100, BTC)}


def test_live_sell_is_reduce_only_at_the_bid_and_clamped_to_the_holding(ledger, armed):
    live, venue = live_with(ledger, venue_fills(4), venue_fills(4))
    live.buy("s", ticker(ask_size="4"), 9, BTC, 1)  # only 4 are displayed, so only 4 are sent
    fill = live.sell("s", ticker(), 10, BTC, 2)
    bought, sold = (json.loads(r.body) for r in venue.sent)
    assert bought["size"] == 4
    assert sold == {"product_id": 166381, "size": 4, "side": "sell", "order_type": "limit_order",
                    "limit_price": "10.2", "time_in_force": "ioc", "reduce_only": True,
                    "client_order_id": sold["client_order_id"]}
    assert sold["client_order_id"] != bought["client_order_id"]  # unique per order
    assert (fill.side, fill.contracts, fill.mode) == ("sell", 4, "live") and ledger.positions("s") == {}


def test_live_sends_nothing_when_there_is_nothing_to_do(ledger, armed):
    live, venue = live_with(ledger)
    assert live.sell("s", ticker(), 5, BTC, 1) is None  # nothing held
    assert live.buy("s", ticker(ask=None), 5, BTC, 1) is None
    assert live.buy("s", ticker(ask_size="0"), 5, BTC, 1) is None
    assert live.buy("s", ticker(), 0, BTC, 1) is None
    assert live.settle("s", SYM, 72_000.0, 1) is None
    assert venue.sent == [] and ledger.fills() == []


def test_live_order_that_fills_nothing_books_nothing(ledger, armed):
    live, venue = live_with(ledger, venue_fills(0))
    assert live.buy("s", ticker(), 5, BTC, 1) is None
    assert len(venue.sent) == 1 and ledger.fills() == []


def test_live_timeout_then_lookup_books_the_fill_the_venue_reports(ledger, armed):
    live, venue = live_with(ledger, TIMED_OUT, venue_fills(2, of=5))
    fill = live.buy("s", ticker(), 5, BTC, 100)
    assert [r.method for r in venue.sent] == ["POST", "GET"]  # one POST, never re-sent
    client_order_id = json.loads(venue.sent[0].body)["client_order_id"]
    assert venue.sent[1].path_url == f"/v2/orders/client_order_id/{client_order_id}"
    assert fill == Fill(100, "s", SYM, "buy", 2, 11.5, 0.0123, BTC, "live")
    assert ledger.fills() == [fill]


def test_live_timeout_with_a_failed_lookup_halts_and_books_nothing(ledger, armed):
    live, venue = live_with(ledger, TIMED_OUT, DOWN, DOWN, DOWN)
    with pytest.raises(OrderOutcomeUnknown):
        live.buy("s", ticker(), 5, BTC, 100)
    assert [r.method for r in venue.sent].count("POST") == 1 and ledger.fills() == []


def test_live_venue_rejection_raises_its_code_and_books_nothing(ledger, armed):
    rejection = (400, {"success": False, "error": {
        "code": "insufficient_margin", "context": {"additional_margin_required": "0.121"}}})
    live, venue = live_with(ledger, rejection)
    with pytest.raises(DeltaAPIError) as caught:
        live.buy("s", ticker(), 5, BTC, 100)
    assert caught.value.code == "insufficient_margin"
    assert len(venue.sent) == 1 and ledger.fills() == []


@pytest.mark.parametrize("fields", [
    {"unfilled_size": -1}, {"unfilled_size": None}, {"average_fill_price": None},
    {"average_fill_price": "nan"}, {"paid_commission": None}, {"paid_commission": "-1"},
], ids=str)
def test_live_reply_that_cannot_be_booked_halts_rather_than_guessing(ledger, armed, fields):
    live, venue = live_with(ledger, venue_fills(5, **fields))
    with pytest.raises(OrderOutcomeUnknown) as caught:
        live.buy("s", ticker(), 5, BTC, 100)
    assert caught.value.last_seen["state"] == "closed"  # the order did execute: it says so
    assert ledger.fills() == []


def test_live_refuses_before_sending_whatever_the_ledger_could_not_record(ledger, armed):
    PaperBroker(ledger).buy("paper-book", ticker(), 5, BTC, 1)
    live, venue = live_with(ledger, venue_fills(2))
    for trade in (live.buy, live.sell):  # a live order must never be sized from paper holdings
        with pytest.raises(ValueError, match="paper fills"):
            trade("paper-book", ticker(), 2, BTC, 2)
    live.buy("s", ticker(), 2, BTC, 3)
    with pytest.raises(ValueError, match="contract_value"):
        live.buy("s", ticker(), 1, ETH, 4)  # wrong multiplier for the open position
    assert len(venue.sent) == 1  # only the one good order ever went out


def test_live_settle_books_from_the_settlement_spot_without_calling_the_venue(ledger, armed):
    live, venue = live_with(ledger, venue_fills(5))
    live.buy("s", ticker(), 5, BTC, 1)
    fill = live.settle("s", SYM, 72_500.0, 2)
    assert (fill.side, fill.contracts, fill.price, fill.mode) == ("settle", 5, 1_500.0, "live")
    assert fill.fee == pytest.approx(0.0001 * 72_500 * 5 * BTC * 1.18)
    assert len(venue.sent) == 1 and ledger.positions("s") == {}


@pytest.mark.parametrize("product, expected", [
    ({"taker_commission_rate": "0.0003"}, 0.0003),
    ({"taker_commission_rate": "0.0001"}, 0.0001),
    ({"taker_commission_rate": "0"}, 0.0),
    ({"taker_commission_rate": None}, 0.0001),
    ({}, 0.0001),
    ({"taker_commission_rate": "nan"}, 0.0001),
    ({"taker_commission_rate": "inf"}, 0.0001),
    ({"taker_commission_rate": "1.0"}, 0.0001),
    ({"taker_commission_rate": "-0.01"}, 0.0001),
])
def test_product_fee_rate_parses_venue_rate_or_falls_back(product, expected):
    assert product_fee_rate(product) == pytest.approx(expected)


def test_paper_broker_honors_custom_fee_rate_on_buy_sell_and_settle(ledger):
    paper = PaperBroker(ledger)
    # 0.0003 (3 bps): notional = 100 * 10 * 0.001 = 1.0, fee = 0.0003 * 1.18 (below 3.5% premium cap)
    buy = paper.buy("s", ticker(spot="100"), 10, BTC, 1, fee_rate=0.0003)
    assert buy.fee == pytest.approx(0.0003 * 1.0 * 1.18)
    sell = paper.sell("s", ticker(spot="100"), 5, BTC, 2, fee_rate=0.0003)
    assert sell.fee == pytest.approx(0.0003 * 1.0 * 0.5 * 1.18)
    # Settlement uses spot = 72000 -> notional = 72000 * 5 * 0.001 = 360.0, fee = 0.0003 * 360 * 1.18
    settle = paper.settle("s", SYM, 72_000.0, 3, fee_rate=0.0003)
    assert settle.fee == pytest.approx(0.0003 * 360.0 * 1.18)
    zero = paper.buy("z", ticker(spot="100"), 1, BTC, 4, fee_rate=0.0)
    assert zero.fee == 0.0


def test_ledger_day_open_is_first_write_wins_per_strategy_and_day(ledger):
    assert ledger.day_open("s", 86400) is None
    assert ledger.record_day_open("s", 86400, 1050.0) == pytest.approx(1050.0)
    assert ledger.record_day_open("s", 86400, 990.0) == pytest.approx(1050.0)
    assert ledger.day_open("s", 86400) == pytest.approx(1050.0)
    assert ledger.record_day_open("s", 2 * 86400, 980.0) == pytest.approx(980.0)
    assert ledger.record_day_open("other", 86400, 1000.0) == pytest.approx(1000.0)


def test_live_broker_refreshes_quote_and_enforces_entry_slippage_guard(ledger, armed):
    # Fresh ask within 2% slippage tolerance -> uses fresh ask limit and fills
    fresh_ok = ok(ticker(ask="12.2", bid="11.8"))
    client, venue = client_with(fresh_ok, venue_fills(3))
    live = LiveBroker(ledger, client, refresh_quote=True, entry_slippage_pct=0.02, exit_slippage_pct=0.02)
    fill = live.buy("s", ticker(ask="12.0"), 3, BTC, 1)
    assert fill is not None and fill.contracts == 3
    assert [r.path_url for r in venue.sent] == [f"/v2/tickers/{SYM}", "/v2/orders"]
    assert json.loads(venue.sent[1].body)["limit_price"] == "12.2"

    # Fresh ask jumped 5% above snapshot (> 2% cap) -> skips order without posting
    fresh_high = ok(ticker(ask="12.6", bid="12.0"))
    client2, venue2 = client_with(fresh_high)
    live2 = LiveBroker(ledger, client2, refresh_quote=True, entry_slippage_pct=0.02, exit_slippage_pct=0.02)
    assert live2.buy("s", ticker(ask="12.0"), 2, BTC, 2) is None
    assert [r.path_url for r in venue2.sent] == [f"/v2/tickers/{SYM}"]


def test_live_broker_exit_slippage_buffer_floors_to_tick_size(ledger, armed):
    client, venue = client_with(
        ok(ticker(ask="12.0", bid="11.5")), venue_fills(5),
        ok(ticker(ask="11.0", bid="10.0")), venue_fills(5),
    )
    live = LiveBroker(ledger, client, refresh_quote=True, entry_slippage_pct=0.02, exit_slippage_pct=0.025)
    live.buy("s", ticker(ask="12.0"), 5, BTC, 1, tick_size="0.1")
    # Fresh bid = 10.0, 2.5% buffer = 9.75 -> floored to tick 0.1 = "9.7"
    sold = live.sell("s", ticker(bid="10.5"), 5, BTC, 2, tick_size="0.1")
    assert sold is not None and sold.contracts == 5
    sell_body = json.loads(venue.sent[3].body)
    assert sell_body["side"] == "sell" and sell_body["reduce_only"] is True
    assert sell_body["limit_price"] == "9.7"
    # Tiny price never floors below 1 tick
    assert _tick_down("0.1", 0.5, "0.1") == "0.1"
    # Unchanged when tick_size is None
    assert _tick_down("10.0", 0.02, None) == "10.0"
