"""Decision-loop tests on a synthetic chain: flips, entries, sizing, every exit rule, every gate.

Nothing here reaches a real host: delta_data.fetch is replaced in every test, live orders end in
the FakeVenue from test_client, and every path the harness writes is inside the test's tmp folder.
"""
import copy
import dataclasses
import gzip
import json
import logging
import math
import os
import sys
from datetime import datetime, timezone

import pytest

import broker as brk
import delta_client
import delta_data
import harness
import pricing
import strategy
from tests.test_client import DOWN as VENUE_DOWN  # DOWN here is a candle series
from tests.test_client import TIMED_OUT, client_with, offline, ok, order  # noqa: F401  (offline is autouse)

NOW = int(datetime(2026, 12, 6, 12, tzinfo=timezone.utc).timestamp())  # a 5-minute boundary, 5.0 days before 111226 expiry
BAR = 300
SPOT = 50_000.0
CV = 0.001
CFG = {
    "capital_usd": 1000.0, "risk_per_trade_pct": 0.02, "daily_loss_pct": 0.05,
    "max_drawdown_pct": 0.20, "max_data_age_s": 180, "bar_minutes": 5, "warmup_bars": 12,
    "max_signal_age_min": 10, "pass_observations": 10, "underlyings": {"BTC": "BTCUSD"},
    "supertrend": {"period": 10, "multiplier": 3.0},
    "contract": {"dte_min": 2.0, "dte_max": 8.0, "delta_target": 0.40,
                 "delta_min": 0.25, "delta_max": 0.55, "max_spread": 0.08},
    "exits": {"take_profit": None, "stop_loss": 0.5, "max_hold_h": 72, "exit_before_expiry_h": 24},
    "strategies": {"supertrend": {"kind": "supertrend"}},
}
TWO_BOOKS = {**CFG, "strategies": {"supertrend": {"kind": "supertrend"}, "null": {"kind": "coin", "seed": "x"}}}


def candles(closes: list[float], end: int = NOW) -> list[dict]:
    """Closed 5-minute bars with these closes, the last one closing at `end`."""
    start = end - BAR * len(closes)
    return [{"time": start + BAR * i, "high": c + 1, "low": c - 1, "close": c} for i, c in enumerate(closes)]


DIP = [100.0] * 12 + [80.0] * 5                              # the trend turns down on bar 12 and stays down
UP = candles(DIP + [100.0])                                  # ...then flips up on the bar closing at NOW
DOWN = candles([100.0] * 17 + [80.0])                        # flips down on the bar closing at NOW
FLAT = candles([100.0] * 18)                                 # never flips
REVERSAL = candles(DIP + [100.0] * 12 + [80.0], NOW + 3600)  # UP, then a flip down on the bar closing an hour later


def ticker(kind: str, strike: int, sigma: float = 1.0, spread: float = 0.01) -> dict:
    symbol = f"{kind}-BTC-{strike}-111226"
    is_call, _, k, expiry = pricing.parse_symbol(symbol)
    mid = pricing.price(SPOT, k, pricing.year_fraction(expiry, NOW), sigma, is_call)
    return {
        "symbol": symbol, "underlying_asset_symbol": "BTC", "spot_price": str(SPOT), "timestamp": NOW * 1_000_000,
        "quotes": {"best_bid": str(mid * (1 - spread / 2)), "best_ask": str(mid * (1 + spread / 2)),
                   "bid_size": "100000", "ask_size": "100000"},
    }


def chain(**kw) -> list[dict]:
    return [ticker(kind, k, **kw) for kind in ("C", "P") for k in range(44_000, 57_000, 500)]


def products(tickers: list[dict], **status) -> dict[str, dict]:
    return {t["symbol"]: {"contract_value": str(CV), "state": "live", "trading_status": "operational", **status}
            for t in tickers}


def no_network(path: str, tries: int = 3) -> list[dict]:
    raise AssertionError(f"a test tried to fetch {path}")


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Every file the harness reads or writes is in tmp_path, and nothing is fetched."""
    monkeypatch.setattr(harness, "HALT_FILE", str(tmp_path / "HALT"))
    monkeypatch.setattr(delta_data, "DATA", str(tmp_path))  # the per-mode HALT file and main()'s ledger live here
    monkeypatch.setattr(delta_data, "fetch", no_network)
    monkeypatch.setattr(harness, "_bars", {}, raising=False)
    monkeypatch.setattr(harness, "_unsettled", {}, raising=False)


@pytest.fixture
def env(tmp_path):
    ledger = brk.Ledger(str(tmp_path / "ledger.sqlite"))
    return ledger, {"supertrend": brk.PaperBroker(ledger)}, tmp_path


def stamp(tickers: list[dict], ts: int) -> list[dict]:
    return [dict(t, timestamp=ts * 1_000_000) for t in tickers]


def run(env, tickers, bars=UP, now=NOW, snap_ts=None, quote_ts=None, cfg=CFG, catalogue=None) -> None:
    """One cycle at `now`, on quotes the venue stamped `quote_ts` in a snapshot written at `snap_ts` (default: now)."""
    ledger, brokers, _ = env
    snap = {"ts": now if snap_ts is None else snap_ts, "tickers": stamp(tickers, now if quote_ts is None else quote_ts)}
    harness.cycle(cfg, snap, products(tickers) if catalogue is None else catalogue,
                  {} if bars is None else {"BTC": bars}, brokers, ledger, now)


def requote(tickers: list[dict], symbol: str, factor: float) -> list[dict]:
    out = copy.deepcopy(tickers)
    for t in out:
        if t["symbol"] == symbol:
            q = t["quotes"]
            q["best_bid"], q["best_ask"] = str(float(q["best_bid"]) * factor), str(float(q["best_ask"]) * factor)
    return out


def by(tickers: list[dict], symbol: str) -> dict:
    return next(t for t in tickers if t["symbol"] == symbol)


def sides(ledger, book: str = "supertrend") -> list[str]:
    return [f.side for f in ledger.fills(book)]


def hold(ledger, tickers: list[dict], symbol: str = "C-BTC-52000-111226", book: str = "supertrend",
         ts: int = NOW, mode: str = "paper") -> brk.Fill:
    """Put a position straight into the ledger, bought at the chain's ask."""
    fill = brk.Fill(ts, book, symbol, "buy", 10, float(by(tickers, symbol)["quotes"]["best_ask"]), 0.0, CV, mode)
    ledger.record(fill)
    return fill


# --- signals and contract selection -----------------------------------------------------------

def test_breakout_signal():
    assert strategy.breakout([1, 2, 3, 4], 3) == 1
    assert strategy.breakout([4, 3, 2, 1], 3) == -1
    assert strategy.breakout([1, 3, 2, 2.5], 3) == 0
    assert strategy.breakout([1, 2], 3) == 0          # not enough history
    assert strategy.breakout([1, 2, 3, 3], 3) == 0    # equal to the high is not a breakout


def test_coin_is_deterministic_fair_and_calibrated():
    assert strategy.coin("s:BTC:1", 0.5) == strategy.coin("s:BTC:1", 0.5)
    draws = [strategy.coin(f"s:BTC:{i}", 0.1) for i in range(20_000)]
    fired = [d for d in draws if d]
    assert 0.09 < len(fired) / len(draws) < 0.11
    assert 0.45 < sum(d > 0 for d in fired) / len(fired) < 0.55


def test_the_synthetic_series_flip_where_the_tests_say_they_do():
    assert strategy.last_flip(UP, BAR, 10, 3.0) == (NOW, 1)
    assert strategy.last_flip(DOWN, BAR, 10, 3.0) == (NOW, -1)
    assert strategy.last_flip(FLAT, BAR, 10, 3.0) is None
    assert strategy.last_flip(REVERSAL, BAR, 10, 3.0) == (NOW + 3600, -1)
    assert strategy.last_flip(REVERSAL[:-1], BAR, 10, 3.0) == (NOW, 1)  # the same flip as UP until the last bar


def test_select_contract_picks_target_delta_and_right_type():
    tickers = chain()
    for direction, kind in ((1, "C"), (-1, "P")):
        t, iv, delta = strategy.select_contract(tickers, "BTC", direction, NOW, CFG["contract"], products(tickers), NOW)
        assert t["symbol"].startswith(kind)
        assert abs(delta - 0.40) < 0.05 and 0.9 < iv < 1.1
        others = [strategy.select_contract([x], "BTC", direction, NOW, CFG["contract"], products(tickers), NOW)
                  for x in tickers]
        assert all(o is None or abs(o[2] - 0.40) >= abs(delta - 0.40) for o in others)


def test_select_contract_filters():
    def pick(tickers, underlying="BTC", now=NOW, catalogue=None, min_quote_ts=NOW):
        return strategy.select_contract(tickers, underlying, 1, now, CFG["contract"],
                                        products(tickers) if catalogue is None else catalogue, min_quote_ts)

    assert pick(chain(spread=0.20)) is None             # too wide
    assert pick(chain(), underlying="ETH") is None      # other asset
    assert pick(chain(), now=NOW + 4 * 86400) is None   # 1 day left
    one_sided = chain()
    for t in one_sided:
        t["quotes"]["best_bid"] = None
    assert pick(one_sided) is None
    assert pick(chain(), min_quote_ts=NOW + 1) is None  # every quote predates the bound
    assert pick([{k: v for k, v in t.items() if k != "timestamp"} for t in chain()]) is None  # undated quotes
    assert pick(chain(), catalogue={}) is None          # not in the catalogue: not tradable


def test_select_contract_skips_what_a_taker_cannot_trade_and_takes_the_next_best():
    tickers = chain()
    best = strategy.select_contract(tickers, "BTC", 1, NOW, CFG["contract"], products(tickers), NOW)[0]["symbol"]
    for flaw in ({"trading_status": "disrupted_post_only"}, {"state": "expired"}, {"trading_status": None}):
        catalogue = products(tickers)
        catalogue[best] = {**catalogue[best], **flaw}   # e.g. a new listing inside its post-only auction
        second = strategy.select_contract(tickers, "BTC", 1, NOW, CFG["contract"], catalogue, NOW)[0]["symbol"]
        assert second != best and second.startswith("C-BTC")
    stale = [dict(t, timestamp=(NOW - 1) * 1_000_000) if t["symbol"] == best else t for t in tickers]
    assert strategy.select_contract(stale, "BTC", 1, NOW, CFG["contract"], products(tickers), NOW)[0]["symbol"] == second
    no_spot = [dict(t, spot_price=None) if t["symbol"] == best else t for t in tickers]
    assert strategy.select_contract(no_spot, "BTC", 1, NOW, CFG["contract"], products(tickers), NOW)[0]["symbol"] == second


# --- entries ----------------------------------------------------------------------------------

def test_flip_up_buys_a_call_at_the_ask_within_budget(env):
    ledger, _, _ = env
    tickers = chain()
    run(env, tickers)
    (fill,) = ledger.fills("supertrend")
    t = by(tickers, fill.symbol)
    assert fill.side == "buy" and fill.symbol.startswith("C-BTC") and fill.mode == "paper"
    assert fill.price == float(t["quotes"]["best_ask"])
    cost = fill.price * fill.contracts * CV + fill.fee
    assert cost <= 20.0 < cost + cost / fill.contracts   # 2% of 1000, and sized right up to it


def test_flip_down_buys_a_put(env):
    ledger, _, _ = env
    run(env, chain(), bars=DOWN)
    assert ledger.fills("supertrend")[0].symbol.startswith("P-BTC")


def test_no_flip_no_trade_and_implied_vol_is_no_longer_a_filter(env):
    ledger, _, _ = env
    run(env, chain(), bars=FLAT)                              # the trend never changed
    run(env, chain(), bars=candles(DIP, NOW))                 # mid-trend: it turned down 25 minutes ago
    assert ledger.fills("supertrend") == []
    run(env, chain(sigma=3.0))                                # options priced at 300% vol on a flip: still bought
    assert sides(ledger) == ["buy"]


@pytest.mark.parametrize("age_s,bought", [(540, True), (600, True), (601, False), (900, False)])
def test_a_signal_expires_after_max_signal_age(env, age_s, bought):
    ledger, _, _ = env
    later = candles(DIP + [100.0] + [100.0] * (age_s // BAR), NOW + BAR * (age_s // BAR))  # quiet bars after the flip
    assert strategy.last_flip(later, BAR, 10, 3.0) == (NOW, 1)
    run(env, chain(), bars=later, now=NOW + age_s)
    assert sides(ledger) == (["buy"] if bought else [])       # nothing is bought late


def test_quotes_taken_before_the_signal_bar_closed_cannot_fill_it(env):
    ledger, _, _ = env
    # the flip bar closes at NOW; the harness wakes 8 s later holding quotes from 50 s before the close
    run(env, chain(), now=NOW + 8, snap_ts=NOW - 50, quote_ts=NOW - 50)
    assert ledger.fills("supertrend") == []
    run(env, chain(), now=NOW + 8, snap_ts=NOW + 7, quote_ts=NOW - 50)   # a fresh file does not make old quotes new
    assert ledger.fills("supertrend") == []
    run(env, chain(), now=NOW + 8, quote_ts=NOW + 1)                     # quotes from after the close
    assert sides(ledger) == ["buy"]


def test_each_contract_needs_its_own_quote_from_after_the_signal_bar(env):
    ledger, brokers, _ = env
    tickers = stamp(chain(), NOW - 50)                                   # every BTC quote predates the close...
    eth = dict(tickers[0], symbol="C-ETH-1500-111226", underlying_asset_symbol="ETH", timestamp=(NOW + 1) * 1_000_000)
    snap = {"ts": NOW + 8, "tickers": tickers + [eth]}                   # ...though the snapshot's newest quote does not
    harness.cycle(CFG, snap, products(snap["tickers"]), {"BTC": UP}, brokers, ledger, NOW + 8)
    assert ledger.fills("supertrend") == []


def test_a_contract_whose_own_quote_is_stale_is_passed_over(env):
    ledger, brokers, _ = env
    now = NOW + 500                                                      # the flip is 500 s old: still a live signal
    bars = candles(DIP + [100.0, 100.0], NOW + BAR)
    fresh = stamp(chain(), now)
    best = strategy.select_contract(fresh, "BTC", 1, now, CFG["contract"], products(fresh), NOW)[0]["symbol"]
    frozen = [dict(t, timestamp=(now - 181) * 1_000_000) if t["symbol"] == best else t for t in fresh]
    harness.cycle(CFG, {"ts": now, "tickers": frozen}, products(frozen), {"BTC": bars}, brokers, ledger, now)
    (fill,) = ledger.fills("supertrend")
    assert fill.symbol != best and fill.symbol.startswith("C-BTC")       # quoted after the bar closed, but 181 s ago


def test_no_entry_when_a_bar_has_closed_since_the_quotes(env):
    ledger, _, _ = env
    run(env, chain(), now=NOW + 305, quote_ts=NOW + 290)   # the bar closing at NOW + 300 is not in these quotes' bars
    assert ledger.fills("supertrend") == []
    run(env, chain(), now=NOW + 295, quote_ts=NOW + 290)
    assert sides(ledger) == ["buy"]


def test_no_entry_on_a_contract_the_venue_will_not_let_a_taker_trade(env):
    ledger, _, _ = env
    tickers = chain()
    run(env, tickers, catalogue=products(tickers, trading_status="disrupted_post_only"))   # a new-listing auction
    run(env, tickers, catalogue=products(tickers, state="upcoming"))
    run(env, tickers, catalogue={s: {"contract_value": str(CV)} for s in products(tickers)})  # status unknown
    assert ledger.fills("supertrend") == []
    run(env, tickers)
    assert sides(ledger) == ["buy"]


# --- exits ------------------------------------------------------------------------------------

@pytest.mark.parametrize("factor,later_h", [(0.45, 1), (1.0, 73), (1.0, 97)])
def test_each_safety_net_closes_the_position(env, factor, later_h):
    ledger, _, _ = env
    tickers = chain()
    run(env, tickers)
    symbol = ledger.fills("supertrend")[0].symbol
    later = NOW + later_h * 3600   # 73h trips max_hold; 97h is inside 24h of expiry
    run(env, requote(tickers, symbol, factor), now=later)   # the same bars: no new flip
    assert sides(ledger) == ["buy", "sell"] and ledger.positions("supertrend") == {}


@pytest.mark.parametrize("exits,sold", [({"take_profit": None}, False), ({}, False), ({"take_profit": 1.0}, True)])
def test_take_profit_is_optional_and_off_unless_configured(env, exits, sold):
    ledger, _, _ = env
    rules = {k: v for k, v in CFG["exits"].items() if k != "take_profit"} | exits
    tickers = chain()
    run(env, tickers)
    doubled = requote(tickers, ledger.fills("supertrend")[0].symbol, 2.1)
    run(env, doubled, now=NOW + 3600, cfg={**CFG, "exits": rules})
    assert sides(ledger) == (["buy", "sell"] if sold else ["buy"])


def test_position_is_held_when_no_rule_fires(env):
    ledger, _, _ = env
    tickers = chain()
    run(env, tickers)
    run(env, requote(tickers, ledger.fills("supertrend")[0].symbol, 1.3), now=NOW + 3600)
    assert sides(ledger) == ["buy"] and len(ledger.positions("supertrend")) == 1


def test_the_opposite_flip_exits_then_enters_the_other_side(env):
    ledger, _, _ = env
    run(env, chain())
    run(env, chain(), bars=REVERSAL[:-1], now=NOW + 3300)    # an hour of quiet bars: held
    assert sides(ledger) == ["buy"]
    run(env, chain(), bars=REVERSAL, now=NOW + 3600)         # the trend flips down
    call, sold, put = ledger.fills("supertrend")
    assert (call.side, sold.side, put.side) == ("buy", "sell", "buy")           # exit first, then the entry
    assert call.symbol.startswith("C-BTC") and sold.symbol == call.symbol and sold.contracts == call.contracts
    assert put.symbol.startswith("P-BTC") and (sold.ts, put.ts) == (NOW + 3600, NOW + 3600)
    assert list(ledger.positions("supertrend")) == [put.symbol]


def test_the_flip_exit_runs_even_when_the_entry_is_blocked(env):
    ledger, _, tmp = env
    run(env, chain())
    (tmp / "HALT").touch()
    run(env, chain(), bars=REVERSAL, now=NOW + 3600)
    assert sides(ledger) == ["buy", "sell"]


def test_a_stopped_out_trade_is_not_rebought_until_the_next_flip(env):
    ledger, _, _ = env
    tickers = chain()
    run(env, tickers)
    symbol = ledger.fills("supertrend")[0].symbol
    run(env, requote(tickers, symbol, 0.4), now=NOW + 60)   # stop out; the flip is one minute old, a live signal
    run(env, tickers, now=NOW + 120)
    assert sides(ledger) == ["buy", "sell"]
    run(env, tickers, bars=REVERSAL, now=NOW + 3600)
    assert sides(ledger) == ["buy", "sell", "buy"]


def test_an_exit_needs_only_the_bid(env):
    ledger, _, _ = env
    tickers = chain()
    entry = hold(ledger, tickers)
    later = copy.deepcopy(tickers)
    quotes = by(later, entry.symbol)["quotes"]
    quotes.update(best_bid=str(entry.price * 0.4), best_ask=None, ask_size=None)   # -60%, and the ask is pulled
    position = ledger.positions("supertrend")
    assert harness.unrealized(position, {t["symbol"]: t for t in later}) == pytest.approx(
        (entry.price * 0.4 - entry.price) * 10 * CV)                               # marked at the bid, not at zero
    run(env, later, bars=None, now=NOW + 3600)
    assert sides(ledger) == ["buy", "sell"] and ledger.fills("supertrend")[-1].price == pytest.approx(entry.price * 0.4)


@pytest.mark.parametrize("status", [{"trading_status": "disrupted_post_only"}, {"state": "expired"}, None])
def test_no_paper_sell_on_a_contract_the_venue_will_not_let_a_taker_trade(env, status):
    ledger, _, _ = env
    tickers = chain()
    entry = hold(ledger, tickers)
    crashed = requote(tickers, entry.symbol, 0.4)                                  # the stop-loss is due
    catalogue = products(tickers)
    if status is None:
        del catalogue[entry.symbol]                                                # unknown to the catalogue
    else:
        catalogue[entry.symbol] = {**catalogue[entry.symbol], **status}
    run(env, crashed, bars=None, now=NOW + 60, catalogue=catalogue)
    assert sides(ledger) == ["buy"]
    run(env, crashed, bars=None, now=NOW + 120)                                    # operational again
    assert sides(ledger) == ["buy", "sell"]


# --- risk gates -------------------------------------------------------------------------------

@pytest.mark.parametrize("halt", ["HALT", "HALT_paper"])   # the global stop, and this mode's own
def test_halt_files_block_entries_but_not_exits(env, halt):
    ledger, _, tmp = env
    tickers = chain()
    run(env, tickers)
    (tmp / halt).touch()
    run(env, requote(tickers, ledger.fills("supertrend")[0].symbol, 0.4), now=NOW + 60)
    assert sides(ledger) == ["buy", "sell"]                 # the exit went through
    run(env, tickers, bars=REVERSAL, now=NOW + 3600)
    assert sides(ledger) == ["buy", "sell"]                 # the same new flip that re-enters above is refused
    assert harness.risk_block("supertrend", CFG, ledger, 1000.0, NOW) == "HALT file present"


def test_a_live_halt_does_not_freeze_paper(env):
    ledger, _, tmp = env
    (tmp / "HALT_live").touch()
    assert harness.risk_block("supertrend", CFG, ledger, 1000.0, NOW, "live") == "HALT file present"
    assert harness.risk_block("supertrend", CFG, ledger, 1000.0, NOW, "paper") is None
    run(env, chain())
    assert sides(ledger) == ["buy"]


@pytest.mark.parametrize("snap_age,quote_age", [(600, 0), (0, 3600), (0, None)])
def test_stale_data_does_nothing(env, snap_age, quote_age):
    ledger, brokers, _ = env
    tickers = chain()
    entry = hold(ledger, tickers, ts=NOW - 3600)
    crashed = requote(tickers, entry.symbol, 0.4)           # a stop-loss and a fresh flip are both waiting
    if quote_age is None:                                   # the feed carries no timestamps at all
        snap = {"ts": NOW, "tickers": [{k: v for k, v in t.items() if k != "timestamp"} for t in crashed]}
        harness.cycle(CFG, snap, products(tickers), {"BTC": UP}, brokers, ledger, NOW)
    else:                                                   # an old file, or a frozen feed inside a fresh file
        run(env, crashed, snap_ts=NOW - snap_age, quote_ts=NOW - quote_age)
    assert sides(ledger) == ["buy"]
    run(env, crashed)
    assert sides(ledger) == ["buy", "sell", "buy"]          # the same inputs, fresh: it exits and re-enters


@pytest.mark.parametrize("age_s,contracts,exit_price", [
    (7_200, 100, 400.0),     # -$60 earlier today: daily loss stop (5% of 1000)
    (90_000, 250, 1.0),      # -$250 yesterday: nothing lost today, but 25% under the high-water mark
])
def test_loss_limits_block_an_otherwise_valid_entry(env, age_s, contracts, exit_price):
    ledger, _, _ = env
    sym = "C-BTC-50000-111226"
    ledger.record(brk.Fill(NOW - age_s, "supertrend", sym, "buy", contracts, 1000.0, 0.0, CV, "paper"))
    ledger.record(brk.Fill(NOW - age_s + 1, "supertrend", sym, "sell", contracts, exit_price, 0.0, CV, "paper"))
    run(env, chain())   # identical inputs to the entry test, which does buy
    assert sides(ledger) == ["buy", "sell"]


def test_drawdown_is_measured_from_the_high_water_mark_not_from_starting_capital(env):
    ledger, _, _ = env
    sym = "C-BTC-50000-111226"
    for ts, side, price in ((9, "buy", 1000.0), (8, "sell", 6000.0), (3, "buy", 6000.0), (2, "sell", 0.0)):
        ledger.record(brk.Fill(NOW - ts * 86400, "supertrend", sym, side, 100, price, 0.0, CV, "paper"))
    equity = CFG["capital_usd"] + ledger.realized_pnl("supertrend")
    assert equity == pytest.approx(900.0)                   # +500 took it to 1500, then -600: 40% off the peak
    assert harness.risk_block("supertrend", CFG, ledger, equity, NOW).startswith("drawdown halt")
    assert harness.risk_block("supertrend", CFG, ledger, 1250.0, NOW) is None    # 17% off the peak
    assert harness.risk_block("supertrend", CFG, ledger, 1200.0, NOW).startswith("drawdown halt")  # exactly 20%


def test_the_high_water_mark_survives_a_restart(tmp_path):
    path = str(tmp_path / "ledger.sqlite")
    ledger = brk.Ledger(path)
    assert harness.risk_block("supertrend", CFG, ledger, 1500.0, NOW) is None    # an unrealized peak: not in any fill
    assert harness.risk_block("null", CFG, ledger, 1010.0, NOW) is None          # each book has its own mark
    with open(path + ".hwm.json") as f:
        assert json.load(f) == {"supertrend": 1500.0, "null": 1010.0}
    assert sorted(os.listdir(tmp_path)) == ["ledger.sqlite", "ledger.sqlite.hwm.json"]   # no half-written leftovers
    reopened = brk.Ledger(path)                                                  # a new process
    assert harness.risk_block("supertrend", CFG, reopened, 1190.0, NOW).startswith("drawdown halt")
    assert harness.risk_block("supertrend", CFG, reopened, 1210.0, NOW) is None
    assert harness.risk_block("null", CFG, reopened, 1010.0, NOW) is None
    # no file to keep: no crash, and a 10% intraday loss is the daily stop
    assert harness.risk_block("x", CFG, brk.Ledger(":memory:"), 900.0, NOW).startswith("daily loss stop")


# --- settlement -------------------------------------------------------------------------------

EXPIRED = "C-BTC-49000-071226"
AFTER = int(datetime(2026, 12, 7, 12, 5, tzinfo=timezone.utc).timestamp())   # five minutes after it expired


def venue_says(monkeypatch, settlement_price: object) -> list[str]:
    """The public product endpoint answers with this settlement_price (or raises it); returns the paths asked for."""
    asked: list[str] = []

    def fetch(path: str, tries: int = 3) -> dict:
        asked.append(path)
        if isinstance(settlement_price, Exception):
            raise settlement_price
        return {"symbol": path.rsplit("/", 1)[-1], "state": "expired", "settlement_price": settlement_price}

    monkeypatch.setattr(delta_data, "fetch", fetch)
    return asked


@pytest.mark.parametrize("symbol,published,index", [
    (EXPIRED, "937.5", 49_937.5),               # in the money: the venue's 30-minute average, not the last spot
    (EXPIRED, "0", None),                       # worthless
    ("P-BTC-51000-071226", "1062.5", 49_937.5),
])
def test_expired_position_is_settled_at_the_venues_published_price(env, monkeypatch, symbol, published, index):
    ledger, _, _ = env
    ledger.record(brk.Fill(NOW, "supertrend", symbol, "buy", 10, 800.0, 0.0, CV, "paper"))
    asked = venue_says(monkeypatch, published)
    run(env, chain(), bars=None, now=AFTER)      # the snapshot's spot is 50,000: intrinsic there would be 1,000
    last = ledger.fills("supertrend")[-1]
    assert last.side == "settle" and last.price == pytest.approx(float(published), abs=1e-9)
    assert last.fee == pytest.approx(brk.fee_usd(index * 10 * CV, float(published) * 10 * CV) if index else 0.0)
    assert ledger.positions("supertrend") == {} and asked == [f"/v2/products/{symbol}"]


@pytest.mark.parametrize("answer", [None, RuntimeError("venue down"), "-5", "nan"])
def test_nothing_is_settled_until_the_venue_publishes_and_it_says_so_once_an_hour(env, monkeypatch, caplog, answer):
    ledger, _, _ = env
    ledger.record(brk.Fill(NOW, "supertrend", EXPIRED, "buy", 10, 800.0, 0.0, CV, "paper"))
    asked = venue_says(monkeypatch, answer)
    with caplog.at_level(logging.WARNING):
        for minute in range(60):
            run(env, chain(), bars=None, now=AFTER + 60 * minute)
        waiting = [r for r in caplog.records if EXPIRED in r.getMessage()]
        assert sides(ledger) == ["buy"] and len(asked) == 60 and len(waiting) == 1   # asked every cycle, said once
        run(env, chain(), bars=None, now=AFTER + 3600)
        assert len([r for r in caplog.records if EXPIRED in r.getMessage()]) == 2
    venue_says(monkeypatch, "937.5")
    run(env, chain(), bars=None, now=AFTER + 3660)
    assert sides(ledger) == ["buy", "settle"] and ledger.fills("supertrend")[-1].price == pytest.approx(937.5)


def test_settlement_does_not_wait_for_fresh_quotes(env, monkeypatch):
    ledger, _, _ = env
    ledger.record(brk.Fill(NOW, "supertrend", EXPIRED, "buy", 10, 800.0, 0.0, CV, "paper"))
    venue_says(monkeypatch, "937.5")
    run(env, chain(), bars=None, now=AFTER, snap_ts=AFTER - 7200, quote_ts=AFTER - 7200)   # the recorder is down
    assert sides(ledger) == ["buy", "settle"]


# --- one failure must not stop the rest -------------------------------------------------------

def test_exits_still_run_when_an_entry_path_meets_a_malformed_ticker(env):
    ledger, books, _ = env
    books["null"] = brk.PaperBroker(ledger)
    tickers = chain()
    held = hold(ledger, tickers, "P-BTC-49000-111226", book="null")   # the second book holds a put...
    odd = dict(by(tickers, "C-BTC-51000-111226"), symbol="C-BTC-51500-111226", spot_price=None)
    run(env, requote(tickers, held.symbol, 0.3) + [odd], cfg=TWO_BOOKS)   # ...now at -70%, with one odd row in the chain
    assert sides(ledger, "null") == ["buy", "sell"]                   # its stop-loss ran
    assert sides(ledger, "supertrend") == ["buy"]                     # and the odd row cost the first book nothing


def test_exits_still_run_when_an_entry_path_raises(env, monkeypatch, caplog):
    ledger, books, _ = env
    books["null"] = brk.PaperBroker(ledger)
    tickers = chain()
    mine, theirs = hold(ledger, tickers, ts=NOW - 3600), hold(ledger, tickers, "P-BTC-49000-111226", book="null")

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("entry path blew up")

    monkeypatch.setattr(strategy, "select_contract", boom)
    with caplog.at_level(logging.ERROR):
        run(env, requote(tickers, theirs.symbol, 0.3), cfg=TWO_BOOKS)   # must not raise
    assert "entry path blew up" in caplog.text
    assert sides(ledger, "supertrend") == ["buy", "sell"]             # the first book's own flip exit ran first
    assert sides(ledger, "null") == ["buy", "sell"]                   # and the second book was still managed
    assert mine.symbol != theirs.symbol


def test_one_position_that_cannot_be_managed_does_not_stop_the_next(env, monkeypatch):
    ledger, _, _ = env
    tickers = chain()
    ledger.record(brk.Fill(NOW, "supertrend", EXPIRED, "buy", 10, 800.0, 0.0, CV, "paper"))
    entry = hold(ledger, tickers)
    broken = dict(by(tickers, entry.symbol), quotes="not a dict")
    venue_says(monkeypatch, RuntimeError("venue down"))
    run(env, [broken if t["symbol"] == entry.symbol else t for t in tickers], bars=None, now=AFTER)   # must not raise
    assert sides(ledger) == ["buy", "buy"]
    run(env, requote(tickers, entry.symbol, 0.4), bars=None, now=AFTER + 60)
    assert sides(ledger) == ["buy", "buy", "sell"]                    # the settlement lookup failing blocks no exit


def live_cycle(ledger, client, tickers, now, bars=UP) -> None:
    harness.cycle(CFG, {"ts": now, "tickers": stamp(tickers, now)}, products(tickers), {"BTC": bars},
                  {"supertrend": brk.LiveBroker(ledger, client)}, ledger, now)


def test_unknown_order_outcome_halts_live_entries_while_exits_keep_running(tmp_path, monkeypatch):
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    ledger = brk.Ledger(str(tmp_path / "ledger_live.sqlite"))
    tickers = [dict(t, product_id=1000 + i) for i, t in enumerate(chain())]
    client, venue = client_with(TIMED_OUT, *[VENUE_DOWN] * delta_client.GET_TRIES)   # the POST and every lookup fail
    live_cycle(ledger, client, tickers, NOW)                                   # must not raise
    assert ledger.fills() == [] and [r.method for r in venue.sent] == ["POST", "GET", "GET", "GET"]
    assert os.path.exists(harness.halt_file("live"))
    assert not os.path.exists(harness.HALT_FILE) and not os.path.exists(harness.halt_file("paper"))   # paper is not frozen
    # the loop keeps running: a position the ledger knows is still exited, and nothing new is bought
    entry = hold(ledger, tickers, ts=NOW - 3600, mode="live")

    def fills(request):
        body = json.loads(request.body)
        return ok(order(body["client_order_id"], body["size"], 0, "closed"))

    client, venue = client_with(fills, fills)
    live_cycle(ledger, client, requote(tickers, entry.symbol, 0.4), NOW + 60)
    assert [f.side for f in ledger.fills()] == ["buy", "sell"]
    assert [json.loads(r.body)["side"] for r in venue.sent] == ["sell"]


def test_a_live_rejection_skips_that_entry_and_neither_ends_the_loop_nor_halts(tmp_path, monkeypatch):
    monkeypatch.setenv("DELTA_ENV", "demo")
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    tickers = [dict(t, product_id=1000 + i) for i, t in enumerate(chain())]
    os.makedirs(tmp_path / "snapshots")
    os.makedirs(tmp_path / "products")
    with gzip.open(tmp_path / "snapshots" / f"{NOW}.jsonl.gz", "wt") as f:
        f.write(json.dumps({"ts": NOW, "tickers": tickers}) + "\n")
    (tmp_path / "products" / "2099-01-01.json").write_text(
        json.dumps([{"symbol": s, **p} for s, p in products(tickers).items()]))
    (tmp_path / "config.json").write_text(json.dumps({**CFG, "live_strategy": "supertrend"}))
    rejection = (400, {"success": False, "error": {"code": "insufficient_margin"}})   # nothing was placed
    client, venue = client_with(ok([{"asset_symbol": "USD"}]), ok([]))
    monkeypatch.setattr(harness.DeltaClient, "from_env", classmethod(lambda cls, env: client))
    monkeypatch.setattr(harness, "closed_bars", lambda perp, asof, cfg: UP)
    monkeypatch.setattr(harness.time, "time", lambda: NOW)
    monkeypatch.setattr(sys, "argv", ["harness.py", "--live", "--once", "--config", str(tmp_path / "config.json")])
    harness.main()                                                             # one-shot live: exits only, nothing placed
    assert [(r.method, r.path_url) for r in venue.sent] == [("GET", "/v2/wallet/balances"), ("GET", "/v2/positions/margined")]
    assert not os.path.exists(harness.HALT_FILE) and not os.path.exists(harness.halt_file("live"))
    ledger = brk.Ledger(str(tmp_path / "ledger_live.sqlite"))
    assert ledger.fills() == []
    client, venue = client_with(rejection)                                     # the loop itself, rejection path
    live_cycle(ledger, client, tickers, NOW)                                   # must not raise
    assert [r.method for r in venue.sent] == ["POST"]
    assert not os.path.exists(harness.halt_file("live")) and ledger.fills() == []


def test_live_main_survives_a_cycle_that_raises(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("DELTA_ENV", "demo")
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    client, _ = client_with(ok([{"asset_symbol": "USD"}]), ok([]))
    monkeypatch.setattr(harness.DeltaClient, "from_env", classmethod(lambda cls, env: client))

    def broken(n: int = 1) -> list[dict]:
        raise OSError("snapshot folder unreadable")

    monkeypatch.setattr(delta_data, "read_snapshots", broken)
    (tmp_path / "config.json").write_text(json.dumps({**CFG, "live_strategy": "supertrend"}))
    monkeypatch.setattr(sys, "argv", ["harness.py", "--live", "--once", "--config", str(tmp_path / "config.json")])
    with caplog.at_level(logging.ERROR):
        harness.main()   # the old loop wrote HALT and re-raised here, leaving open positions unmanaged
    assert "cycle failed" in caplog.text
    assert not os.path.exists(harness.HALT_FILE) and not os.path.exists(harness.halt_file("live"))


# --- the control book -------------------------------------------------------------------------

def coin_seed(direction: int, bar_end: int = NOW) -> str:
    return next(s for s in map(str, range(1000)) if strategy.coin(f"{s}:BTC:{bar_end}", 1.0) == direction)


def test_the_control_trades_the_same_bars_and_differs_only_in_direction(env):
    ledger, books, _ = env
    books["null"] = brk.PaperBroker(ledger)
    cfg = {**TWO_BOOKS, "strategies": {**TWO_BOOKS["strategies"], "null": {"kind": "coin", "seed": coin_seed(-1)}}}
    tickers = chain()
    run(env, tickers, bars=FLAT, cfg=cfg)                    # no flip: the control does not trade on its own
    run(env, tickers, bars=candles(DIP, NOW), cfg=cfg)       # mid-trend: neither does
    assert ledger.fills() == []
    run(env, chain(spread=0.20), cfg=cfg)                    # a flip with every spread over the cap: the same gate stops both
    assert ledger.fills() == []
    run(env, tickers, cfg=cfg)                               # the flip up at NOW: the coin says down
    (call,), (put,) = ledger.fills("supertrend"), ledger.fills("null")
    assert call.symbol.startswith("C-BTC") and put.symbol.startswith("P-BTC") and call.ts == put.ts == NOW
    for fill, direction in ((call, 1), (put, -1)):           # the same selector and the same sizing rule for both
        t = strategy.select_contract(tickers, "BTC", direction, NOW, CFG["contract"], products(tickers), NOW)[0]
        assert fill.symbol == t["symbol"] and fill.price == float(t["quotes"]["best_ask"])
        unit = fill.price * CV + brk.fee_usd(SPOT * CV, fill.price * CV)
        assert fill.contracts == int(20.0 // unit)
    run(env, tickers, bars=REVERSAL[:-1], now=NOW + 3300, cfg=cfg)
    run(env, tickers, bars=REVERSAL, now=NOW + 3600, cfg=cfg)   # the next flip: both exit on it and both re-enter
    timeline = [(NOW, "buy"), (NOW + 3600, "sell"), (NOW + 3600, "buy")]
    assert [(f.ts, f.side) for f in ledger.fills("supertrend")] == timeline
    assert [(f.ts, f.side) for f in ledger.fills("null")] == timeline
    assert ledger.fills("supertrend")[-1].symbol.startswith("P-BTC")
    again = "C" if strategy.coin(f"{cfg['strategies']['null']['seed']}:BTC:{NOW + 3600}", 1.0) > 0 else "P"
    assert ledger.fills("null")[-1].symbol.startswith(again)


def test_when_the_coin_agrees_the_two_books_are_identical(env):
    ledger, books, _ = env
    books["null"] = brk.PaperBroker(ledger)
    cfg = {**TWO_BOOKS, "strategies": {**TWO_BOOKS["strategies"], "null": {"kind": "coin", "seed": coin_seed(1)}}}
    run(env, chain(), cfg=cfg)
    run(env, chain(), bars=REVERSAL[:-1], now=NOW + 3300, cfg=cfg)
    (a,), (b,) = ledger.fills("supertrend"), ledger.fills("null")
    assert dataclasses.replace(b, strategy="supertrend") == a


def test_an_unknown_strategy_kind_never_trades(env, caplog):
    ledger, _, _ = env
    with caplog.at_level(logging.ERROR):
        run(env, chain(), cfg={**CFG, "strategies": {"supertrend": {"kind": "supertrnd"}}})
    assert ledger.fills() == [] and "unknown strategy kind" in caplog.text


# --- candles ----------------------------------------------------------------------------------

def test_closed_bars_asks_once_per_new_bar_and_drops_the_forming_one(monkeypatch):
    asked: list[str] = []
    history = candles([100.0 + i for i in range(40)], NOW + 5 * BAR)   # what the venue has: bars closing up to NOW + 1500

    def fetch(path: str, tries: int = 3) -> list[dict]:
        asked.append(path)
        query = dict(part.split("=") for part in path.split("?")[1].split("&"))
        return [c for c in reversed(history) if int(query["start"]) <= c["time"] <= int(query["end"])]  # newest first

    monkeypatch.setattr(delta_data, "fetch", fetch)
    bars = harness.closed_bars("BTCUSD", NOW + 10, CFG)
    assert asked == [f"/v2/history/candles?resolution=5m&symbol=BTCUSD&start={NOW - 14 * BAR}&end={NOW}"]
    assert [c["time"] for c in bars] == list(range(NOW - 14 * BAR, NOW, BAR))   # oldest first, warm-up plus two
    assert bars[-1]["time"] + BAR == NOW                                        # the bar forming at NOW + 10 is not in it
    assert harness.closed_bars("BTCUSD", NOW + 299, CFG) is bars and len(asked) == 1   # same bar: the cached answer
    assert harness.closed_bars("ETHUSD", NOW + 299, CFG) == bars and len(asked) == 2   # one request per underlying
    assert harness.closed_bars("BTCUSD", NOW + 300, CFG)[-1]["time"] == NOW and len(asked) == 3   # a new bar has closed


def test_closed_bars_maps_hourly_bar_minutes_to_h_resolution(monkeypatch):
    asked: list[str] = []
    bar_1h = 3600
    t0 = NOW - (NOW % bar_1h)
    history = _ohlc_bars([(100.5 + i, 99.5 + i, 100.0 + i) for i in range(20)], end=t0 + 2 * bar_1h)

    def fetch(path: str, tries: int = 3) -> list[dict]:
        asked.append(path)
        query = dict(part.split("=") for part in path.split("?")[1].split("&"))
        return [c for c in reversed(history) if int(query["start"]) <= c["time"] <= int(query["end"])]

    monkeypatch.setattr(delta_data, "fetch", fetch)
    cfg_1h = {**CFG, "bar_minutes": 60, "warmup_bars": 12}
    bars = harness.closed_bars("BTCUSD", t0 + 10, cfg_1h)
    assert asked == [f"/v2/history/candles?resolution=1h&symbol=BTCUSD&start={t0 - 14 * bar_1h}&end={t0}"]
    assert [c["time"] for c in bars] == list(range(t0 - 14 * bar_1h, t0, bar_1h))
    assert bars[-1]["time"] + bar_1h == t0


def test_closed_bars_refuses_a_short_or_lagging_history(monkeypatch):
    history = candles([100.0] * 40, NOW)
    monkeypatch.setattr(delta_data, "fetch", lambda path, tries=3: history[-5:])
    with pytest.raises(RuntimeError, match="5 closed candles"):
        harness.closed_bars("BTCUSD", NOW + 10, CFG)                 # too few for a start-independent SuperTrend
    monkeypatch.setattr(delta_data, "fetch", lambda path, tries=3: history[:-1])
    with pytest.raises(RuntimeError, match="the newest closing at"):
        harness.closed_bars("BTCUSD", NOW + 10, CFG)                 # the venue has not published the last bar yet
    monkeypatch.setattr(delta_data, "fetch", lambda path, tries=3: history)
    assert len(harness.closed_bars("BTCUSD", NOW + 10, CFG)) == 40   # nothing bad was cached: it asks again


def test_cycle_ignores_bars_that_closed_after_the_quotes(env):
    ledger, _, _ = env
    assert harness.quote_time({"ts": NOW + 9, "tickers": stamp(chain(), NOW - 1)}, NOW + 9) == NOW - 1
    assert harness.quote_time({"ts": NOW - 5, "tickers": stamp(chain(), NOW + 2)}, NOW + 9) == NOW - 5
    assert harness.quote_time({"ts": NOW + 9, "tickers": []}, NOW + 9) == 0
    assert harness.signals(CFG, {"BTC": UP}, NOW) == {"BTC": (NOW, 1)}
    assert harness.signals(CFG, {"BTC": UP}, NOW - 1) == {"BTC": (NOW - 5 * BAR, -1)}   # the flip bar had not closed
    assert harness.signals(CFG, {"BTC": FLAT, "ETH": [{"time": NOW}]}, NOW) == {}       # bad candles: no signal, no crash


# --- the report -------------------------------------------------------------------------------

def trade(ledger, book: str, ts: int, ret: float, symbol: str = "C-BTC-1000-111226", close: bool = True) -> None:
    ledger.record(brk.Fill(ts, book, symbol, "buy", 1, 100.0, 0.0, 1.0, "paper"))
    if close:
        ledger.record(brk.Fill(ts + 60, book, symbol, "sell", 1, 100.0 * (1 + ret), 0.0, 1.0, "paper"))


def verdict(ledger, caplog, cfg=TWO_BOOKS) -> str:
    caplog.clear()
    with caplog.at_level(logging.INFO):
        harness.report(cfg, ledger)
    (line,) = [r.getMessage() for r in caplog.records if " vs " in r.getMessage()]
    return line


def test_round_trips_match_cash_flows():
    f = [
        brk.Fill(1, "s", "A", "buy", 10, 100.0, 0.5, CV, "paper"),
        brk.Fill(2, "s", "A", "sell", 4, 150.0, 0.2, CV, "paper"),
        brk.Fill(3, "s", "B", "buy", 5, 10.0, 0.1, CV, "paper"),    # still open: not a round trip
        brk.Fill(4, "s", "A", "sell", 6, 50.0, 0.1, CV, "paper"),
    ]
    ((pnl, premium, entry_ts, symbol),) = harness.round_trips(f)
    assert premium == pytest.approx(1.0) and (entry_ts, symbol) == (1, "A")
    assert pnl == pytest.approx(-1.0 - 0.5 + 0.6 - 0.2 + 0.3 - 0.1)


def test_btc_and_eth_bought_on_the_same_signal_are_one_observation():
    trips = [
        (10.0, 100.0, 1000, "C-BTC-1-111226"), (30.0, 100.0, 1060, "C-ETH-1-111226"),   # one flip, two calls: one bet
        (-50.0, 100.0, 5000, "C-BTC-1-111226"), (20.0, 100.0, 5000, "P-ETH-1-111226"),  # same bar, opposite sides (coin-flip control): still one bar observation
        (40.0, 100.0, 9000, "P-BTC-1-111226"),
        (60.0, 100.0, 9601, "P-BTC-1-111226"),                                          # a later signal
    ]
    assert harness.observations(trips, {}, 600) == pytest.approx([0.2, -0.15, 0.4, 0.6])
    still_open = {"P-ETH-2-111226": brk.Position("P-ETH-2-111226", 1, 5.0, 9100, 1.0)}  # the 9000 signal's other leg
    assert harness.observations(trips, still_open, 600)[2:] == [None, pytest.approx(0.6)]
    assert harness.observations(list(reversed(trips)), {}, 600) == pytest.approx([0.2, -0.15, 0.4, 0.6])
    # a distinct same-side signal a bar later is a separate observation, not merged by a time window
    later = [(10.0, 100.0, 1000, "C-BTC-1-111226"), (30.0, 100.0, 1600, "C-BTC-1-111226")]
    assert harness.observations(later, {}, 600) == pytest.approx([0.1, 0.3])


def test_report_is_not_a_test_until_both_books_reach_the_horizon(caplog):
    ledger = brk.Ledger(":memory:")
    cfg = {**TWO_BOOKS, "pass_observations": 100}
    for i in range(150):
        trade(ledger, "supertrend", NOW + 3600 * i, 0.5 if i % 2 else 0.3)   # a huge apparent edge...
    for i in range(5):
        trade(ledger, "null", NOW + 3600 * i, 0.1 if i % 2 else -0.1)        # ...against five control trades
    line = verdict(ledger, caplog, cfg)
    assert "NOT A TEST" in line and "100 and 5 of the 100" in line
    assert "PASS" not in caplog.text and "FAIL" not in caplog.text
    for i in range(5, 100):
        trade(ledger, "null", NOW + 3600 * i, 0.1 if i % 2 else -0.1)
    assert "NOT A TEST" in verdict(ledger, caplog, cfg) and "PASS" not in caplog.text   # 100 each, none after them yet
    trade(ledger, "null", NOW + 3600 * 100, 0.0, close=False)                # the 101st begins: the first 100 are final
    assert verdict(ledger, caplog, cfg).endswith("-> PASS")


@pytest.mark.parametrize("edge,expected", [(0.4, "PASS"), (0.0, "FAIL"), (-0.4, "FAIL")])
def test_the_verdict_reads_only_the_first_n_observations_so_more_looks_cannot_move_it(caplog, edge, expected):
    ledger = brk.Ledger(":memory:")
    for i in range(11):                                                      # the horizon is 10 observations each
        trade(ledger, "supertrend", NOW + 3600 * i, edge + (0.1 if i % 2 else -0.1))
        trade(ledger, "null", NOW + 3600 * i, 0.1 if i % 2 else -0.1)
    first = verdict(ledger, caplog)
    assert first.endswith("-> " + expected) and "first 10 observations" in first
    later = -0.9 if edge > 0 else 0.9
    for i in range(11, 60):                                                  # later results point the other way
        trade(ledger, "supertrend", NOW + 3600 * i, later)
        trade(ledger, "null", NOW + 3600 * i, -later)
        if i % 7 == 0:
            assert verdict(ledger, caplog) == first                          # every extra look says the same thing
    assert verdict(ledger, caplog) == first


def test_an_open_trade_inside_the_horizon_holds_the_verdict_back(caplog):
    ledger = brk.Ledger(":memory:")
    for i in range(12):
        trade(ledger, "null", NOW + 3600 * i, 0.1 if i % 2 else -0.1)
        trade(ledger, "supertrend", NOW + 3600 * i, 0.5, symbol=f"C-BTC-{1000 + i}-111226", close=i != 4)
    assert "NOT A TEST" in verdict(ledger, caplog) and "9 and 10 of the 10" in verdict(ledger, caplog)
    ledger.record(brk.Fill(NOW + 99 * 3600, "supertrend", "C-BTC-1004-111226", "sell", 1, 10.0, 0.0, 1.0, "paper"))
    assert verdict(ledger, caplog).endswith("-> PASS")                       # the fifth observation closed at -90%


def test_a_pair_on_one_signal_counts_once_towards_the_horizon(caplog):
    ledger = brk.Ledger(":memory:")
    for i in range(11):
        for book, edge in (("supertrend", 0.4), ("null", 0.0)):
            trade(ledger, book, NOW + 3600 * i, edge + 0.1)                          # BTC and ETH flip together...
            trade(ledger, book, NOW + 3600 * i + 61, edge - 0.1, symbol="C-ETH-100-111226")   # ...every time
    line = verdict(ledger, caplog)
    assert line.endswith("-> PASS") and "first 10 observations" in line     # 22 trades a book are 11 observations
    cfg = {**TWO_BOOKS, "pass_observations": 11}
    assert "NOT A TEST" in verdict(ledger, caplog, cfg)


def t_cdf(x: float, df: float, steps: int = 20_000) -> float:
    """Student-t CDF by Simpson's rule on its density: an independent check on the quantile series."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    h = x / steps
    area = sum((4 if i % 2 else 2) * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(1, steps))
    return 0.5 + c * h / 3 * (1 + (1 + x * x / df) ** (-(df + 1) / 2) + area)


@pytest.mark.parametrize("df,tolerance", [(4, 2e-4), (10, 1e-5), (30, 1e-6), (99, 1e-7), (150.5, 1e-7), (198, 1e-7)])
def test_t_quantile_is_the_students_t_quantile(df, tolerance):
    assert abs(t_cdf(harness.t_quantile(0.975, df), df) - 0.975) < tolerance
    assert harness.t_quantile(0.975, df) > 1.959964                          # always wider than the normal


def test_welch_lower_bound_by_hand():
    a = b = [0.0, 1.0] * 50                       # variance 25/99 each, so se = sqrt(2 * 25/99 / 100); df = 198
    diff, low = harness.welch_lower(a, b)
    assert diff == 0 and low == pytest.approx(-1.97202 * math.sqrt(50 / 9900), rel=1e-5)
    assert harness.welch_lower([0.3] * 5, [0.1] * 5) == (pytest.approx(0.2), pytest.approx(0.2))   # no spread at all


def test_the_shipped_config_is_rung2_1h_coil_supertrend_btcusd_ethusd():
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")) as f:
        cfg = json.load(f)
    assert cfg["bar_minutes"] == 60 and cfg["supertrend"] == {"period": 10, "multiplier": 3.0}
    assert cfg["strategies"] == {"supertrend": {"kind": "supertrend"}, "null": {"kind": "coin", "seed": "ovaiq-null-1"}}
    assert cfg["live_strategy"] == "supertrend" and cfg["exits"]["take_profit"] is None
    assert cfg["warmup_bars"] >= 720 and cfg["max_signal_age_min"] == 15 and cfg["pass_observations"] == 100
    assert cfg["underlyings"] == {"BTC": "BTCUSD", "ETH": "ETHUSD"}
    assert cfg["coil"] == {"rv_short_bars": 24, "rv_long_bars": 168, "rv_ratio_max": 1.05}
    assert cfg["contract"]["dte_min"] == 7.0 and cfg["contract"]["dte_max"] == 16.0
    assert cfg["contract"]["max_iv_rv_ratio"] == 1.25 and cfg["contract"]["iv_floor_exempt"] == 0.45
    assert cfg["exits"]["flat_bars"] == 24


# --- re-review fixes (2026-12-06, second pass) -------------------------------------------------

def test_a_flip_exit_waits_out_a_post_only_auction_then_sells(env):
    ledger, brokers, _ = env
    tickers = chain()
    entry = hold(ledger, tickers, ts=NOW - 3600)
    snap = {"ts": NOW, "tickers": stamp(tickers, NOW)}
    auction = products(tickers, trading_status="disrupted_post_only")
    harness.cycle(CFG, snap, auction, {"BTC": UP}, brokers, ledger, NOW)      # a flip exit is due
    assert sides(ledger) == ["buy"]                                            # nothing is sold into an auction
    run(env, tickers)                                                          # operational again: same flip exits
    assert sides(ledger) == ["buy", "sell", "buy"]


def test_a_held_option_with_a_stale_quote_is_not_sold_at_it(env):
    ledger, brokers, _ = env
    tickers = chain()
    entry = hold(ledger, tickers, ts=NOW - 3600)
    stale = [dict(t, timestamp=(NOW - 3600) * 1_000_000 if t["symbol"] == entry.symbol else NOW * 1_000_000)
             for t in requote(tickers, entry.symbol, 0.4)]                    # a stop-loss on an hour-old bid
    harness.cycle(CFG, {"ts": NOW, "tickers": stale}, products(tickers), {"BTC": UP}, brokers, ledger, NOW)
    assert sides(ledger) == ["buy"]                                            # no fill at a price nobody offered
    run(env, requote(tickers, entry.symbol, 0.4))                              # fresh bid: the stop sells, then the flip re-enters
    assert sides(ledger) == ["buy", "sell", "buy"]


def test_the_daily_loss_stop_marks_open_positions_and_the_day_s_opening_equity(env):
    ledger, _, _ = env
    sym = "C-BTC-50000-111226"
    for ts, price in ((NOW - 2 * 86400, 1000.0), (NOW - 2 * 86400 + 1, 2000.0)):   # +$100 yesterday
        ledger.record(brk.Fill(ts, "supertrend", sym, "buy" if price < 1500 else "sell",
                               100, price, 0.0, CV, "paper"))
    for ts, price in ((NOW - 7200, 1000.0), (NOW - 7199, 600.0)):                  # -$40 today
        ledger.record(brk.Fill(ts, "supertrend", sym, "buy" if price > 900 else "sell",
                               100, price, 0.0, CV, "paper"))
    # the day opened at 1100; 1060 marked (a -$20 open position) is -3.6%, fine; 1040 is -5.5%: stopped
    assert harness.risk_block("supertrend", CFG, ledger, 1060.0, NOW) is None
    assert harness.risk_block("supertrend", CFG, ledger, 1040.0, NOW).startswith("daily loss stop")


def test_the_daily_loss_stop_uses_overnight_unrealized_day_open_baseline(env):
    ledger, _, _ = env
    sym = "C-BTC-50000-111226"
    day_start = NOW - NOW % 86400
    # Open a position yesterday; by today's UTC open it carries +$200 unrealized (equity = 1200)
    ledger.record(brk.Fill(day_start - 3600, "supertrend", sym, "buy", 100, 1000.0, 0.0, CV, "paper"))
    assert harness.risk_block("supertrend", CFG, ledger, 1200.0, day_start + 60) is None
    assert ledger.day_open("supertrend", day_start) == pytest.approx(1200.0)
    # Dropping to 1130 (-5.8% from 1200 day open, even though still +13% vs initial capital) triggers daily loss stop
    assert harness.risk_block("supertrend", CFG, ledger, 1130.0, day_start + 120).startswith("daily loss stop")


def test_the_books_share_one_displayed_ask_size_in_a_cycle(env):
    ledger, brokers, _ = env
    brokers["null"] = brk.PaperBroker(ledger)
    cfg = {**TWO_BOOKS, "strategies": {**TWO_BOOKS["strategies"], "null": {"kind": "coin", "seed": coin_seed(1)}}}
    thin = [dict(t, quotes={**t["quotes"], "ask_size": "1", "bid_size": "1"}) for t in chain()]
    run(env, thin, cfg=cfg)                                                    # both books want the same call
    assert [f.contracts for f in ledger.fills()] == [1]                        # one contract displayed, one bought


def test_one_shot_live_never_enters(env, monkeypatch, tmp_path):
    monkeypatch.setenv("DELTA_ENV", "demo")
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    tickers = [dict(t, product_id=1000 + i) for i, t in enumerate(chain())]
    client, venue = client_with(ok([{"asset_symbol": "USD"}]))
    ledger = brk.Ledger(str(tmp_path / "ledger_live.sqlite"))
    harness.cycle(CFG, {"ts": NOW, "tickers": stamp(tickers, NOW)}, products(tickers), {"BTC": UP},
                  {"supertrend": brk.LiveBroker(ledger, client)}, ledger, NOW, entries=False)
    assert venue.sent == [] and ledger.fills() == []                           # exits only, nothing sent


def _ohlc_bars(rows: list[tuple[float, float, float]], end: int = NOW) -> list[dict]:
    bar_s = 3600
    start = end - bar_s * len(rows)
    return [{"time": start + bar_s * i, "high": h, "low": lo, "close": c} for i, (h, lo, c) in enumerate(rows)]


def test_rung2_coil_entry_no_false_flip_on_step_and_flat_bars_exits_both_books_without_rebuy(tmp_path):
    bar_s = 3600
    c_rows = [
        (100.0 * (1.03 if i % 2 == 0 else 0.97) + 1.0,
         100.0 * (1.03 if i % 2 == 0 else 0.97) - 1.0,
         100.0 * (1.03 if i % 2 == 0 else 0.97))
        for i in range(150)
    ]
    c_rows.append((86.0, 84.5, 85.0))
    for i in range(24):
        c = 85.0 - 0.08 * i
        c_rows.append((c + 0.2, c - 0.2, c))
    c_rows.extend([(86.7, 86.0, 86.5), (87.2, 86.8, 87.0)])
    t0 = NOW
    bars_entry = _ohlc_bars(c_rows, end=t0)
    step_row = [(87.8, 87.0, 87.5)]
    flat_rows = [(86.6, 86.2, 86.4)] * 4
    bars_step_again = _ohlc_bars(c_rows + step_row, end=t0 + bar_s)
    bars_flat = _ohlc_bars(c_rows + step_row + flat_rows, end=t0 + 5 * bar_s)
    bars_same_leg_later = _ohlc_bars(c_rows + step_row + flat_rows + [(88.5, 87.5, 88.2)], end=t0 + 6 * bar_s)

    cfg = {
        **TWO_BOOKS,
        "bar_minutes": 60,
        "warmup_bars": 50,
        "max_signal_age_min": 15,
        "coil": {"rv_short_bars": 24, "rv_long_bars": 168, "rv_ratio_max": 1.05},
        "exits": {**CFG["exits"], "flat_bars": 4},
        "contract": {**CFG["contract"], "max_iv_rv_ratio": 1.25, "iv_floor_exempt": 0.45},
    }
    ledger = brk.Ledger(str(tmp_path / "rung2.sqlite"))
    brokers = {"supertrend": brk.PaperBroker(ledger), "null": brk.PaperBroker(ledger)}
    tickers = chain(sigma=0.35)
    prods = {k: {**v, "taker_commission_rate": "0.0003"} for k, v in products(tickers).items()}

    # 1) Entry cycle at t0: both supertrend and null enter; custom taker_commission_rate (3 bps) flows into fill.fee
    harness.cycle(cfg, {"ts": t0, "tickers": stamp(tickers, t0)}, prods, {"BTC": bars_entry}, brokers, ledger, t0)
    entry_fills = ledger.fills()
    assert len(entry_fills) == 2
    assert {f.strategy for f in entry_fills} == {"supertrend", "null"}
    f0 = entry_fills[0]
    expected_fee = brk.fee_usd(SPOT * CV * f0.contracts, f0.price * CV * f0.contracts, rate=0.0003)
    assert f0.fee == pytest.approx(expected_fee)

    # 2) Intra-leg upward step at t0 + 1h: must NOT trigger a false "flip" exit
    t1 = t0 + bar_s
    harness.cycle(cfg, {"ts": t1, "tickers": stamp(tickers, t1)}, prods, {"BTC": bars_step_again}, brokers, ledger, t1)
    assert len(ledger.fills()) == 2

    # 3) 4 flat closed bars strictly after t0 (at t0 + 5h): exits BOTH books
    t4 = t0 + 5 * bar_s
    harness.cycle(cfg, {"ts": t4, "tickers": stamp(tickers, t4)}, prods, {"BTC": bars_flat}, brokers, ledger, t4)
    all_fills = ledger.fills()
    assert len(all_fills) == 4
    assert [f.side for f in all_fills] == ["buy", "buy", "sell", "sell"]
    assert ledger.positions("supertrend") == {} and ledger.positions("null") == {}

    # 4) Another step on the same leg later must NOT re-buy the same leg
    t5 = t0 + 6 * bar_s
    harness.cycle(cfg, {"ts": t5, "tickers": stamp(tickers, t5)}, prods, {"BTC": bars_same_leg_later}, brokers, ledger, t5)
    assert len(ledger.fills()) == 4


def test_reconcile_live_positions_halts_on_drift_and_skips_flat_exits(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    ledger = brk.Ledger(str(tmp_path / "ledger_live.sqlite"))
    tickers = [dict(t, product_id=1000 + i) for i, t in enumerate(chain())]
    sym = tickers[0]["symbol"]
    hold(ledger, tickers, sym, ts=NOW - 3600, mode="live")
    held = ledger.positions("supertrend")[sym]

    # Exact match -> no halt, no skip
    client_ok, _ = client_with(ok([{"product_symbol": sym, "size": held.contracts}]))
    assert harness.reconcile_live_positions("supertrend", ledger, client_ok) == set()
    assert not os.path.exists(harness.halt_file("live"))

    # Venue is flat while local ledger holds a position -> writes HALT_live and returns sym to skip repeated sells
    client_flat, _ = client_with(ok([]))
    with caplog.at_level(logging.ERROR):
        skip = harness.reconcile_live_positions("supertrend", ledger, client_flat)
    assert skip == {sym}
    assert os.path.exists(harness.halt_file("live"))
    assert "LIVE RECONCILIATION DRIFT" in caplog.text

    # Passing skip_exits to cycle() skips selling the flat symbol without sending any venue order
    client_none, venue_none = client_with()
    live_brokers = {"supertrend": brk.LiveBroker(ledger, client_none)}
    crashed = requote(tickers, sym, 0.3)
    harness.cycle(CFG, {"ts": NOW, "tickers": stamp(crashed, NOW)}, products(crashed), {"BTC": UP}, live_brokers, ledger, NOW, skip_exits={"supertrend": skip})
    assert venue_none.sent == []


def test_settle_expired_uses_fetched_product_fee_rate_when_dropped_from_catalogue(env, monkeypatch):
    ledger, brokers, _ = env
    ledger.record(brk.Fill(NOW, "supertrend", EXPIRED, "buy", 10, 800.0, 0.0, CV, "paper"))

    def fetch(path: str, tries: int = 3) -> dict:
        return {"symbol": EXPIRED, "state": "expired", "settlement_price": "937.5", "taker_commission_rate": "0.0003"}

    monkeypatch.setattr(delta_data, "fetch", fetch)
    # Empty live products catalogue (as happens once an expired contract drops out of /v2/products)
    harness.settle_expired("supertrend", brokers["supertrend"], ledger, AFTER, products={})
    last = ledger.fills("supertrend")[-1]
    assert last.side == "settle"
    assert last.fee == pytest.approx(brk.fee_usd(49937.5 * 10 * CV, 937.5 * 10 * CV, rate=0.0003))


def test_report_uses_paper_control_ledger_for_live_mode(tmp_path, caplog):
    live_ledger = brk.Ledger(str(tmp_path / "ledger_live.sqlite"))
    paper_ledger = brk.Ledger(str(tmp_path / "ledger.sqlite"))
    cfg = {**TWO_BOOKS, "pass_observations": 10}
    for i in range(12):
        # Live ledger only has supertrend fills; paper ledger has the coin-flip null control
        live_ledger.record(brk.Fill(NOW + 3600 * i, "supertrend", "C-BTC-1000-111226", "buy", 1, 100.0, 0.0, 1.0, "live"))
        live_ledger.record(brk.Fill(NOW + 3600 * i + 60, "supertrend", "C-BTC-1000-111226", "sell", 1, 160.0 if i % 2 else 130.0, 0.0, 1.0, "live"))
        trade(paper_ledger, "null", NOW + 3600 * i, 0.1 if i % 2 else -0.1)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        harness.report(cfg, live_ledger, control_ledger=paper_ledger)
    assert "(from paper ledger)" in caplog.text
    assert "PASS" in caplog.text


def test_backtest_rung2_grouping_and_independent_control_stop():
    import backtest_rung2 as bt

    obs = bt.group_by_signal_bar([0.1, 0.3, -0.5, 0.2], [1000, 1000, 5000, 5000])
    assert obs == pytest.approx([0.2, -0.15])
    assert callable(bt.sim_symbol)



def test_live_capital_overrides_paper_capital_only_for_live(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"capital_usd": 588.24, "live": {"capital_usd": 59.43}}))
    assert harness.load_config(str(path))["capital_usd"] == 588.24
    assert harness.load_config(str(path), live=True)["capital_usd"] == 59.43
    path.write_text(json.dumps({"capital_usd": 588.24}))  # no live figure: fall back to the shared one
    assert harness.load_config(str(path), live=True)["capital_usd"] == 588.24


def test_reconcile_live_wallet_halts_only_when_cash_and_ledger_disagree(caplog):
    ledger = brk.Ledger(":memory:")
    ledger.record(brk.Fill(NOW, "supertrend", "P-ETH-1400-181226", "buy", 16, 69.2, 0.02, 0.01, "live"))
    cfg = {"capital_usd": 100.0}  # the ledger expects 100 - 16 * 69.2 * 0.01 - 0.02 = 88.908 in cash
    harness.reconcile_live_wallet("supertrend", cfg, ledger, [{"asset_symbol": "USD", "balance": "88.91"}])
    harness.reconcile_live_wallet("supertrend", cfg, ledger, [{"asset_symbol": "USD"}])  # unreadable: no verdict
    assert not os.path.exists(harness.halt_file("live"))
    with caplog.at_level(logging.ERROR):  # most of the money was withdrawn and the config never told
        harness.reconcile_live_wallet("supertrend", cfg, ledger, [{"asset_symbol": "USD", "balance": "8.89"}])
    assert os.path.exists(harness.halt_file("live")) and "LIVE WALLET MISMATCH" in caplog.text


def test_telegram_alerts_send_each_error_once_and_never_raise(tmp_path, monkeypatch):
    env = tmp_path / "alerts.env"
    env.write_text("# shared bot\nTELEGRAM_BOT_TOKEN=T0KEN\nTELEGRAM_CHAT_ID=42\nOTHER=x=y\n")
    posts: list[tuple[str, dict]] = []

    def post(url: str, json: dict, timeout: float):
        posts.append((url, json))
        if "venue down" in json["text"]:
            raise OSError("telegram unreachable")
        return type("R", (), {"raise_for_status": lambda self: None})()

    clock = [1_800_000_000.0]
    monkeypatch.setattr(harness.requests, "post", post)
    monkeypatch.setattr(harness.time, "time", lambda: clock[0])
    alerts = harness.TelegramAlerts(str(env))
    logger = logging.Logger("alerts-under-test")
    logger.addHandler(alerts)
    logger.info("equity=58.82 open=0")                   # not an error: nothing sent
    logger.error("DRIFT for %s: ledger=%s", "supertrend", {"P-ETH": 16})
    logger.error("DRIFT for %s: ledger=%s", "supertrend", {"P-ETH": 16})  # the 30-second repeat: suppressed
    logger.error("venue down")                           # the send fails: swallowed, retried in five minutes
    assert [p[1]["text"] for p in posts] == ["OVAIQ crypto LIVE: DRIFT for supertrend: ledger={'P-ETH': 16}",
                                             "OVAIQ crypto LIVE: venue down"]
    assert posts[0] == ("https://api.telegram.org/botT0KEN/sendMessage", {"chat_id": "42", "text": posts[0][1]["text"]})
    clock[0] += 301
    logger.error("venue down")
    logger.error("DRIFT for %s: ledger=%s", "supertrend", {})
    assert len(posts) == 3                               # only the failed one is retried inside the hour
