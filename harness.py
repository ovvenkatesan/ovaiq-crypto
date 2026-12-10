"""Autonomous long-options harness for Delta Exchange India (BTC/ETH calls and puts).

The strategy is the 5-minute candle and the SuperTrend indicator, nothing else: buy a call on
the bar where the trend flips up, a put where it flips down, and sell on the next flip. The
control book trades the same bars by the same rules, with a coin in place of the direction.

Each cycle: read the recorder's newest snapshot, settle what has expired, manage exits, then
look for entries, for every configured strategy on its own book. Paper by default. Live needs
three things set by a human: the --live flag, DELTA_LIVE_TRADING=YES, and an explicit
DELTA_ENV (demo or prod), which selects the venue, its data folder and its key file.

  python3 harness.py                                               # paper loop on production quotes
  python3 harness.py --report                                      # results against the control arm
  DELTA_ENV=demo DELTA_LIVE_TRADING=YES python3 harness.py --live  # real orders on the demo venue
  touch HALT                                                       # kill switch, everything: no new entries (exits still run)
  touch data/HALT_paper                                            # the same for one mode on one venue (HALT_live for live)
"""
import argparse
import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import statistics
import time
from collections.abc import Iterator

import requests

import broker as brk
import delta_data
import f1_shadow
import pricing
import strategy
from delta_client import DeltaAPIError, DeltaClient, OrderOutcomeUnknown

ROOT = delta_data.ROOT
HALT_FILE = os.path.join(ROOT, "HALT")  # the global stop: every mode, every venue

log = logging.getLogger("harness")

Broker = brk.PaperBroker | brk.LiveBroker
Bars = dict[str, list[dict]]  # underlying -> closed candles, oldest first
Flips = dict[str, tuple[int, int]]  # underlying -> (close time of its newest flip bar, the new trend)
EntrySignals = dict[str, tuple[int, int, int]]  # underlying -> (signal bar close time, trend, leg start time)

_bars: dict[str, tuple[int, list[dict]]] = {}  # perp -> (close time of its newest bar, closed candles)
_unsettled: dict[tuple[str, str], int] = {}  # (book, expired symbol) -> when we last said we are waiting
_stale: dict[tuple[str, str], int] = {}  # (book, held symbol) -> when we last said its quote is too old


def load_config(path: str, live: bool = False) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    log.info("config %s sha256=%s", path, hashlib.sha256(raw).hexdigest()[:12])
    cfg = json.loads(raw)
    if live:
        # the live book is sized and stopped on the money funded to the venue, not the paper books' capital
        # shortcut: a static figure, so a deposit or withdrawal needs live.capital_usd updated by hand;
        # read it from the wallet when funding changes often
        cfg["capital_usd"] = float((cfg.get("live") or {}).get("capital_usd", cfg["capital_usd"]))
    return cfg


class TelegramAlerts(logging.Handler):
    """Send each ERROR to the Founder's Telegram, the same error at most once an hour.

    The bot token and chat id come from an env file (KEY=VALUE lines) that is never copied or logged.
    A send that fails must never touch the trading loop: it is swallowed and retried after five minutes.
    """

    def __init__(self, env_path: str, repeat_s: int = 3600) -> None:
        super().__init__(level=logging.ERROR)
        with open(env_path) as f:
            env = dict(line.strip().split("=", 1) for line in f if "=" in line and not line.lstrip().startswith("#"))
        self._url = f"https://api.telegram.org/bot{env['TELEGRAM_BOT_TOKEN']}/sendMessage"
        self._chat, self._repeat_s = env["TELEGRAM_CHAT_ID"], repeat_s
        self._sent: dict[tuple, float] = {}  # (message template, exception type) -> when it was last sent

    def emit(self, record: logging.LogRecord) -> None:
        key = (record.msg, record.exc_info[0] if record.exc_info else None)
        now = time.time()
        if now - self._sent.get(key, 0.0) < self._repeat_s:
            return
        self._sent[key] = now
        try:
            text = record.getMessage()
            if record.exc_info:
                text += f" ({record.exc_info[0].__name__}: {record.exc_info[1]})"
            # shortcut: sent inline, so a slow Telegram delays this cycle by up to 5s; move to a thread if that bites
            requests.post(self._url, json={"chat_id": self._chat, "text": f"OVAIQ crypto LIVE: {text}"[:4000]},
                          timeout=5).raise_for_status()
        except Exception:  # noqa: BLE001 - telemetry, not the trade
            self._sent[key] = now - self._repeat_s + 300


def halt_file(mode: str) -> str:
    """The stop for one mode (paper or live) on this venue. It lives in the venue's data folder,
    so a halt raised by live code never freezes paper, nor demo prod."""
    return os.path.join(delta_data.DATA, f"HALT_{mode}")


@contextlib.contextmanager
def guarded(what: str, halt_mode: str | None) -> Iterator[None]:
    """One failing position, entry or book must not stop the rest of the cycle: exits always run.

    A venue rejection (nothing was placed) and any other error are logged and swallowed. An
    unknown order outcome writes the halt file for `halt_mode` and carries on; with halt_mode
    None it is passed up instead, so the caller's own loop stops as well.
    """
    try:
        yield
    except OrderOutcomeUnknown:
        if halt_mode is None:
            raise
        open(halt_file(halt_mode), "a").close()
        log.exception("%s: an order may be at the venue unrecorded; wrote %s, so no new entries "
                      "until a human reconciles and removes it", what, halt_file(halt_mode))
    except DeltaAPIError as exc:
        log.error("%s: the venue refused it, nothing was placed: %s", what, exc)
    except Exception:
        log.exception("%s failed", what)


def closed_bars(perp: str, asof: int, cfg: dict) -> list[dict]:
    """Closed bars of the perp as of `asof`, oldest first: warmup_bars and a couple more.

    One request per underlying per new bar; between bar closes the cached answer is reused.
    The forming bar is dropped, so a signal never repaints.
    """
    bar_s = cfg["bar_minutes"] * 60
    end = asof - asof % bar_s  # close of the newest closed bar
    if _bars.get(perp, (0, []))[0] != end:
        bm = int(cfg["bar_minutes"])
        resolution = f"{bm // 60}h" if bm >= 60 and bm % 60 == 0 else f"{bm}m"
        rows = delta_data.fetch(
            f"/v2/history/candles?resolution={resolution}&symbol={perp}"
            f"&start={end - (cfg['warmup_bars'] + 2) * bar_s}&end={end}"
        )
        done = sorted((r for r in rows if r["time"] + bar_s <= end), key=lambda r: r["time"])
        newest = done[-1]["time"] + bar_s if done else None
        if len(done) < cfg["warmup_bars"] or newest != end:
            # too short a history makes SuperTrend depend on where it starts; a missing last bar hides the signal
            raise RuntimeError(f"{perp}: {len(done)} closed candles, the newest closing at {newest}; "
                               f"need {cfg['warmup_bars']} up to the bar closing at {end}")
        _bars[perp] = (end, done)
    return _bars[perp][1]


def quote_time(snap: dict, now_ts: int) -> int:
    """When the snapshot's quotes were current: the oldest of the recorder's clock, the newest
    ticker's own timestamp (the venue's clock, in microseconds) and now.

    A feed that stopped moving inside a freshly written snapshot is therefore stale, and bars
    built as of this time cannot contain one that closed after the quotes.
    """
    newest = max((t.get("timestamp") or 0 for t in snap["tickers"]), default=0) // 1_000_000
    return min(snap["ts"], newest, now_ts)


def signals(cfg: dict, bars: Bars, asof: int) -> Flips:
    """The newest SuperTrend flip per underlying, from the bars that had closed by `asof`."""
    bar_s, st = cfg["bar_minutes"] * 60, cfg["supertrend"]
    flips: Flips = {}
    for und, rows in bars.items():
        with guarded(f"{und} signal", None):  # bad candles cost this underlying its signal, never the exits
            flip = strategy.last_flip([c for c in rows if c["time"] + bar_s <= asof],
                                      bar_s, st["period"], st["multiplier"])
            if flip:
                flips[und] = flip
    return flips


def entry_signals(cfg: dict, bars: Bars, asof: int) -> EntrySignals:
    """Newest entry signal per underlying: coil+step if `coil` is configured, else flip."""
    if not cfg.get("coil"):
        return {und: (bar_end, trend, bar_end) for und, (bar_end, trend) in signals(cfg, bars, asof).items()}
    bar_s, st, coil = cfg["bar_minutes"] * 60, cfg["supertrend"], cfg["coil"]
    out: EntrySignals = {}
    for und, rows in bars.items():
        with guarded(f"{und} entry signal", None):
            sig = strategy.coil_step_signal(
                [c for c in rows if c["time"] + bar_s <= asof],
                bar_s, st["period"], st["multiplier"],
                coil["rv_short_bars"], coil["rv_long_bars"], coil["rv_ratio_max"],
            )
            if sig:
                out[und] = sig
    return out


def realized_vol_7d(cfg: dict, bars: Bars, asof: int) -> dict[str, float]:
    """7-day annualized realized volatility per underlying from bars closed by `asof`."""
    bar_s = cfg["bar_minutes"] * 60
    rv_bars = cfg.get("coil", {}).get("rv_long_bars", max(2, round(7 * 86400 / bar_s)))
    periods_per_year = (365.0 * 86400.0) / bar_s
    out: dict[str, float] = {}
    for und, rows in bars.items():
        closed = [c for c in rows if c["time"] + bar_s <= asof]
        if len(closed) > rv_bars:
            rv = pricing.realized_vol([c["close"] for c in closed[-(rv_bars + 1) :]], periods_per_year)
            if rv > 0:
                out[und] = rv
    return out


def unrealized(positions: dict[str, brk.Position], by_symbol: dict[str, dict]) -> float:
    """Open positions marked at the bid we could sell at; a position with no bid counts as zero."""
    total = 0.0
    for p in positions.values():
        bid = strategy.bid(by_symbol.get(p.symbol, {})) or 0.0
        total += (bid - p.avg_price) * p.contracts * p.contract_value
    return total


def _settlement_details(symbol: str) -> tuple[float | None, dict]:
    """Fetch the venue's product record for an expired option and parse its settlement_price."""
    record: dict = delta_data.fetch(f"/v2/products/{symbol}", tries=1)  # type: ignore[assignment]  # one product
    if record["settlement_price"] is None:
        return None, record
    payoff = float(record["settlement_price"])
    if not 0 <= payoff < math.inf:
        raise ValueError(f"{symbol}: settlement_price {record['settlement_price']!r} is not a payoff")
    return payoff, record


def settlement_payoff(symbol: str) -> float | None:
    """What the venue paid per unit of underlying when this option expired: its product record's
    settlement_price, which is null until the venue has settled it."""
    return _settlement_details(symbol)[0]


def settle_expired(name: str, broker: Broker, ledger: brk.Ledger, ts: int, products: dict[str, dict] | None = None) -> None:
    """Book expired positions at the venue's published settlement, never at a snapshot's spot.

    Needs no quotes, so it runs on stale data too. Until the venue publishes, nothing is booked.
    """
    for p in ledger.positions(name).values():
        is_call, _, strike, expiry = pricing.parse_symbol(p.symbol)
        if expiry.timestamp() > ts:
            continue
        with guarded(f"{name} settle {p.symbol}", broker.mode):
            record: dict | None = None
            try:
                payoff, record = _settlement_details(p.symbol)
                why = "not published yet"
            except Exception as exc:  # no answer is "not known yet", never a reason to guess
                payoff, why = None, f"unavailable ({exc!r})"
            if payoff is None:
                if ts - _unsettled.get((name, p.symbol), -3600) >= 3600:  # say so once an hour
                    _unsettled[name, p.symbol] = ts
                    log.warning("%s holds expired %s and the venue's settlement price is %s; waiting",
                                name, p.symbol, why)
                continue
            # settle() takes the settlement index and the venue publishes the payoff: hand it the
            # index that pays exactly that. A worthless expiry pays nothing and costs no fee
            # wherever the index was, so the strike stands in for it.
            # Prefer the live product catalogue record, falling back to the /v2/products/{symbol}
            # record fetched above since expired contracts drop out of /v2/products.
            prod = (products or {}).get(p.symbol) or record
            fill = broker.settle(name, p.symbol, strike + payoff if is_call else strike - payoff, ts,
                             fee_rate=brk.product_fee_rate(prod))
            log.info("%s SETTLE %s at the venue's settlement price %.2f -> %s", name, p.symbol, payoff, fill)


def manage_exits(
    name: str, broker: Broker, ledger: brk.Ledger, by_symbol: dict[str, dict],
    products: dict[str, dict], flips: Flips, rules: dict, ts: int, max_age_s: int,
    bars: Bars | None = None, cfg: dict | None = None, skip_symbols: set[str] | None = None,
) -> None:
    """Sell on the next flip; the stop-loss, time and expiry rules are the safety nets."""
    for p in ledger.positions(name).values():
        if skip_symbols and p.symbol in skip_symbols:
            log.warning("%s skipping exit for %s: confirmed flat on venue during reconciliation", name, p.symbol)
            continue
        with guarded(f"{name} exit {p.symbol}", broker.mode):
            _, und, _, expiry = pricing.parse_symbol(p.symbol)
            hours_left = (expiry.timestamp() - ts) / 3600
            if hours_left <= 0:
                continue  # settle_expired() books it
            t = by_symbol.get(p.symbol, {})
            if (t.get("timestamp") or 0) // 1_000_000 < ts - max_age_s:
                # this option's own quote stopped moving: an exit at it would book a price nobody offered
                if ts - _stale.get((name, p.symbol), -3600) >= 3600:
                    _stale[name, p.symbol] = ts
                    log.warning("%s holds %s whose quote is older than %ds; waiting for a fresh one",
                                name, p.symbol, max_age_s)
                continue
            bid = strategy.bid(t)  # a sell needs the bid only, not a two-sided quote
            if bid is None:
                log.warning("%s holds %s but it has no bid; cannot exit", name, p.symbol)
                continue
            ret = bid / p.avg_price - 1
            take_profit = rules.get("take_profit")  # optional: null or absent disables it
            reason = (
                # entries are made in the bar their quotes belong to, so a flip bar that closed
                # after the entry is a new signal, for the control book as much as the strategy
                "flip" if und in flips and flips[und][0] > p.entry_ts
                else "flat_line" if rules.get("flat_bars") and bars and cfg and und in bars and strategy.is_flat_band(
                    [c for c in bars[und] if c["time"] + cfg["bar_minutes"] * 60 <= ts],
                    cfg["bar_minutes"] * 60, p.entry_ts,
                    cfg["supertrend"]["period"], cfg["supertrend"]["multiplier"], rules["flat_bars"],
                )
                else "take_profit" if take_profit is not None and ret >= take_profit
                else "stop_loss" if ret <= -rules["stop_loss"]
                else "expiry_near" if hours_left <= rules["exit_before_expiry_h"]
                else "max_hold" if (ts - p.entry_ts) / 3600 >= rules["max_hold_h"]
                else None
            )
            if reason is None:
                continue
            if not strategy.tradable(products.get(p.symbol)):
                # a new listing is post-only for 30 minutes: a taker sell is refused, and a paper fill
                # would be fiction. Leave the exit pending; the flip rule still holds, so it retries.
                log.warning("%s wants to exit %s (%s) but the venue does not list it as operational; waiting",
                            name, p.symbol, reason)
                continue
            prod = (products or {}).get(p.symbol)
            fill = broker.sell(name, t, p.contracts, p.contract_value, ts,
                               fee_rate=brk.product_fee_rate(prod),
                               tick_size=(prod or {}).get("tick_size"))
            log.info("%s EXIT %s %s ret=%+.1f%% -> %s", name, reason, p.symbol, ret * 100, fill)


def high_water(name: str, cfg: dict, ledger: brk.Ledger, equity: float) -> float:
    """The book's highest equity so far, kept across restarts in a small JSON file next to the ledger.

    The ledger's own history is the floor (capital plus the best cumulative realized P&L), so a
    missing file cannot hide a realized peak. An in-memory ledger keeps no file.
    """
    # shortcut: asks the ledger's connection for its file because Ledger has no public path;
    # give it one when broker.py is next opened
    db_path = ledger._db.execute("PRAGMA database_list").fetchone()[2]
    path = db_path + ".hwm.json"
    marks: dict[str, float] = {}
    if db_path and os.path.exists(path):
        with open(path) as f:
            marks = json.load(f)
    realized = itertools.accumulate((trip[0] for trip in round_trips(ledger.fills(name))), initial=0.0)
    mark = max(marks.get(name, 0.0), cfg["capital_usd"] + max(realized), equity)
    if db_path and mark > marks.get(name, 0.0):
        marks[name] = mark
        with open(path + ".tmp", "w") as f:
            json.dump(marks, f)
        os.replace(path + ".tmp", path)  # atomic: a crash leaves the old file or the new one
    return mark


def risk_block(name: str, cfg: dict, ledger: brk.Ledger, equity: float, ts: int, mode: str = "paper") -> str | None:
    """Reason new entries are forbidden for this book right now, or None."""
    mark = high_water(name, cfg, ledger, equity)  # first, so a peak reached while halted still counts
    if os.path.exists(HALT_FILE) or os.path.exists(halt_file(mode)):
        return "HALT file present"
    # the day starts at the marked-to-market equity carried in (including any overnight unrealized P&L
    # recorded at the start of the UTC day), so earlier gains do not hide today's loss, and the
    # comparison is on marked equity so open losses count too
    day_start = ts - ts % 86400
    today_realized = ledger.realized_pnl(name, day_start)
    carried = ledger.realized_pnl(name) - today_realized
    baseline = ledger.day_open(name, day_start)
    if baseline is None:
        has_overnight = any(p.entry_ts < day_start for p in ledger.positions(name).values())
        if has_overnight:
            baseline = ledger.record_day_open(name, day_start, equity - today_realized)
        else:
            baseline = cfg["capital_usd"] + carried
    if equity <= baseline * (1 - cfg["daily_loss_pct"]):
        return f"daily loss stop: {1 - equity / baseline:.1%} below the day's opening equity {baseline:.2f}"
    if equity <= mark * (1 - cfg["max_drawdown_pct"]):
        return f"drawdown halt: {1 - equity / mark:.0%} below the high-water mark {mark:.2f}"
    return None


def try_entries(
    name: str, cfg: dict, broker: Broker, ledger: brk.Ledger, tickers: list[dict],
    products: dict[str, dict], flips: Flips, equity: float, ts: int, taken: dict[str, int],
    entry_sigs: EntrySignals | None = None, rv_7d_by_und: dict[str, float] | None = None,
) -> None:
    """Buy on a fresh flip/coil-step only: a call when the trend turned up, a put when it turned down."""
    scfg = cfg["strategies"][name]
    held = {pricing.parse_symbol(s)[1] for s in ledger.positions(name)}
    sigs = entry_sigs if entry_sigs is not None else {u: (t, d, t) for u, (t, d) in flips.items()}
    for und in cfg["underlyings"]:
        if und in held or und not in sigs:  # one position per underlying per book
            continue
        bar_end, trend, leg_start_ts = sigs[und]
        if ts - bar_end > cfg["max_signal_age_min"] * 60:
            continue  # mid-trend, or the signal has expired: wait for the next flip/coil-step
        with guarded(f"{name} entry {und}", None):
            # one entry per SuperTrend leg, so a stopped-out trade is not re-bought on the same leg
            if any(f.side == "buy" and f.ts >= leg_start_ts and pricing.parse_symbol(f.symbol)[1] == und
                   for f in ledger.fills(name)):
                continue
            if scfg["kind"] == "supertrend":
                direction = trend
            elif scfg["kind"] == "coin":
                # the control arm: same bars, gates and sizing; only the direction is a fair coin
                direction = strategy.coin(f"{scfg['seed']}:{und}:{bar_end}", 1.0)
            else:
                raise ValueError(f"unknown strategy kind {scfg['kind']!r}")
            # the contract's own quote must be fresh and no older than the close of the signal bar
            rv_7d = rv_7d_by_und.get(und) if rv_7d_by_und else None
            sel = strategy.select_contract(tickers, und, direction, ts, cfg["contract"], products,
                                           max(bar_end, ts - cfg["max_data_age_s"]), rv_7d=rv_7d)
            if sel is None:
                log.info("%s %s flip %+d, buying %+d, but no contract passes the gates", name, und, trend, direction)
                continue
            t, iv, delta = sel
            cv = float(products[t["symbol"]]["contract_value"])
            ask, spot = strategy.quote(t)[1], float(t["spot_price"])
            fee_rate = brk.product_fee_rate(products.get(t["symbol"]))
            unit_cost = ask * cv + brk.fee_usd(spot * cv, ask * cv, rate=fee_rate)
            contracts = int(cfg["risk_per_trade_pct"] * equity // unit_cost)
            ask_size = (t.get("quotes") or {}).get("ask_size")
            if ask_size is not None:
                # displayed size is shared by every book in the cycle, not copied per book
                contracts = min(contracts, int(float(ask_size)) - taken.get(t["symbol"], 0))
            if contracts < 1:
                log.info("%s %s no contracts left to buy of %s", name, und, t["symbol"])
                continue
            prod = products.get(t["symbol"])
            fill = broker.buy(name, t, contracts, cv, ts, fee_rate=fee_rate,
                              tick_size=(prod or {}).get("tick_size"))
            if fill is not None:
                taken[t["symbol"]] = taken.get(t["symbol"], 0) + fill.contracts
            log.info("%s ENTRY %+d %s on the flip bar closed %ds ago iv=%.2f delta=%.2f -> %s",
                     name, direction, t["symbol"], ts - bar_end, iv, delta, fill)


def reconcile_live_positions(
    strategy: str, ledger: brk.Ledger, client: DeltaClient, mode: str = "live",
) -> set[str]:
    """Compare local ledger positions against the venue's margined positions.

    On any mismatch, writes the mode's HALT file to block new entries until reconciled, and returns
    the set of locally-held symbols that are confirmed flat on the venue (so exit retries do not
    loop on already-closed positions).
    """
    rows = client.positions()
    venue: dict[str, int] = {}
    for r in rows:
        size = int(r.get("size") or 0)
        if size == 0:
            continue
        sym = r.get("product_symbol") or (r.get("product") or {}).get("symbol")
        if sym:
            venue[sym] = venue.get(sym, 0) + size
    local = {sym: p.contracts for sym, p in ledger.positions(strategy).items()}
    if venue != local:
        open(halt_file(mode), "a").close()
        log.error(
            "LIVE RECONCILIATION DRIFT for %s: ledger=%s venue=%s; wrote %s to block new entries",
            strategy, local, venue, halt_file(mode),
        )
        return {sym for sym in local if venue.get(sym, 0) == 0}
    return set()


def reconcile_live_wallet(
    strategy: str, cfg: dict, ledger: brk.Ledger, wallet_rows: list[dict], mode: str = "live",
) -> None:
    """Compare the venue's USD cash with what the ledger implies: live capital plus every fill's cash flow.

    A deposit or withdrawal that live.capital_usd does not reflect makes every size and stop wrong,
    so a gap over 1% writes the mode's HALT file to block new entries until a human corrects the figure.
    """
    balance = next((float(r["balance"]) for r in wallet_rows
                    if r.get("asset_symbol") == "USD" and r.get("balance") is not None), None)
    if balance is None:
        log.warning("no USD wallet balance readable; live capital not checked against the venue")
        return
    expected = cfg["capital_usd"] + sum(
        (-1 if f.side == "buy" else 1) * f.price * f.contracts * f.contract_value - f.fee
        for f in ledger.fills(strategy))
    if abs(balance - expected) > 0.01 * max(abs(expected), 1.0):
        open(halt_file(mode), "a").close()
        log.error(
            "LIVE WALLET MISMATCH for %s: venue USD balance %.2f, ledger expects %.2f (live capital %.2f "
            "plus fills); wrote %s to block new entries; set live.capital_usd to match after a deposit or withdrawal",
            strategy, balance, expected, cfg["capital_usd"], halt_file(mode),
        )


def cycle(
    cfg: dict, snap: dict, products: dict[str, dict], bars: Bars,
    brokers: dict[str, Broker], ledger: brk.Ledger, now_ts: int, entries: bool = True,
    skip_exits: dict[str, set[str]] | None = None,
) -> None:
    """One decision pass over one snapshot. Expired positions are settled whatever the data looks
    like; exits run whenever the quotes are fresh; entries only when every gate is clear as well."""
    for name, broker in brokers.items():
        settle_expired(name, broker, ledger, now_ts, products=products)
    asof = quote_time(snap, now_ts)
    if now_ts - asof > cfg["max_data_age_s"]:
        log.warning("quotes are %ds old; doing nothing until data is fresh", now_ts - asof)
        return
    tickers = snap["tickers"]
    by_symbol = {t["symbol"]: t for t in tickers}
    flips = signals(cfg, bars, asof)
    # a bar has closed since these quotes and may carry a newer signal: exits only this cycle
    late = asof < now_ts - now_ts % (cfg["bar_minutes"] * 60)
    entry_sigs = {} if late else entry_signals(cfg, bars, asof)
    rv_7d_by_und = realized_vol_7d(cfg, bars, asof)
    taken: dict[str, int] = {}  # symbol -> contracts already bought this cycle, across books
    for name, broker in brokers.items():
        with guarded(f"{name} book", broker.mode):
            manage_exits(name, broker, ledger, by_symbol, products, flips, cfg["exits"], now_ts,
                         cfg["max_data_age_s"], bars=bars, cfg=cfg,
                         skip_symbols=(skip_exits or {}).get(name))
            positions = ledger.positions(name)
            # entry fees of still-open positions are not in realized P&L yet, so equity runs a few cents high
            equity = cfg["capital_usd"] + ledger.realized_pnl(name) + unrealized(positions, by_symbol)
            unmarked = any(strategy.bid(by_symbol.get(p.symbol, {})) is None for p in positions.values())
            blocked = risk_block(name, cfg, ledger, equity, now_ts, broker.mode) or (
                "one-shot live run: exits only" if not entries
                else "an open position has no bid, so equity is not known" if unmarked
                else "a bar closed after these quotes" if late else None)
            log.info("%s equity=%.2f open=%d%s", name, equity, len(positions), f" BLOCKED: {blocked}" if blocked else "")
            if not blocked:
                try_entries(name, cfg, broker, ledger, tickers, products, flips, equity, now_ts, taken,
                            entry_sigs=entry_sigs, rv_7d_by_und=rv_7d_by_und)


def round_trips(fills: list[brk.Fill]) -> list[tuple[float, float, int, str]]:
    """(net P&L, premium paid, entry time, symbol) for each fully closed position, in closing
    order, straight from cash flows."""
    book: dict[str, list] = {}  # symbol -> [contracts, net cash, premium paid, entry time]
    done = []
    for f in fills:
        st = book.setdefault(f.symbol, [0, 0.0, 0.0, f.ts])
        gross = f.price * f.contracts * f.contract_value
        if f.side == "buy":
            st[0], st[1], st[2] = st[0] + f.contracts, st[1] - gross - f.fee, st[2] + gross
        else:
            st[0], st[1] = st[0] - f.contracts, st[1] + gross - f.fee
        if st[0] == 0:
            done.append((st[1], st[2], st[3], f.symbol))
            del book[f.symbol]
    return done


def observations(
    trips: list[tuple[float, float, int, str]], positions: dict[str, brk.Position], window_s: int
) -> list[float | None]:
    """One book's returns per signal bar, oldest first; None while any trade of that signal is open.

    BTC and ETH bought on the same signal bar (whether same direction or opposite directions in the
    coin-flip control arm) are one market-bar observation, so their returns are averaged into a
    single observation. Grouping by bar bucket (ignoring C/P direction) keeps strategy and control
    books 1:1 time-aligned on the same signal bars.
    """
    rows = [(ts, symbol, pnl / premium) for pnl, premium, ts, symbol in trips if premium > 0]
    rows += [(p.entry_ts, p.symbol, None) for p in positions.values()]
    groups: dict[int, list[float | None]] = {}
    for ts, symbol, ret in sorted(rows, key=lambda r: r[:2]):
        groups.setdefault(ts - ts % window_s, []).append(ret)
    return [None if None in rets else statistics.mean(rets) for rets in groups.values()]  # type: ignore[type-var]


def t_quantile(p: float, df: float) -> float:
    """Student-t quantile from the Cornish-Fisher series around the normal one.

    Within 0.01% of exact from 30 degrees of freedom up (the verdict uses 99 or more), and
    within 1% down to 4.
    """
    z = statistics.NormalDist().inv_cdf(p)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def welch_lower(a: list[float], b: list[float]) -> tuple[float, float]:
    """(mean(a) - mean(b), its one-sided 97.5% lower confidence bound) by Welch's t-test, which
    assumes neither equal variances nor a large sample."""
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    diff = statistics.mean(a) - statistics.mean(b)
    if va + vb == 0:
        return diff, diff
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return diff, diff - t_quantile(0.975, df) * math.sqrt(va + vb)


def report(cfg: dict, ledger: brk.Ledger, control_ledger: brk.Ledger | None = None) -> None:
    """Per-book results, then each strategy against the control arm.

    The verdict is pre-registered: it reads the first `pass_observations` observations of each
    book and nothing else, and only once none of them can still change, so running the report
    again later cannot move it. Until then the numbers are shown as running totals, not a test.
    """
    n = cfg["pass_observations"]
    window = max(cfg["bar_minutes"], cfg["max_signal_age_min"]) * 60
    obs: dict[str, list[float | None]] = {}
    for name, scfg in cfg["strategies"].items():
        src = ledger
        if control_ledger is not None and scfg["kind"] == "coin" and not ledger.fills(name):
            src = control_ledger
        trips, positions = round_trips(src.fills(name)), src.positions(name)
        rets = [pnl / premium for pnl, premium, _, _ in trips if premium > 0]
        obs[name] = observations(trips, positions, window)
        src_note = " (from paper ledger)" if src is not ledger else ""
        log.info(
            "%s%s: closed=%d wins=%d net=$%.2f mean_return=%s open=%d observations=%d",
            name, src_note, len(trips), sum(trip[0] > 0 for trip in trips), sum(trip[0] for trip in trips),
            f"{statistics.mean(rets):+.1%}" if rets else "n/a", len(positions),
            sum(o is not None for o in obs[name]),
        )
    controls = [name for name, s in cfg["strategies"].items() if s["kind"] == "coin"]
    for name, scfg in cfg["strategies"].items():
        if scfg["kind"] == "coin" or not controls:
            continue
        # an observation is final once its trades are closed and a later one exists (so no late
        # entry can still join it); the horizon is each book's first n, all of them final
        heads = [obs[name][:n], obs[controls[0]][:n]]
        ready = all(len(obs[book]) > n for book in (name, controls[0])) and not any(None in h for h in heads)
        a, b = ([o for o in h if o is not None] for h in heads)
        if not ready:
            running = "too few to compare"
            if min(len(a), len(b)) >= 2:
                running = "mean return per observation %+.1f%% better, 97.5%% lower bound %+.1f%%" % tuple(
                    100 * x for x in welch_lower(a, b))
            log.info("%s vs %s: NOT A TEST, %d and %d of the %d closed observations each book needs (plus one "
                     "later one begun); running numbers: %s", name, controls[0], len(a), len(b), n, running)
            continue
        diff, low = welch_lower(a, b)
        log.info(
            "%s vs %s on the first %d observations of each (pre-registered): mean return per observation "
            "%+.1f%% better, 97.5%% lower bound %+.1f%% -> %s",
            name, controls[0], n, diff * 100, low * 100,
            "PASS" if statistics.mean(a) > 0 and low > 0 else "FAIL",
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--interval", type=int, default=10)
    a = ap.parse_args()
    if a.live and "DELTA_ENV" not in os.environ:
        # no default venue for real orders: the operator must say demo or prod
        raise SystemExit("--live needs DELTA_ENV=demo or DELTA_ENV=prod set explicitly")
    # a one-shot live run returns with whatever it bought and nothing to exit it, so it manages exits only
    entries = not (a.live and a.once)
    cfg = load_config(a.config, live=a.live)
    # live orders get their own ledger and lock: they must never inherit or mix with paper positions
    # (demo and prod are already apart, because each venue has its own data folder)
    tag = "_live" if a.live else ""
    ledger = brk.Ledger(os.path.join(delta_data.DATA, f"ledger{tag}.sqlite"))
    f1_enabled = (not a.live) and bool((cfg.get("f1_shadow") or {}).get("enabled", False))
    if a.report:
        control_ledger = None
        if a.live:
            paper_path = os.path.join(delta_data.DATA, "ledger.sqlite")
            if os.path.exists(paper_path):
                control_ledger = brk.Ledger(paper_path)
        report(cfg, ledger, control_ledger=control_ledger)
        if f1_enabled:
            f1_path = os.path.join(delta_data.DATA, "ledger_f1_shadow.sqlite")
            if os.path.exists(f1_path):
                f1_shadow.report(cfg, f1_shadow.F1PaperLedger(f1_path))
        return
    _lock = delta_data.acquire_lock(f".harness{tag}.lock")
    brokers: dict[str, Broker]
    client: DeltaClient | None = None
    live_cfg = cfg.get("live") or {}
    reconcile_interval = int(live_cfg.get("reconcile_interval_s", 60))
    skip_exits: dict[str, set[str]] | None = None
    last_reconcile = 0
    f1_ledger: f1_shadow.F1PaperLedger | None = None
    if a.live:
        client = DeltaClient.from_env(delta_data.ENV)
        brokers = {
            cfg["live_strategy"]: brk.LiveBroker(
                ledger,
                client,
                refresh_quote=bool(live_cfg.get("refresh_quote", True)),
                exit_slippage_pct=float(live_cfg.get("exit_slippage_pct", 0.02)),
                entry_slippage_pct=float(live_cfg.get("entry_slippage_pct", 0.02)),
            )
        }  # raises unless armed
        if live_cfg.get("alerts_env"):
            logging.getLogger().addHandler(TelegramAlerts(live_cfg["alerts_env"]))  # every module's errors
        wallet = client.wallet_balances()
        log.warning("LIVE trading armed on %s (%s) for %s; %d wallet rows readable",
                    delta_data.ENV, delta_data.BASE, cfg["live_strategy"], len(wallet))
        reconcile_live_wallet(cfg["live_strategy"], cfg, ledger, wallet)
        skip_exits = {cfg["live_strategy"]: reconcile_live_positions(cfg["live_strategy"], ledger, client)}
        last_reconcile = int(time.time())
    else:
        brokers = {name: brk.PaperBroker(ledger) for name in cfg["strategies"]}
        if f1_enabled:
            f1_ledger = f1_shadow.F1PaperLedger(
                os.path.join(delta_data.DATA, "ledger_f1_shadow.sqlite")
            )
            log.info("F1 Rung 3 Paper/Shadow armed (paper-only, isolated ledger_f1_shadow.sqlite)")
    last = 0
    while True:
        try:
            snaps = delta_data.read_snapshots(1)
            if snaps and snaps[-1]["ts"] != last:
                snap, now = snaps[-1], int(time.time())
                if client is not None and (
                    now - last_reconcile >= reconcile_interval or os.path.exists(halt_file("live"))
                ):
                    try:
                        skip_exits = {cfg["live_strategy"]: reconcile_live_positions(cfg["live_strategy"], ledger, client)}
                        last_reconcile = now
                    except Exception:
                        log.warning("live position reconciliation failed; keeping exits active", exc_info=True)
                        skip_exits = None
                    try:  # also while running: a withdrawal does not wait for a restart
                        reconcile_live_wallet(cfg["live_strategy"], cfg, ledger, client.wallet_balances())
                    except Exception:
                        log.warning("live wallet check failed this cycle", exc_info=True)
                asof = quote_time(snap, now)
                bars: Bars = {}
                if now - asof <= cfg["max_data_age_s"]:  # stale quotes trade nothing, so they need no bars
                    for und, perp in cfg["underlyings"].items():
                        try:
                            bars[und] = closed_bars(perp, asof, cfg)
                        except Exception:
                            log.exception("candles failed for %s; no flip exits or entries on it this cycle", und)
                products = delta_data.read_products()
                cycle(cfg, snap, products, bars, brokers, ledger, now, entries,
                      skip_exits=skip_exits)
                if f1_ledger is not None:
                    try:
                        f1_shadow.cycle(cfg, snap, products, bars, f1_ledger, now, entries=entries)
                    except Exception:
                        log.exception("f1_shadow cycle failed")
                last = snap["ts"]
        except Exception:
            # never fatal, in paper or live: whatever went wrong, open positions need the next cycle
            log.exception("cycle failed")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
