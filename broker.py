"""Fee model, trade ledger and the paper and live brokers. Long options only, never short.

Units: price is USD per 1 unit of underlying, contracts is a positive int, contract_value is
underlying units per contract. premium_usd = price * contracts * contract_value and
notional_usd = spot * contracts * contract_value.
"""
import logging
import math
import os
import sqlite3
import uuid
from dataclasses import astuple, dataclass
from decimal import Decimal, InvalidOperation, ROUND_FLOOR

from delta_client import DeltaClient, OrderOutcomeUnknown
from pricing import parse_symbol

log = logging.getLogger("broker")


def fee_usd(notional_usd: float, premium_usd: float, rate: float = 0.0001,
            cap: float = 0.035, gst: float = 0.18) -> float:
    """Trading or settlement fee including GST: rate x notional, capped at cap x premium.

    At settlement the premium is the settlement value, so a worthless expiry pays nothing.
    """
    if notional_usd < 0 or premium_usd < 0:
        raise ValueError(f"negative notional or premium: {notional_usd}, {premium_usd}")
    return min(rate * notional_usd, cap * premium_usd) * (1 + gst)


@dataclass(frozen=True)
class Fill:
    ts: int
    strategy: str
    symbol: str
    side: str  # "buy" | "sell" | "settle"
    contracts: int
    price: float
    fee: float
    contract_value: float
    mode: str  # "paper" | "live"


@dataclass(frozen=True)
class Position:
    symbol: str
    contracts: int
    avg_price: float
    entry_ts: int
    contract_value: float


@dataclass
class _Book:
    """Running state of one strategy's holding in one symbol while its fills are replayed."""
    contracts: int = 0
    paid: float = 0.0  # sum of price x contracts over the contracts still held
    entry_fees: float = 0.0  # entry fees not yet charged against realized P&L
    entry_ts: int = 0
    contract_value: float = 0.0


class Ledger:
    """Append-only fills in one SQLite table. Positions and P&L are derived from it on every
    call, so there is no second copy that could drift from the fills."""

    def __init__(self, path: str) -> None:
        self._db = sqlite3.connect(path, isolation_level=None)  # transactions are explicit
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS fills (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, "
            "strategy TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, "
            "contracts INTEGER NOT NULL, price REAL NOT NULL, fee REAL NOT NULL, "
            "contract_value REAL NOT NULL, mode TEXT NOT NULL)")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS day_open (strategy TEXT NOT NULL, day_start INTEGER NOT NULL, "
            "equity REAL NOT NULL, PRIMARY KEY (strategy, day_start))")

    def day_open(self, strategy: str, day_start: int) -> float | None:
        row = self._db.execute(
            "SELECT equity FROM day_open WHERE strategy = ? AND day_start = ?",
            (strategy, day_start)).fetchone()
        return None if row is None else float(row[0])

    def record_day_open(self, strategy: str, day_start: int, equity: float) -> float:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute(
                "INSERT OR IGNORE INTO day_open (strategy, day_start, equity) VALUES (?, ?, ?)",
                (strategy, day_start, float(equity)))
        stored = self.day_open(strategy, day_start)
        return float(equity) if stored is None else stored

    def record(self, fill: Fill) -> None:
        """Append one fill in one transaction, or raise ValueError and leave the ledger as it was."""
        with self._db:  # commits, or rolls back if anything below raises
            self._db.execute("BEGIN IMMEDIATE")  # the check and the insert share one write lock
            self._check(fill)
            self._db.execute(
                "INSERT INTO fills (ts, strategy, symbol, side, contracts, price, fee, "
                "contract_value, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", astuple(fill))

    def positions(self, strategy: str) -> dict[str, Position]:
        return {
            symbol: Position(symbol, book.contracts, book.paid / book.contracts,
                             book.entry_ts, book.contract_value)
            for symbol, book in self._replay(strategy)[0].items() if book.contracts > 0
        }

    def realized_pnl(self, strategy: str, since_ts: int = 0) -> float:
        return self._replay(strategy, since_ts)[1]

    def fills(self, strategy: str | None = None) -> list[Fill]:
        where, args = ("", ()) if strategy is None else (" WHERE strategy = ?", (strategy,))
        rows = self._db.execute(
            "SELECT ts, strategy, symbol, side, contracts, price, fee, contract_value, mode "
            "FROM fills" + where + " ORDER BY id", args)
        return [Fill(*row) for row in rows]

    def _check(self, fill: Fill) -> None:
        """Raise ValueError unless this fill keeps its strategy's book long-only and coherent."""
        numbers = (fill.price, fill.fee, fill.contract_value)
        if not (fill.side in ("buy", "sell", "settle") and fill.mode in ("paper", "live")
                and type(fill.contracts) is int and fill.contracts > 0
                and all(isinstance(x, (int, float)) and math.isfinite(x) for x in numbers)
                and fill.price >= 0 and fill.fee >= 0 and fill.contract_value > 0):
            raise ValueError(f"malformed fill: {fill}")
        other = self._db.execute("SELECT mode FROM fills WHERE strategy = ? AND mode != ? LIMIT 1",
                                 (fill.strategy, fill.mode)).fetchone()
        if other:  # a live sell must never be sized from paper holdings, nor P&L mix the two
            raise ValueError(f"strategy {fill.strategy!r} already has {other[0]} fills here: "
                             f"{fill.mode} fills need their own strategy name or ledger file")
        book = self._replay(fill.strategy)[0].get(fill.symbol, _Book())
        if fill.side != "buy" and fill.contracts > book.contracts:
            raise ValueError(f"long-only: cannot {fill.side} {fill.contracts} {fill.symbol}, "
                             f"{fill.strategy!r} holds {book.contracts}")
        if book.contracts and not math.isclose(book.contract_value, fill.contract_value):
            raise ValueError(f"contract_value {fill.contract_value} differs from the open "
                             f"{fill.symbol} position's {book.contract_value}")

    def _replay(self, strategy: str, since_ts: int = 0) -> tuple[dict[str, _Book], float]:
        """Average-cost books per symbol, and P&L realized by exits at or after since_ts."""
        # shortcut: replays the strategy's whole history on every call (measured ~3 microseconds
        # per fill); add a cached positions table if one strategy ever passes roughly 20k fills
        books: dict[str, _Book] = {}
        realized = 0.0
        for fill in self.fills(strategy):
            book = books.setdefault(fill.symbol, _Book())
            if fill.side == "buy":
                if book.contracts == 0:
                    book.entry_ts, book.contract_value = fill.ts, fill.contract_value
                book.contracts += fill.contracts
                book.paid += fill.price * fill.contracts
                book.entry_fees += fill.fee
                continue
            share = fill.contracts / book.contracts  # this exit's part of the cost and entry fees
            if fill.ts >= since_ts:
                realized += ((fill.price * fill.contracts - book.paid * share) * fill.contract_value
                             - fill.fee - book.entry_fees * share)
            book.paid -= book.paid * share
            book.entry_fees -= book.entry_fees * share
            book.contracts -= fill.contracts
        return books, realized


def _positive(value: object) -> float | None:
    """A finite number above zero, else None. Quote fields arrive as strings and may be null."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def product_fee_rate(product: dict | None, default: float = 0.0001) -> float:
    """Taker commission rate from a /v2/products or ticker dict, or default (1 bps)."""
    if not product or product.get("taker_commission_rate") is None:
        return default
    try:
        rate = float(product["taker_commission_rate"])
    except (TypeError, ValueError):
        return default
    return rate if math.isfinite(rate) and 0.0 <= rate < 1.0 else default


def _intrinsic(symbol: str, spot: float) -> float:
    """Expiry value per unit of underlying: C-BTC-71000-111226 at spot 72000 is worth 1000."""
    is_call, _underlying, strike, _expiry = parse_symbol(symbol)
    return max(spot - strike, 0.0) if is_call else max(strike - spot, 0.0)


def _plan(ledger: Ledger, side: str, strategy: str, ticker: dict,
          contracts: int) -> tuple[int, float] | None:
    """(contracts, price) tradable against the displayed quote, or None when there is nothing to do."""
    quotes = ticker.get("quotes") or {}
    price = _positive(quotes.get("best_ask" if side == "buy" else "best_bid"))
    size = _positive(quotes.get("ask_size" if side == "buy" else "bid_size"))
    if price is None or size is None:
        return None
    contracts = min(contracts, int(size))  # never more than is displayed
    if side == "sell":  # long-only: never more than this strategy holds
        held = ledger.positions(strategy).get(ticker["symbol"])
        contracts = min(contracts, held.contracts if held else 0)
    else:
        _intrinsic(ticker["symbol"], 0.0)  # refuse now what settle() could not parse at expiry
    return (contracts, price) if contracts > 0 else None


def _settle(ledger: Ledger, mode: str, strategy: str, symbol: str,
            settlement_spot: float, ts: int, fee_rate: float | None = None) -> Fill | None:
    held = ledger.positions(strategy).get(symbol)
    if held is None:
        return None
    spot = _positive(settlement_spot)
    if spot is None:
        raise ValueError(f"bad settlement spot for {symbol}: {settlement_spot!r}")
    value = _intrinsic(symbol, spot)
    scale = held.contracts * held.contract_value
    rate = 0.0001 if fee_rate is None else fee_rate
    fee = fee_usd(spot * scale, value * scale, rate=rate)
    fill = Fill(ts, strategy, symbol, "settle", held.contracts, value, fee, held.contract_value, mode)
    ledger.record(fill)
    return fill


def _tick_down(price_str: str, slippage_pct: float, tick_size: float | str | None) -> str:
    """Step a sell limit down by slippage_pct, floored to an exact multiple of tick_size."""
    if slippage_pct <= 0 or tick_size is None:
        return price_str
    try:
        price = Decimal(str(price_str))
        tick = Decimal(str(tick_size))
        slip = Decimal(str(slippage_pct))
    except InvalidOperation:
        return price_str
    if tick <= 0 or price <= tick:
        return price_str
    target = price * (Decimal("1") - slip)
    steps = (target / tick).to_integral_value(rounding=ROUND_FLOOR)
    floored = min(price, max(tick, steps * tick))
    return format(floored.quantize(tick), "f")


class PaperBroker:
    """Fills against the displayed quote only: at the ask for buys, at the bid for sells."""

    mode = "paper"

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def buy(self, strategy: str, ticker: dict, contracts: int, contract_value: float,
            ts: int, fee_rate: float | None = None, tick_size: float | str | None = None) -> Fill | None:
        return self._fill("buy", strategy, ticker, contracts, contract_value, ts, fee_rate=fee_rate)

    def sell(self, strategy: str, ticker: dict, contracts: int, contract_value: float,
             ts: int, fee_rate: float | None = None, tick_size: float | str | None = None) -> Fill | None:
        return self._fill("sell", strategy, ticker, contracts, contract_value, ts, fee_rate=fee_rate)

    def settle(self, strategy: str, symbol: str, settlement_spot: float, ts: int,
               fee_rate: float | None = None) -> Fill | None:
        return _settle(self.ledger, self.mode, strategy, symbol, settlement_spot, ts, fee_rate=fee_rate)

    def _fill(self, side: str, strategy: str, ticker: dict, contracts: int,
              contract_value: float, ts: int, fee_rate: float | None = None) -> Fill | None:
        plan = _plan(self.ledger, side, strategy, ticker, contracts)
        spot = _positive(ticker.get("spot_price"))  # the fee needs the notional
        if plan is None or spot is None:
            return None
        contracts, price = plan
        scale = contracts * contract_value
        rate = product_fee_rate(ticker) if fee_rate is None else fee_rate
        fill = Fill(ts, strategy, ticker["symbol"], side, contracts, price,
                    fee_usd(spot * scale, price * scale, rate=rate), contract_value, self.mode)
        self.ledger.record(fill)
        return fill


class LiveBroker:
    """Marketable immediate-or-cancel limit orders at the displayed quote. The ledger gets what
    the venue reports as filled, never what was asked for.

    Any exception from buy() or sell() means stop: DeltaAPIError is a rejection (nothing was
    placed); OrderOutcomeUnknown means an order may have executed without being recorded.
    """

    mode = "live"

    def __init__(self, ledger: Ledger, client: DeltaClient, *,
                 refresh_quote: bool = False, exit_slippage_pct: float = 0.0,
                 entry_slippage_pct: float = 0.02) -> None:
        if os.environ.get("DELTA_LIVE_TRADING") != "YES":
            raise RuntimeError("live trading is not armed: the environment variable "
                               "DELTA_LIVE_TRADING must be exactly YES")
        if not client.has_keys:
            raise RuntimeError("live trading needs DELTA_API_KEY and DELTA_API_SECRET")
        self.ledger = ledger
        self.client = client
        self._refresh_quote = refresh_quote
        self._exit_slippage_pct = exit_slippage_pct
        self._entry_slippage_pct = entry_slippage_pct

    def buy(self, strategy: str, ticker: dict, contracts: int, contract_value: float,
            ts: int, fee_rate: float | None = None, tick_size: float | str | None = None) -> Fill | None:
        return self._order("buy", strategy, ticker, contracts, contract_value, ts, tick_size=tick_size)

    def sell(self, strategy: str, ticker: dict, contracts: int, contract_value: float,
             ts: int, fee_rate: float | None = None, tick_size: float | str | None = None) -> Fill | None:
        return self._order("sell", strategy, ticker, contracts, contract_value, ts, tick_size=tick_size)

    def settle(self, strategy: str, symbol: str, settlement_spot: float, ts: int,
               fee_rate: float | None = None) -> Fill | None:
        # the venue settles on its own; this only books it, at the modelled settlement fee
        return _settle(self.ledger, self.mode, strategy, symbol, settlement_spot, ts, fee_rate=fee_rate)

    def _order(self, side: str, strategy: str, ticker: dict, contracts: int,
               contract_value: float, ts: int, tick_size: float | str | None = None) -> Fill | None:
        plan = _plan(self.ledger, side, strategy, ticker, contracts)
        if plan is None:
            return None
        symbol = ticker["symbol"]
        snap_price = plan[1]
        if self._refresh_quote:
            fresh = self.client.ticker(symbol)
            if not isinstance(fresh, dict):
                log.warning("live %s %s skipped: fresh ticker returned %r", side, symbol, fresh)
                return None
            fresh_ticker = {**ticker, **fresh, "symbol": symbol}
            fresh_plan = _plan(self.ledger, side, strategy, fresh_ticker, contracts)
            if fresh_plan is None:
                log.warning("live %s %s skipped: fresh quote is not tradable", side, symbol)
                return None
            if side == "buy" and self._entry_slippage_pct >= 0 and fresh_plan[1] > snap_price * (1.0 + self._entry_slippage_pct):
                log.warning("live buy %s skipped: fresh ask %s moved >%.1f%% above snapshot %s",
                            symbol, fresh_plan[1], self._entry_slippage_pct * 100, snap_price)
                return None
            ticker, plan = fresh_ticker, fresh_plan
        contracts, price = plan
        # whatever record() could refuse is refused here, before any order goes out
        self.ledger._check(Fill(ts, strategy, symbol, side, contracts, price, 0.0,
                                contract_value, self.mode))
        # the limit is the venue's own quote string: no float round trip, always on the tick
        limit = str(ticker["quotes"]["best_ask" if side == "buy" else "best_bid"])
        if side == "sell" and self._exit_slippage_pct > 0:
            limit = _tick_down(limit, self._exit_slippage_pct, tick_size)
        client_order_id = uuid.uuid4().hex  # 32 characters, the venue's maximum
        order = self.client.place_order(int(ticker["product_id"]), side, contracts, limit,
                                        client_order_id, reduce_only=side == "sell")
        try:
            filled = int(order["size"]) - int(order["unfilled_size"])
            if not 0 <= filled <= contracts:
                raise ValueError(f"venue reports {filled} filled of {contracts} sent")
            if filled == 0:
                return None
            fill = Fill(ts, strategy, symbol, side, filled, float(order["average_fill_price"]),
                        float(order["paid_commission"]), contract_value, self.mode)
            self.ledger.record(fill)
        except Exception as exc:
            log.error("live order %s is not in the ledger; the venue said: %s", client_order_id, order)
            raise OrderOutcomeUnknown(client_order_id, f"the venue's reply could not be recorded "
                                      f"({type(exc).__name__}: {exc})", order) from exc
        if fill.fee == 0:
            log.warning("live order %s filled with zero commission reported", client_order_id)
        return fill
