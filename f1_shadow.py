"""F1 Rung 3 Paper/Shadow Engine: Contrarian-Funding + SuperTrend + Live Delta VRP Credit Spreads.

Strictly paper/shadow-only: NEVER imports DeltaClient, NEVER places live orders,
and NEVER touches ledger.sqlite or ledger_live.sqlite. Persists all paper credit
spreads and hourly telemetry into an isolated SQLite file (ledger_f1_paper.sqlite).

Signal & Execution Parity (validated across 2.17y Rung 2B/2C forensic audit):
  - Underlyings: BTC (BTCUSD / FUNDING:BTCUSD) and ETH (ETHUSD / FUNDING:ETHUSD)
  - 1h closed bars:
      * SuperTrend(10, 3.0) direction (`st_dir` in {+1, -1})
      * Exact Corsi HAR-RV = sqrt(0.35*RV1^2 + 0.40*RV7^2 + 0.25*RV30^2), ddof=1
      * Live Delta FUNDING: 8h trailing mean -> 168h (7d) z-score (`fz`, ddof=0)
  - Live Delta India 4-12.5d ATM IV (Black-76 mid IV, 0.42 <= |delta| <= 0.58)
      * VRP = atm_iv / max(har_rv, 0.10) >= vrp_min (1.10) and atm_iv >= 0.25
  - Trigger:
      * fz >= +1.0 and st_dir < 0  -> SELL 22d Call / BUY 8d Call (CALL_SPREAD)
      * fz <= -1.0 and st_dir > 0  -> SELL 22d Put  / BUY 8d Put  (PUT_SPREAD)
  - Expiry & Fill:
      * Earliest real Friday 12:00 UTC expiry inside [min_dte_days, max_dte_days] ([5.0, 12.5])
      * Paper taker cross: sell short leg at displayed best_bid, buy wing leg at displayed best_ask
      * Exact Delta India fee + 18% GST: min(rate * notional, 0.035 * premium) * (1 + gst_rate)
      * Sized to <= risk_per_trade_pct (2%) of F1 paper equity on defined max-loss (width - net_credit)
      * Held strictly to Friday 12:00 UTC European cash settlement (OTM expires $0 with $0 fee)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import os
import sqlite3
import statistics
import urllib.parse

import broker as brk
import delta_data
import pricing
import strategy

log = logging.getLogger("f1_shadow")

HALT_FILE = os.path.join(delta_data.ROOT, "HALT")
HOURS_PER_YEAR = 365.0 * 24.0

_funding_bars_cache: dict[str, tuple[int, list[dict]]] = {}
_unsettled_logged: dict[int, int] = {}
_last_logged_state: dict[str, tuple[int, str]] = {}


@dataclass(frozen=True)
class F1Signal:
    underlying: str
    bar_ts: int
    spot: float
    st_dir: int
    f8: float
    fz: float
    rv1: float
    rv7: float
    rv30: float
    har_rv: float
    atm_iv: float | None
    atm_iv_n: int
    vrp: float | None
    signal: str  # "CALL_SPREAD" | "PUT_SPREAD" | "FLAT"
    reason: str


@dataclass(frozen=True)
class SpreadQuote:
    underlying: str
    spread_type: str  # "CALL_SPREAD" | "PUT_SPREAD"
    expiry_ts: int
    dte: float
    short_symbol: str
    short_strike: float
    short_delta: float
    short_iv: float
    short_bid: float
    short_ask: float
    short_bid_size: float
    short_half_spread: float
    short_fee_rate: float
    long_symbol: str
    long_strike: float
    long_delta: float
    long_iv: float
    long_bid: float
    long_ask: float
    long_ask_size: float
    long_half_spread: float
    long_fee_rate: float
    contract_value: float
    spot: float
    gross_credit_1c: float
    entry_fees_1c: float
    net_credit_1c: float
    width_1c: float
    max_loss_1c: float
    credit_width_ratio: float


@dataclass(frozen=True)
class OpenSpread:
    id: int
    underlying: str
    spread_type: str
    expiry_ts: int
    entry_ts: int
    entry_bar_ts: int
    short_symbol: str
    short_strike: float
    long_symbol: str
    long_strike: float
    contracts: int
    contract_value: float
    net_credit_usd: float
    width_usd: float
    max_loss_usd: float
    short_fee_rate: float
    long_fee_rate: float


def _num(value: object) -> float | None:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _num_nonneg(value: object) -> float | None:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x >= 0 else None


def fee_usd_gst(
    spot: float,
    contracts: int,
    contract_value: float,
    price: float,
    rate: float = 0.0001,
    gst_rate: float = 0.18,
) -> float:
    """Exact Delta Exchange India options fee including 18% GST."""
    if contracts <= 0 or price <= 0 or spot <= 0 or contract_value <= 0:
        return 0.0
    scale = contracts * contract_value
    notional = spot * scale
    premium = price * scale
    return min(rate * notional, 0.035 * premium) * (1.0 + gst_rate)


def _rv_window(log_returns: list[float], win: int) -> float:
    sub = log_returns[-win:]
    n = len(sub)
    if n < 2:
        return 0.0
    mu = sum(sub) / n
    var = max(0.0, sum((x - mu) ** 2 for x in sub) / (n - 1))
    return math.sqrt(var * HOURS_PER_YEAR)


def compute_har_rv(closes: list[float], min_bars: int = 600) -> tuple[float, float, float, float] | None:
    """Exact Corsi HAR-RV (24h/168h/720h) from closed 1h perp closes."""
    if len(closes) < min_bars + 1:
        return None
    lrs: list[float] = []
    for i in range(1, len(closes)):
        c0, c1 = closes[i - 1], closes[i]
        if c0 <= 0 or c1 <= 0:
            return None
        lrs.append(math.log(c1 / c0))
    if len(lrs) < min_bars:
        return None
    rv1 = _rv_window(lrs, min(24, len(lrs)))
    rv7 = _rv_window(lrs, min(168, len(lrs)))
    rv30 = _rv_window(lrs, min(720, len(lrs)))
    har = math.sqrt(0.35 * rv1 * rv1 + 0.40 * rv7 * rv7 + 0.25 * rv30 * rv30)
    return rv1, rv7, rv30, har


def compute_funding_z(
    perp_bars: list[dict],
    funding_bars: list[dict],
    mean_hours: int = 8,
    z_window_hours: int = 168,
    max_lag_s: int = 7200,
) -> tuple[float, float] | None:
    """Align 1h FUNDING: bars to 1h perp bars and compute exact 8h mean + 168h z-score.

    Matches run_rung2_vol_shootout.py bit-for-bit:
      f8 = mean(f_raw[-mean_hours:])
      w  = f_raw[-z_window_hours:]
      fz = (f8 - mean(w)) / std(w, ddof=0)   (0.0 if std <= 1e-6)
    """
    need = max(mean_hours, z_window_hours)
    if len(perp_bars) < need or not funding_bars:
        return None
    f_map: dict[int, float] = {}
    latest_f_ts = -1
    for b in funding_bars:
        ts = int(b["time"])
        try:
            val = float(b["close"])
        except (TypeError, ValueError, KeyError):
            continue
        if math.isfinite(val):
            f_map[ts] = val
            if ts > latest_f_ts:
                latest_f_ts = ts
    if not f_map:
        return None
    latest_p_ts = int(perp_bars[-1]["time"])
    if latest_p_ts - latest_f_ts > max_lag_s:
        return None

    # Take the trailing slice of perp timestamps needed for mean & z-score windows,
    # forward-filling from the most recent known funding value at or before each bar.
    sorted_f_ts = sorted(f_map)
    tail_perp = perp_bars[-need:]
    aligned: list[float] = []
    f_idx = 0
    last_val: float | None = None
    for b in tail_perp:
        pts = int(b["time"])
        while f_idx < len(sorted_f_ts) and sorted_f_ts[f_idx] <= pts:
            last_val = f_map[sorted_f_ts[f_idx]]
            f_idx += 1
        if last_val is not None:
            aligned.append(last_val)

    if len(aligned) < need:
        return None

    f8_now = sum(aligned[-mean_hours:]) / mean_hours
    win = aligned[-z_window_hours:]
    mu = sum(win) / len(win)
    sd = math.sqrt(max(0.0, sum((x - mu) ** 2 for x in win) / len(win)))
    fz = (f8_now - mu) / sd if sd > 1e-6 else 0.0
    return f8_now, fz


def compute_live_atm_iv(
    tickers: list[dict],
    products: dict[str, dict],
    und: str,
    now_ts: int,
    min_dte: float = 4.0,
    max_dte: float = 12.5,
    min_quote_ts: int = 0,
) -> tuple[float | None, int]:
    """Median Black-76 mid ATM IV (0.42 <= |delta| <= 0.58) across live 4-12.5d options."""
    ivs: list[float] = []
    for t in tickers:
        if t.get("underlying_asset_symbol") != und:
            continue
        sym = t.get("symbol", "")
        if not (sym.startswith("C-") or sym.startswith("P-")):
            continue
        if products and not strategy.tradable(products.get(sym)):
            continue
        if min_quote_ts > 0 and int(t.get("timestamp") or 0) < min_quote_ts * 1_000_000:
            continue
        try:
            is_call, sym_und, strike, expiry = pricing.parse_symbol(sym)
        except ValueError:
            continue
        if sym_und != und:
            continue
        dte = (expiry.timestamp() - now_ts) / 86400.0
        if not (min_dte <= dte <= max_dte):
            continue
        bq = strategy.quote(t)
        fwd = _num(t.get("spot_price"))
        if bq is None or fwd is None:
            continue
        bid, ask = bq
        mid = 0.5 * (bid + ask)
        tt = pricing.year_fraction(expiry, now_ts)
        if tt <= 0:
            continue
        iv = pricing.implied_vol(mid, fwd, strike, tt, is_call)
        if iv is None or not (0.10 <= iv <= 2.50):
            continue
        delta = abs(pricing.greeks(fwd, strike, tt, iv, is_call)["delta"])
        if 0.42 <= delta <= 0.58:
            ivs.append(iv)
    if not ivs:
        return None, 0
    return float(statistics.median(ivs)), len(ivs)


def evaluate_signal(
    und: str,
    perp_bars: list[dict],
    funding_bars: list[dict],
    tickers: list[dict],
    products: dict[str, dict],
    now_ts: int,
    f1_cfg: dict,
) -> F1Signal | None:
    """Compute exact F1 signal (Contrarian-Funding + SuperTrend + Live Delta VRP)."""
    if not perp_bars:
        return None
    bar_ts = int(perp_bars[-1]["time"])
    spot = _num(perp_bars[-1].get("close"))
    if spot is None:
        return None

    bands = strategy.supertrend_bands(
        perp_bars,
        int(f1_cfg.get("supertrend_period", 10)),
        float(f1_cfg.get("supertrend_mult", 3.0)),
    )
    if not bands or bands[-1] is None:
        return None
    st_dir = int(bands[-1][0])

    closes = [float(b["close"]) for b in perp_bars]
    har_res = compute_har_rv(closes)
    if har_res is None:
        return None
    rv1, rv7, rv30, har_rv = har_res

    fund_res = compute_funding_z(
        perp_bars,
        funding_bars,
        mean_hours=int(f1_cfg.get("funding_mean_hours", 8)),
        z_window_hours=int(f1_cfg.get("funding_z_window_hours", 168)),
    )
    if fund_res is None:
        return None
    f8, fz = fund_res

    atm_iv, atm_iv_n = compute_live_atm_iv(
        tickers,
        products,
        und,
        now_ts,
        min_dte=float(f1_cfg.get("atm_iv_min_dte", 4.0)),
        max_dte=float(f1_cfg.get("atm_iv_max_dte", 12.5)),
        min_quote_ts=max(0, now_ts - int(f1_cfg.get("max_data_age_s", 180))),
    )
    vrp = (atm_iv / max(har_rv, 0.10)) if atm_iv is not None else None

    vrp_min = float(f1_cfg.get("vrp_min", 1.10))
    iv_floor = float(f1_cfg.get("atm_iv_floor", 0.25))
    fz_thresh = float(f1_cfg.get("funding_z_thresh", 1.0))

    if atm_iv is None or vrp is None:
        sig, reason = "FLAT", "no_atm_iv"
    elif atm_iv < iv_floor:
        sig, reason = "FLAT", "low_iv_floor"
    elif vrp < vrp_min:
        sig, reason = "FLAT", "low_vrp"
    elif fz >= fz_thresh and st_dir < 0:
        sig, reason = "CALL_SPREAD", "crowded_longs_downtrend"
    elif fz <= -fz_thresh and st_dir > 0:
        sig, reason = "PUT_SPREAD", "crowded_shorts_uptrend"
    else:
        sig, reason = "FLAT", "no_trigger"

    return F1Signal(
        underlying=und,
        bar_ts=bar_ts,
        spot=spot,
        st_dir=st_dir,
        f8=f8,
        fz=fz,
        rv1=rv1,
        rv7=rv7,
        rv30=rv30,
        har_rv=har_rv,
        atm_iv=atm_iv,
        atm_iv_n=atm_iv_n,
        vrp=vrp,
        signal=sig,
        reason=reason,
    )


def select_friday_spread(
    tickers: list[dict],
    products: dict[str, dict],
    und: str,
    spread_type: str,
    now_ts: int,
    min_quote_ts: int,
    f1_cfg: dict,
) -> SpreadQuote | None:
    """Select real Friday 22d/8d vertical credit spread from live Delta India chain."""
    if spread_type not in ("CALL_SPREAD", "PUT_SPREAD"):
        return None
    want_call = spread_type == "CALL_SPREAD"
    expiry_wd = int(f1_cfg.get("expiry_weekday", 4))  # 4 = Friday
    min_dte = float(f1_cfg.get("min_dte_days", 5.0))
    max_dte = float(f1_cfg.get("max_dte_days", 12.5))
    max_hsp = float(f1_cfg.get("max_leg_half_spread", 0.15))
    short_target = float(f1_cfg.get("short_delta_target", 0.22))
    short_min = float(f1_cfg.get("short_delta_min", 0.14))
    short_max = float(f1_cfg.get("short_delta_max", 0.30))
    wing_target = float(f1_cfg.get("wing_delta_target", 0.08))
    wing_min = float(f1_cfg.get("wing_delta_min", 0.03))
    wing_max = float(f1_cfg.get("wing_delta_max", 0.14))
    min_cr_w = float(f1_cfg.get("min_credit_width_ratio", 0.04))
    gst_rate = float(f1_cfg.get("gst_rate", 0.18))
    default_fee = float(f1_cfg.get("default_fee_rate", 0.0001))

    # Group valid candidates by exact Friday expiry timestamp so both legs share expiry.
    by_expiry: dict[int, list[dict]] = {}
    for t in tickers:
        if t.get("underlying_asset_symbol") != und:
            continue
        sym = t.get("symbol", "")
        prod = products.get(sym)
        if not strategy.tradable(prod):
            continue
        if int(t.get("timestamp") or 0) < min_quote_ts * 1_000_000:
            continue
        try:
            is_call, sym_und, strike, expiry = pricing.parse_symbol(sym)
        except ValueError:
            continue
        if sym_und != und:
            continue
        if is_call != want_call:
            continue
        if expiry.weekday() != expiry_wd:
            continue
        exp_ts = int(expiry.timestamp())
        dte = (exp_ts - now_ts) / 86400.0
        if not (min_dte <= dte <= max_dte):
            continue
        bq = strategy.quote(t)
        fwd = _num(t.get("spot_price"))
        if bq is None or fwd is None:
            continue
        bid, ask = bq
        hsp = (ask - bid) / (ask + bid)
        if hsp > max_hsp:
            continue
        quotes = t.get("quotes") or {}
        bid_sz = _num(quotes.get("bid_size")) or 0.0
        ask_sz = _num(quotes.get("ask_size")) or 0.0
        tt = pricing.year_fraction(expiry, now_ts)
        if tt <= 0:
            continue
        mid = 0.5 * (bid + ask)
        iv = pricing.implied_vol(mid, fwd, strike, tt, is_call)
        if iv is None or not (0.10 <= iv <= 2.50):
            continue
        abs_delta = abs(pricing.greeks(fwd, strike, tt, iv, is_call)["delta"])
        cv = _num(prod.get("contract_value")) if prod else None
        if cv is None:
            continue
        by_expiry.setdefault(exp_ts, []).append(
            {
                "symbol": sym,
                "strike": strike,
                "dte": dte,
                "bid": bid,
                "ask": ask,
                "bid_size": bid_sz,
                "ask_size": ask_sz,
                "half_spread": hsp,
                "iv": iv,
                "abs_delta": abs_delta,
                "spot": fwd,
                "cv": cv,
                "fee_rate": brk.product_fee_rate(prod, default=default_fee),
            }
        )

    if not by_expiry:
        return None

    # Choose earliest valid Friday expiry inside [min_dte, max_dte] that yields a valid spread.
    for exp_ts in sorted(by_expiry):
        cands = by_expiry[exp_ts]
        short_cands = [
            c
            for c in cands
            if short_min <= c["abs_delta"] <= short_max and c["bid_size"] >= 1.0
        ]
        if not short_cands:
            continue
        short_leg = min(short_cands, key=lambda c: abs(c["abs_delta"] - short_target))

        wing_cands = [
            c
            for c in cands
            if wing_min <= c["abs_delta"] <= wing_max
            and c["ask_size"] >= 1.0
            and math.isclose(c["cv"], short_leg["cv"])
            and (
                (want_call and c["strike"] > short_leg["strike"])
                or (not want_call and c["strike"] < short_leg["strike"])
            )
        ]
        if not wing_cands:
            continue
        long_leg = min(wing_cands, key=lambda c: abs(c["abs_delta"] - wing_target))

        cv = short_leg["cv"]
        spot = short_leg["spot"]
        width_1c = abs(long_leg["strike"] - short_leg["strike"]) * cv
        gross_credit_1c = (short_leg["bid"] - long_leg["ask"]) * cv
        if width_1c <= 0 or gross_credit_1c <= 0:
            continue
        entry_fees_1c = fee_usd_gst(
            spot, 1, cv, short_leg["bid"], short_leg["fee_rate"], gst_rate
        ) + fee_usd_gst(spot, 1, cv, long_leg["ask"], long_leg["fee_rate"], gst_rate)
        net_credit_1c = gross_credit_1c - entry_fees_1c
        max_loss_1c = width_1c - net_credit_1c
        if net_credit_1c <= 0 or max_loss_1c <= 0:
            continue
        cr_w = net_credit_1c / width_1c
        if cr_w < min_cr_w:
            continue

        return SpreadQuote(
            underlying=und,
            spread_type=spread_type,
            expiry_ts=exp_ts,
            dte=short_leg["dte"],
            short_symbol=short_leg["symbol"],
            short_strike=short_leg["strike"],
            short_delta=short_leg["abs_delta"],
            short_iv=short_leg["iv"],
            short_bid=short_leg["bid"],
            short_ask=short_leg["ask"],
            short_bid_size=short_leg["bid_size"],
            short_half_spread=short_leg["half_spread"],
            short_fee_rate=short_leg["fee_rate"],
            long_symbol=long_leg["symbol"],
            long_strike=long_leg["strike"],
            long_delta=long_leg["abs_delta"],
            long_iv=long_leg["iv"],
            long_bid=long_leg["bid"],
            long_ask=long_leg["ask"],
            long_ask_size=long_leg["ask_size"],
            long_half_spread=long_leg["half_spread"],
            long_fee_rate=long_leg["fee_rate"],
            contract_value=cv,
            spot=spot,
            gross_credit_1c=gross_credit_1c,
            entry_fees_1c=entry_fees_1c,
            net_credit_1c=net_credit_1c,
            width_1c=width_1c,
            max_loss_1c=max_loss_1c,
            credit_width_ratio=cr_w,
        )
    return None


class F1PaperLedger:
    """Isolated paper-only SQLite ledger for F1 vertical credit spreads & hourly telemetry."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS spreads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL CHECK(mode = 'paper'),
                status TEXT NOT NULL CHECK(status IN ('OPEN', 'SETTLED')),
                underlying TEXT NOT NULL,
                spread_type TEXT NOT NULL CHECK(spread_type IN ('CALL_SPREAD', 'PUT_SPREAD')),
                expiry_ts INTEGER NOT NULL,
                entry_ts INTEGER NOT NULL,
                entry_bar_ts INTEGER NOT NULL,
                short_symbol TEXT NOT NULL,
                short_strike REAL NOT NULL,
                short_delta REAL NOT NULL,
                short_iv REAL NOT NULL,
                short_bid REAL NOT NULL,
                short_ask REAL NOT NULL,
                short_half_spread REAL NOT NULL,
                short_fee_rate REAL NOT NULL,
                long_symbol TEXT NOT NULL,
                long_strike REAL NOT NULL,
                long_delta REAL NOT NULL,
                long_iv REAL NOT NULL,
                long_bid REAL NOT NULL,
                long_ask REAL NOT NULL,
                long_half_spread REAL NOT NULL,
                long_fee_rate REAL NOT NULL,
                contracts INTEGER NOT NULL CHECK(contracts > 0),
                contract_value REAL NOT NULL CHECK(contract_value > 0),
                entry_spot REAL NOT NULL,
                entry_dte REAL NOT NULL,
                entry_st_dir INTEGER NOT NULL,
                entry_f8 REAL NOT NULL,
                entry_fz REAL NOT NULL,
                entry_har_rv REAL NOT NULL,
                entry_atm_iv REAL NOT NULL,
                entry_vrp REAL NOT NULL,
                gross_credit_usd REAL NOT NULL,
                entry_fees_usd REAL NOT NULL,
                net_credit_usd REAL NOT NULL,
                width_usd REAL NOT NULL,
                max_loss_usd REAL NOT NULL,
                credit_width_ratio REAL NOT NULL,
                settle_ts INTEGER,
                settle_spot REAL,
                short_payoff REAL,
                long_payoff REAL,
                settlement_debit_usd REAL,
                settlement_fees_usd REAL,
                realized_pnl_usd REAL,
                ret_on_risk REAL
            )"""
        )
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                bar_ts INTEGER NOT NULL,
                underlying TEXT NOT NULL,
                spot REAL NOT NULL,
                st_dir INTEGER NOT NULL,
                f8 REAL NOT NULL,
                fz REAL NOT NULL,
                rv1 REAL NOT NULL,
                rv7 REAL NOT NULL,
                rv30 REAL NOT NULL,
                har_rv REAL NOT NULL,
                atm_iv REAL,
                atm_iv_n INTEGER NOT NULL,
                vrp REAL,
                signal TEXT NOT NULL,
                action TEXT NOT NULL,
                equity_usd REAL,
                open_count INTEGER NOT NULL,
                UNIQUE(bar_ts, underlying)
            )"""
        )
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS day_open (
                day_start INTEGER PRIMARY KEY,
                equity REAL NOT NULL
            )"""
        )
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value REAL NOT NULL
            )"""
        )

    def close(self) -> None:
        self._db.close()

    def open_spreads(self, underlying: str | None = None) -> list[OpenSpread]:
        if underlying is None:
            rows = self._db.execute(
                "SELECT * FROM spreads WHERE status = 'OPEN' ORDER BY id"
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM spreads WHERE status = 'OPEN' AND underlying = ? ORDER BY id",
                (underlying,),
            ).fetchall()
        return [
            OpenSpread(
                id=int(r["id"]),
                underlying=str(r["underlying"]),
                spread_type=str(r["spread_type"]),
                expiry_ts=int(r["expiry_ts"]),
                entry_ts=int(r["entry_ts"]),
                entry_bar_ts=int(r["entry_bar_ts"]),
                short_symbol=str(r["short_symbol"]),
                short_strike=float(r["short_strike"]),
                long_symbol=str(r["long_symbol"]),
                long_strike=float(r["long_strike"]),
                contracts=int(r["contracts"]),
                contract_value=float(r["contract_value"]),
                net_credit_usd=float(r["net_credit_usd"]),
                width_usd=float(r["width_usd"]),
                max_loss_usd=float(r["max_loss_usd"]),
                short_fee_rate=float(r["short_fee_rate"]),
                long_fee_rate=float(r["long_fee_rate"]),
            )
            for r in rows
        ]

    def all_spreads(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM spreads ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def latest_telemetry(self) -> list[dict]:
        rows = self._db.execute(
            """SELECT t.* FROM telemetry t
               INNER JOIN (
                   SELECT underlying, MAX(bar_ts) AS max_bar
                   FROM telemetry GROUP BY underlying
               ) m ON t.underlying = m.underlying AND t.bar_ts = m.max_bar
               ORDER BY t.underlying"""
        ).fetchall()
        return [dict(r) for r in rows]

    def telemetry_summary(self) -> dict:
        row = self._db.execute(
            """SELECT
                   COUNT(DISTINCT bar_ts) AS bars,
                   MIN(bar_ts) AS first_bar_ts,
                   MAX(bar_ts) AS last_bar_ts,
                   SUM(CASE WHEN signal != 'FLAT' THEN 1 ELSE 0 END) AS signals,
                   SUM(CASE WHEN action = 'OPENED' THEN 1 ELSE 0 END) AS opens,
                   SUM(CASE WHEN action = 'LOW_VRP' THEN 1 ELSE 0 END) AS low_vrp,
                   SUM(CASE WHEN action = 'NO_SPREAD_QUOTE' THEN 1 ELSE 0 END) AS no_quote,
                   SUM(CASE WHEN action LIKE 'BLOCKED:%' THEN 1 ELSE 0 END) AS blocked
               FROM telemetry"""
        ).fetchone()
        bars = int(row["bars"] or 0) if row else 0
        first_ts = int(row["first_bar_ts"]) if row and row["first_bar_ts"] is not None else None
        last_ts = int(row["last_bar_ts"]) if row and row["last_bar_ts"] is not None else None
        span_days = ((last_ts - first_ts) / 86400.0) if (first_ts is not None and last_ts is not None) else 0.0
        return {
            "bars": bars,
            "first_bar_ts": first_ts,
            "last_bar_ts": last_ts,
            "span_days": span_days,
            "signals": int(row["signals"] or 0) if row else 0,
            "opens": int(row["opens"] or 0) if row else 0,
            "low_vrp": int(row["low_vrp"] or 0) if row else 0,
            "no_quote": int(row["no_quote"] or 0) if row else 0,
            "blocked": int(row["blocked"] or 0) if row else 0,
        }

    def realized_pnl(self, since_ts: int = 0) -> float:
        row = self._db.execute(
            "SELECT COALESCE(SUM(realized_pnl_usd), 0.0) FROM spreads "
            "WHERE status = 'SETTLED' AND settle_ts >= ?",
            (since_ts,),
        ).fetchone()
        return float(row[0]) if row else 0.0

    def day_open(self, day_start: int) -> float | None:
        row = self._db.execute(
            "SELECT equity FROM day_open WHERE day_start = ?", (day_start,)
        ).fetchone()
        return None if row is None else float(row[0])

    def record_day_open(self, day_start: int, equity: float) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute(
                "INSERT OR IGNORE INTO day_open (day_start, equity) VALUES (?, ?)",
                (day_start, equity),
            )

    def high_water(self, capital_usd: float, equity: float) -> float:
        rows = self._db.execute(
            "SELECT realized_pnl_usd FROM spreads WHERE status = 'SETTLED' ORDER BY settle_ts, id"
        ).fetchall()
        bal = capital_usd
        peak = capital_usd
        for r in rows:
            bal += float(r[0])
            if bal > peak:
                peak = bal
        row = self._db.execute(
            "SELECT value FROM meta WHERE key = 'high_water_usd'"
        ).fetchone()
        stored = float(row[0]) if row else capital_usd
        hwm = max(peak, stored, equity)
        if hwm > stored or row is None:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                self._db.execute(
                    "INSERT INTO meta (key, value) VALUES ('high_water_usd', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (hwm,),
                )
        return hwm

    def record_open(
        self,
        quote: SpreadQuote,
        sig: F1Signal,
        contracts: int,
        entry_ts: int,
        max_open_per_underlying: int = 1,
    ) -> int:
        if contracts <= 0:
            raise ValueError(f"contracts must be positive: {contracts}")
        if quote.short_symbol == quote.long_symbol:
            raise ValueError("short and long symbols must differ")
        if quote.net_credit_1c <= 0 or quote.max_loss_1c <= 0:
            raise ValueError("spread must have positive net credit and max loss")

        gross_credit_usd = quote.gross_credit_1c * contracts
        entry_fees_usd = quote.entry_fees_1c * contracts
        net_credit_usd = quote.net_credit_1c * contracts
        width_usd = quote.width_1c * contracts
        max_loss_usd = quote.max_loss_1c * contracts

        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            cur_open = self._db.execute(
                "SELECT COUNT(*) FROM spreads WHERE status = 'OPEN' AND underlying = ?",
                (quote.underlying,),
            ).fetchone()[0]
            if int(cur_open) >= max_open_per_underlying:
                raise ValueError(
                    f"already holds {cur_open} OPEN F1 spread(s) on {quote.underlying}"
                )
            cur = self._db.execute(
                """INSERT INTO spreads (
                    mode, status, underlying, spread_type, expiry_ts, entry_ts, entry_bar_ts,
                    short_symbol, short_strike, short_delta, short_iv, short_bid, short_ask,
                    short_half_spread, short_fee_rate,
                    long_symbol, long_strike, long_delta, long_iv, long_bid, long_ask,
                    long_half_spread, long_fee_rate,
                    contracts, contract_value, entry_spot, entry_dte,
                    entry_st_dir, entry_f8, entry_fz, entry_har_rv, entry_atm_iv, entry_vrp,
                    gross_credit_usd, entry_fees_usd, net_credit_usd, width_usd, max_loss_usd,
                    credit_width_ratio
                ) VALUES (
                    'paper', 'OPEN', ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )""",
                (
                    quote.underlying,
                    quote.spread_type,
                    quote.expiry_ts,
                    entry_ts,
                    sig.bar_ts,
                    quote.short_symbol,
                    quote.short_strike,
                    quote.short_delta,
                    quote.short_iv,
                    quote.short_bid,
                    quote.short_ask,
                    quote.short_half_spread,
                    quote.short_fee_rate,
                    quote.long_symbol,
                    quote.long_strike,
                    quote.long_delta,
                    quote.long_iv,
                    quote.long_bid,
                    quote.long_ask,
                    quote.long_half_spread,
                    quote.long_fee_rate,
                    contracts,
                    quote.contract_value,
                    quote.spot,
                    quote.dte,
                    sig.st_dir,
                    sig.f8,
                    sig.fz,
                    sig.har_rv,
                    float(sig.atm_iv or 0.0),
                    float(sig.vrp or 0.0),
                    gross_credit_usd,
                    entry_fees_usd,
                    net_credit_usd,
                    width_usd,
                    max_loss_usd,
                    quote.credit_width_ratio,
                ),
            )
            return int(cur.lastrowid)

    def record_settle(
        self,
        spread_id: int,
        settle_ts: int,
        settle_spot: float | None,
        short_payoff: float,
        long_payoff: float,
        settlement_debit_usd: float,
        settlement_fees_usd: float,
        realized_pnl_usd: float,
        ret_on_risk: float,
    ) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            cur = self._db.execute(
                """UPDATE spreads SET
                    status = 'SETTLED',
                    settle_ts = ?,
                    settle_spot = ?,
                    short_payoff = ?,
                    long_payoff = ?,
                    settlement_debit_usd = ?,
                    settlement_fees_usd = ?,
                    realized_pnl_usd = ?,
                    ret_on_risk = ?
                   WHERE id = ? AND status = 'OPEN'""",
                (
                    settle_ts,
                    settle_spot,
                    short_payoff,
                    long_payoff,
                    settlement_debit_usd,
                    settlement_fees_usd,
                    realized_pnl_usd,
                    ret_on_risk,
                    spread_id,
                ),
            )
            if cur.rowcount != 1:
                raise ValueError(f"spread {spread_id} is not OPEN")

    def record_telemetry(
        self,
        sig: F1Signal,
        action: str,
        equity_usd: float | None,
        open_count: int,
        now_ts: int,
    ) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute(
                """INSERT INTO telemetry (
                    ts, bar_ts, underlying, spot, st_dir, f8, fz,
                    rv1, rv7, rv30, har_rv, atm_iv, atm_iv_n, vrp,
                    signal, action, equity_usd, open_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bar_ts, underlying) DO UPDATE SET
                    ts = excluded.ts,
                    spot = excluded.spot,
                    atm_iv = excluded.atm_iv,
                    atm_iv_n = excluded.atm_iv_n,
                    vrp = excluded.vrp,
                    signal = excluded.signal,
                    action = CASE
                        WHEN telemetry.action = 'OPENED' THEN 'OPENED'
                        ELSE excluded.action
                    END,
                    equity_usd = excluded.equity_usd,
                    open_count = excluded.open_count""",
                (
                    now_ts,
                    sig.bar_ts,
                    sig.underlying,
                    sig.spot,
                    sig.st_dir,
                    sig.f8,
                    sig.fz,
                    sig.rv1,
                    sig.rv7,
                    sig.rv30,
                    sig.har_rv,
                    sig.atm_iv,
                    sig.atm_iv_n,
                    sig.vrp,
                    sig.signal,
                    action,
                    equity_usd,
                    open_count,
                ),
            )


def closed_funding_bars(perp: str, asof: int, f1_cfg: dict) -> list[dict]:
    """Fetch and cache closed 1h FUNDING:{perp} bars once per closed hour."""
    bar_s = 3600
    end = asof - asof % bar_s
    cached = _funding_bars_cache.get(perp)
    if cached and cached[0] == end:
        return cached[1]
    need_h = int(f1_cfg.get("funding_mean_hours", 8)) + int(
        f1_cfg.get("funding_z_window_hours", 168)
    ) + 48
    start = end - need_h * bar_s
    q = urllib.parse.urlencode(
        {
            "resolution": "1h",
            "symbol": f"FUNDING:{perp}",
            "start": start,
            "end": end,
        }
    )
    rows = delta_data.fetch(f"/v2/history/candles?{q}", tries=2)
    done = sorted(
        (r for r in rows if r["time"] + bar_s <= end),
        key=lambda r: r["time"],
    )
    if done and int(done[-1]["time"]) >= end - bar_s:
        _funding_bars_cache[perp] = (end, done)
    return done


def _fetch_settlement_payoff(symbol: str) -> float | None:
    """Fetch Delta India's published option settlement payoff (per unit of underlying).

    On Delta India /v2/products/{symbol}, an expired option's `settlement_price` is
    the option's own intrinsic payoff per 1 unit of underlying (0.0 for OTM,
    |settle_index - strike| for ITM), NOT the underlying index price.
    Matches harness.py:_settlement_details().
    """
    rec = delta_data.fetch(f"/v2/products/{symbol}", tries=1)
    if not isinstance(rec, dict) or rec.get("settlement_price") is None:
        return None
    price = float(rec["settlement_price"])
    if not (math.isfinite(price) and price >= 0):
        raise ValueError(f"bad settlement_price for {symbol}: {rec['settlement_price']!r}")
    return price


def settle_expired_spreads(
    ledger: F1PaperLedger,
    now_ts: int,
    f1_cfg: dict,
    settlement_fetcher=None,
) -> int:
    """Settle any expired OPEN paper credit spreads using Delta's published option payoffs.

    Waits until BOTH short and long option legs have published `settlement_price`
    (option payoff per unit of underlying) on Delta India. Exact cash settlement:
      - OTM leg (payoff == 0): $0 debit, $0 fee.
      - ITM leg (payoff > 0): exact payoff debit + Delta settlement fee (notional
        calculated at exact implied settlement index `strike +/- payoff`, capped at
        3.5% of payoff, + 18% GST).
    """
    fetcher = settlement_fetcher or _fetch_settlement_payoff
    gst_rate = float(f1_cfg.get("gst_rate", 0.18))
    settled_count = 0

    for sp in ledger.open_spreads():
        if now_ts < sp.expiry_ts:
            continue
        short_payoff: float | None = None
        long_payoff: float | None = None
        err_msg: str | None = None
        try:
            short_payoff = fetcher(sp.short_symbol)
            long_payoff = fetcher(sp.long_symbol)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        if short_payoff is None or long_payoff is None:
            if now_ts - _unsettled_logged.get(sp.id, -3600) >= 3600:
                _unsettled_logged[sp.id] = now_ts
                log.warning(
                    "F1 spread #%d (%s %s/%s) expired; venue settlement payoff pending (%s)",
                    sp.id,
                    sp.underlying,
                    sp.short_symbol,
                    sp.long_symbol,
                    err_msg or "not published yet",
                )
            continue

        is_call = sp.spread_type == "CALL_SPREAD"
        # Reconstruct exact venue settlement index when either leg expires ITM
        # (identical to harness.py: `strike + payoff if is_call else strike - payoff`).
        settle_spot: float | None = None
        if short_payoff > 0:
            settle_spot = (
                sp.short_strike + short_payoff
                if is_call
                else max(0.0, sp.short_strike - short_payoff)
            )
        elif long_payoff > 0:
            settle_spot = (
                sp.long_strike + long_payoff
                if is_call
                else max(0.0, sp.long_strike - long_payoff)
            )
        settlement_debit_usd = (
            (short_payoff - long_payoff) * sp.contracts * sp.contract_value
        )
        short_fee = (
            fee_usd_gst(
                settle_spot if settle_spot is not None else sp.short_strike,
                sp.contracts,
                sp.contract_value,
                short_payoff,
                sp.short_fee_rate,
                gst_rate,
            )
            if short_payoff > 0
            else 0.0
        )
        long_fee = (
            fee_usd_gst(
                settle_spot if settle_spot is not None else sp.long_strike,
                sp.contracts,
                sp.contract_value,
                long_payoff,
                sp.long_fee_rate,
                gst_rate,
            )
            if long_payoff > 0
            else 0.0
        )
        settlement_fees_usd = short_fee + long_fee
        realized_pnl_usd = sp.net_credit_usd - settlement_debit_usd - settlement_fees_usd
        ret_on_risk = realized_pnl_usd / sp.max_loss_usd if sp.max_loss_usd > 0 else 0.0

        ledger.record_settle(
            spread_id=sp.id,
            settle_ts=now_ts,
            settle_spot=settle_spot,
            short_payoff=short_payoff,
            long_payoff=long_payoff,
            settlement_debit_usd=settlement_debit_usd,
            settlement_fees_usd=settlement_fees_usd,
            realized_pnl_usd=realized_pnl_usd,
            ret_on_risk=ret_on_risk,
        )
        settled_count += 1
        settle_s = f"{settle_spot:.2f}" if settle_spot is not None else "OTM"
        log.info(
            "F1 PAPER SETTLE #%d %s %s %s/%s x%d settle=%s payoffs=%.2f/%.2f debit=$%.2f fees=$%.2f pnl=$%+.2f (%+.1f%% of risk)",
            sp.id,
            sp.underlying,
            sp.spread_type,
            sp.short_symbol,
            sp.long_symbol,
            sp.contracts,
            settle_s,
            short_payoff,
            long_payoff,
            settlement_debit_usd,
            settlement_fees_usd,
            realized_pnl_usd,
            ret_on_risk * 100.0,
        )
    return settled_count


def unrealized_pnl(
    open_spreads: list[OpenSpread],
    by_symbol: dict[str, dict],
) -> float | None:
    """Mark-to-market unrealized P&L on OPEN paper credit spreads."""
    total = 0.0
    for sp in open_spreads:
        st = by_symbol.get(sp.short_symbol)
        lt = by_symbol.get(sp.long_symbol)
        if st is None or lt is None:
            return None
        sq = strategy.quote(st)
        lq = strategy.quote(lt)
        if sq is not None and lq is not None:
            # Cost to close now: buy back short at ask, sell long at bid.
            close_debit = max(0.0, sq[1] - lq[0]) * sp.contracts * sp.contract_value
        else:
            sm = _num_nonneg(st.get("mark_price"))
            lm = _num_nonneg(lt.get("mark_price"))
            if sm is None or lm is None:
                return None
            close_debit = max(0.0, sm - lm) * sp.contracts * sp.contract_value
        # Defined-risk vertical spread: debit cannot exceed strike width.
        close_debit = min(close_debit, sp.width_usd)
        total += sp.net_credit_usd - close_debit
    return total


def f1_risk_block(
    f1_cfg: dict,
    ledger: F1PaperLedger,
    equity: float,
    now_ts: int,
) -> str | None:
    """Check paper HALT files, F1 daily loss cap, and F1 max drawdown."""
    paper_halt = os.path.join(delta_data.DATA, "HALT_paper")
    if os.path.exists(HALT_FILE) or os.path.exists(paper_halt):
        return "HALT file present"

    capital = float(f1_cfg.get("capital_usd", 588.24))
    mark = ledger.high_water(capital, equity)

    day_start = now_ts - now_ts % 86400
    baseline = ledger.day_open(day_start)
    if baseline is None:
        has_overnight = any(sp.entry_ts < day_start for sp in ledger.open_spreads())
        if has_overnight:
            baseline = equity
            ledger.record_day_open(day_start, baseline)
        else:
            today_realized = ledger.realized_pnl(since_ts=day_start)
            carried = ledger.realized_pnl() - today_realized
            baseline = capital + carried

    daily_loss_pct = float(f1_cfg.get("daily_loss_pct", 0.05))
    max_dd_pct = float(f1_cfg.get("max_drawdown_pct", 0.20))

    if baseline > 0 and equity <= baseline * (1.0 - daily_loss_pct):
        return f"F1 daily loss stop ({1.0 - equity / baseline:.1%} below day open {baseline:.2f})"
    if mark > 0 and equity <= mark * (1.0 - max_dd_pct):
        return f"F1 drawdown halt ({1.0 - equity / mark:.1%} below high-water {mark:.2f})"
    return None


def cycle(
    cfg: dict,
    snap: dict,
    products: dict[str, dict],
    perp_bars_by_und: dict[str, list[dict]],
    ledger: F1PaperLedger,
    now_ts: int,
    *,
    entries: bool = True,
    funding_bars_by_und: dict[str, list[dict]] | None = None,
    settlement_fetcher=None,
) -> list[dict]:
    """Run one strictly paper/shadow F1 cycle on a fresh snapshot."""
    f1_cfg = cfg.get("f1_shadow") or {}
    if not f1_cfg.get("enabled", False):
        return []
    if not f1_cfg.get("paper_only", True) or os.environ.get("DELTA_LIVE_TRADING") == "YES":
        raise RuntimeError("f1_shadow is strictly paper/shadow-only; refusing live execution")

    # 1. Always settle expired spreads even if quotes are stale or halted.
    settle_expired_spreads(ledger, now_ts, f1_cfg, settlement_fetcher=settlement_fetcher)

    tickers = snap.get("tickers") or []
    newest_tick_ts = max(
        (int(t.get("timestamp") or 0) // 1_000_000 for t in tickers),
        default=0,
    )
    snap_ts = int(snap.get("ts") or 0)
    asof = min(snap_ts, newest_tick_ts) if newest_tick_ts else snap_ts
    max_age = int(f1_cfg.get("max_data_age_s", cfg.get("max_data_age_s", 180)))
    if now_ts - asof > max_age:
        return []

    by_symbol = {t["symbol"]: t for t in tickers if "symbol" in t}
    open_list = ledger.open_spreads()
    capital = float(f1_cfg.get("capital_usd", 588.24))
    unrl = unrealized_pnl(open_list, by_symbol)
    equity = (capital + ledger.realized_pnl() + unrl) if unrl is not None else None

    blocked: str | None = None
    if not entries:
        blocked = "entries disabled"
    elif equity is None:
        blocked = "open F1 spread unmarked"
    else:
        blocked = f1_risk_block(f1_cfg, ledger, equity, now_ts)

    max_open = int(f1_cfg.get("max_open_per_underlying", 1))
    risk_pct = float(f1_cfg.get("risk_per_trade_pct", 0.02))
    events: list[dict] = []

    for und, perp in cfg["underlyings"].items():
        p_bars = perp_bars_by_und.get(und)
        if not p_bars:
            continue
        if funding_bars_by_und is not None:
            f_bars = funding_bars_by_und.get(und) or []
        else:
            try:
                f_bars = closed_funding_bars(perp, asof, f1_cfg)
            except Exception:
                log.exception("F1 funding candles failed for %s (%s)", und, perp)
                continue

        sig = evaluate_signal(und, p_bars, f_bars, tickers, products, now_ts, f1_cfg)
        if sig is None:
            continue

        open_und = [sp for sp in open_list if sp.underlying == und]
        max_sig_age_s = int(f1_cfg.get("max_signal_age_min", cfg.get("max_signal_age_min", 15))) * 60
        bar_end_ts = sig.bar_ts + 3600
        action = "FLAT"

        if len(open_und) >= max_open:
            action = "HOLDING"
        elif sig.signal == "FLAT":
            action = sig.reason.upper()
        elif blocked is not None:
            action = f"BLOCKED:{blocked}"
        elif now_ts - bar_end_ts > max_sig_age_s:
            action = "STALE_SIGNAL"
        else:
            # Entry trigger fired on an unencumbered underlying!
            assert equity is not None
            quote = select_friday_spread(
                tickers,
                products,
                und,
                sig.signal,
                now_ts,
                min_quote_ts=max(sig.bar_ts + 3600 - 10, now_ts - max_age),
                f1_cfg=f1_cfg,
            )
            if quote is None:
                action = "NO_SPREAD_QUOTE"
            else:
                risk_budget = equity * risk_pct
                raw_c = int(risk_budget // quote.max_loss_1c)
                contracts = min(
                    raw_c,
                    int(quote.short_bid_size),
                    int(quote.long_ask_size),
                )
                if contracts < 1:
                    action = "INSUFFICIENT_RISK_BUDGET"
                    log.info(
                        "F1 PAPER SKIP %s %s: max_loss_1c=$%.2f > risk_budget=$%.2f (or top-book sz short=%.0f long=%.0f)",
                        und,
                        sig.signal,
                        quote.max_loss_1c,
                        risk_budget,
                        quote.short_bid_size,
                        quote.long_ask_size,
                    )
                else:
                    sp_id = ledger.record_open(
                        quote,
                        sig,
                        contracts,
                        entry_ts=now_ts,
                        max_open_per_underlying=max_open,
                    )
                    action = "OPENED"
                    open_list = ledger.open_spreads()
                    events.append(
                        {
                            "event": "OPENED",
                            "id": sp_id,
                            "underlying": und,
                            "spread_type": quote.spread_type,
                            "short_symbol": quote.short_symbol,
                            "long_symbol": quote.long_symbol,
                            "contracts": contracts,
                            "net_credit_usd": quote.net_credit_1c * contracts,
                            "max_loss_usd": quote.max_loss_1c * contracts,
                        }
                    )
                    exp_str = datetime.fromtimestamp(
                        quote.expiry_ts, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%MZ")
                    log.info(
                        "F1 PAPER ENTRY #%d %s %s exp=%s (%.1fd) SHORT %s @%.2f (d=%.2f hsp=%.2f%%) / "
                        "LONG %s @%.2f (d=%.2f hsp=%.2f%%) x%d | net_cr=$%.2f (%.1f%% of $%.2f width) "
                        "max_loss=$%.2f | fz=%+.2f st=%+d vrp=%.2f",
                        sp_id,
                        und,
                        quote.spread_type,
                        exp_str,
                        quote.dte,
                        quote.short_symbol,
                        quote.short_bid,
                        quote.short_delta,
                        quote.short_half_spread * 100.0,
                        quote.long_symbol,
                        quote.long_ask,
                        quote.long_delta,
                        quote.long_half_spread * 100.0,
                        contracts,
                        quote.net_credit_1c * contracts,
                        quote.credit_width_ratio * 100.0,
                        quote.width_1c * contracts,
                        quote.max_loss_1c * contracts,
                        sig.fz,
                        sig.st_dir,
                        float(sig.vrp or 0.0),
                    )

        ledger.record_telemetry(
            sig,
            action=action,
            equity_usd=equity,
            open_count=len(open_list),
            now_ts=now_ts,
        )

        # Log concise hourly telemetry once per (bar_ts, action) transition.
        state_key = (sig.bar_ts, action)
        if _last_logged_state.get(und) != state_key:
            _last_logged_state[und] = state_key
            iv_s = f"{sig.atm_iv:.3f}(n={sig.atm_iv_n})" if sig.atm_iv is not None else "n/a"
            vrp_s = f"{sig.vrp:.3f}" if sig.vrp is not None else "n/a"
            eq_s = f"${equity:.2f}" if equity is not None else "unmarked"
            log.info(
                "F1 SHADOW %s spot=%.2f st=%+d f8=%+.6f fz=%+.2f har=%.3f iv=%s vrp=%s sig=%s act=%s eq=%s open=%d",
                und,
                sig.spot,
                sig.st_dir,
                sig.f8,
                sig.fz,
                sig.har_rv,
                iv_s,
                vrp_s,
                sig.signal,
                action,
                eq_s,
                len(open_list),
            )
    return events


def report(cfg: dict, ledger: F1PaperLedger) -> None:
    """Log F1 Rung 3 Paper/Shadow status, settled performance, and latest telemetry."""
    f1_cfg = cfg.get("f1_shadow") or {}
    capital = float(f1_cfg.get("capital_usd", 588.24))
    spreads = ledger.all_spreads()
    open_sp = [s for s in spreads if s["status"] == "OPEN"]
    settled = [s for s in spreads if s["status"] == "SETTLED"]
    wins = sum(1 for s in settled if float(s["realized_pnl_usd"] or 0.0) > 0)
    tot_pnl = sum(float(s["realized_pnl_usd"] or 0.0) for s in settled)
    mean_ror = (
        f"{statistics.mean(float(s['ret_on_risk']) for s in settled) * 100.0:+.2f}%"
        if settled
        else "n/a"
    )
    log.info(
        "f1_shadow (paper-only): settled=%d wins=%d pnl=$%+.2f equity_realized=$%.2f mean_ret_on_risk=%s open=%d",
        len(settled),
        wins,
        tot_pnl,
        capital + tot_pnl,
        mean_ror,
        len(open_sp),
    )
    tsum = ledger.telemetry_summary()
    target_days = float(f1_cfg.get("rung3_min_days", 30.0))
    first_s = (
        datetime.fromtimestamp(tsum["first_bar_ts"], tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        if tsum["first_bar_ts"] is not None
        else "n/a"
    )
    last_s = (
        datetime.fromtimestamp(tsum["last_bar_ts"], tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        if tsum["last_bar_ts"] is not None
        else "n/a"
    )
    log.info(
        "  RUNG3_PROGRESS span=%.2f/%.0fd (%s .. %s) bars=%d signals=%d opens=%d low_vrp=%d no_quote=%d blocked=%d",
        tsum["span_days"],
        target_days,
        first_s,
        last_s,
        tsum["bars"],
        tsum["signals"],
        tsum["opens"],
        tsum["low_vrp"],
        tsum["no_quote"],
        tsum["blocked"],
    )
    for sp in open_sp:
        exp_s = datetime.fromtimestamp(int(sp["expiry_ts"]), tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%MZ"
        )
        log.info(
            "  OPEN #%d %s %s exp=%s %s/%s x%d net_cr=$%.2f max_loss=$%.2f (entry fz=%+.2f st=%+d vrp=%.2f)",
            sp["id"],
            sp["underlying"],
            sp["spread_type"],
            exp_s,
            sp["short_symbol"],
            sp["long_symbol"],
            sp["contracts"],
            sp["net_credit_usd"],
            sp["max_loss_usd"],
            sp["entry_fz"],
            sp["entry_st_dir"],
            sp["entry_vrp"],
        )
    for row in ledger.latest_telemetry():
        bar_s = datetime.fromtimestamp(int(row["bar_ts"]), tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%MZ"
        )
        iv_s = f"{row['atm_iv']:.3f}" if row["atm_iv"] is not None else "n/a"
        vrp_s = f"{row['vrp']:.3f}" if row["vrp"] is not None else "n/a"
        log.info(
            "  TELEM %s bar=%s spot=%.2f st=%+d fz=%+.2f har=%.3f iv=%s vrp=%s sig=%s act=%s",
            row["underlying"],
            bar_s,
            row["spot"],
            row["st_dir"],
            row["fz"],
            row["har_rv"],
            iv_s,
            vrp_s,
            row["signal"],
            row["action"],
        )
