#!/usr/bin/env python3
"""Pure, Deterministic Strategy Engine for Frozen Crypto Weekly VRP Iron Condors.

STRICTLY PURE / ZERO-I/O / ZERO BROKER CODE:
- Exact frozen parameters from `PREREGISTRATION_CRYPTO.md` (zero post-hoc tuning).
- Evaluates two pre-registered structural strategies side-by-side on live Delta India quotes:
  1. `IC7_UNCOND`: Zero-parameter Weekly Friday 22d/8d Delta-Neutral Iron Condor
     (5.7y 6/6 positive years, PF 1.29..1.56, SR 1.11..1.94, DSR 0.967..0.999).
  2. `IC7_VRP_GATE`: VRP-gated Weekly Friday 22d/8d Delta-Neutral Iron Condor
     (`VRP = ATM_IV / HAR_RV >= 1.25` AND `DVOL_z60 < +1.25`, 6/6 positive years, MaxDD 6.4%).
- Exact Delta Exchange India fee model (`min(0.0001 * spot, 0.035 * prem) * 1.18`, 18% GST)
  and Friday 12:00 UTC European cash settlement.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Frozen Strategy Constants (Locked in PREREGISTRATION_CRYPTO.md — Zero Tuning)
MODE = "SHADOW_ONLY"
UNDERLYINGS = ("BTC", "ETH")
CONTRACT_VALUE = {"BTC": 0.001, "ETH": 0.01}
STRATEGIES = ("IC7_UNCOND", "IC7_VRP_GATE")

# Expiry & Strike Targets (Matches PREREGISTRATION_CRYPTO.md & live Delta Friday expiries)
MIN_DTE_DAYS = 5.0
MAX_DTE_DAYS = 12.5
TARGET_DTE_DAYS = 7.0
SHORT_DELTA_TARGET = 0.22
SHORT_DELTA_MIN = 0.14
SHORT_DELTA_MAX = 0.30
WING_DELTA_TARGET = 0.08
WING_DELTA_MIN = 0.03
WING_DELTA_MAX = 0.14

# VRP Gate Parameters (for IC7_VRP_GATE / X3_VRP_IronCondor_7d)
VRP_GATE_MIN = 1.25
VRP_GATE_IV_FLOOR = 0.25
VRP_GATE_MAX_DVOL_Z60 = 1.25

# Microstructure & Liquidity Guardrails
MAX_SHORT_HALF_SPREAD_PCT = 3.5   # Reject broken/illiquid 22d quotes (>3.5% half-spread)
MAX_WING_HALF_SPREAD_PCT = 6.0    # Reject broken/illiquid 8d quotes (>6.0% half-spread)
MIN_CREDIT_WIDTH_RATIO = 0.04     # Minimum net credit >= 4.0% of wing width

# Delta Exchange India Exact Fee Model (with 18% GST)
FEE_NOTIONAL_RATE = 0.0001
FEE_PREMIUM_CAP_RATE = 0.035
GST_RATE = 0.18

# Phase 1 Calibrated Live Delta India Half-Spread Benchmarks (BTC / ETH)
MODEL_HALF_SPREAD = {
    "BTC": {"short": 0.0065, "wing": 0.0115},
    "ETH": {"short": 0.0107, "wing": 0.0195},
}


def delta_fee_usd(spot: float, premium: float, contract_value: float, contracts: int = 1) -> float:
    """Exact Delta Exchange India option fee per leg including 18% GST."""
    if spot <= 0.0 or premium <= 0.0 or contracts <= 0:
        return 0.0
    per_unit = min(FEE_NOTIONAL_RATE * spot, FEE_PREMIUM_CAP_RATE * premium) * (1.0 + GST_RATE)
    return float(per_unit * contract_value * contracts)


def classify_slippage_regime(real_slip_usd: float, model_live_usd: float, model_harsh2x_usd: float) -> str:
    if model_live_usd <= 0.0 or real_slip_usd < 0.0:
        return "NO_DATA"
    if real_slip_usd <= model_live_usd:
        return "BELOW_LIVE_DELTA"
    if model_harsh2x_usd > 0.0 and real_slip_usd <= model_harsh2x_usd:
        return "LIVE_TO_HARSH2X"
    return "ABOVE_HARSH2X"


def parse_delta_symbol(symbol: str) -> tuple[str, str, float, dt.datetime] | None:
    """Parse Delta option symbol like `C-BTC-50000-181226` -> (opt_type, asset, strike, expiry_utc)."""
    parts = str(symbol).split("-")
    if len(parts) != 4:
        return None
    opt_type, asset, k_str, exp_str = parts
    if opt_type not in ("C", "P") or asset not in CONTRACT_VALUE:
        return None
    try:
        strike = float(k_str)
        exp_dt = dt.datetime.strptime(exp_str, "%d%m%y").replace(
            hour=12, minute=0, second=0, tzinfo=dt.timezone.utc
        )
    except ValueError:
        return None
    if strike <= 0.0:
        return None
    return opt_type, asset, strike, exp_dt


def is_friday_expiry(exp_dt: dt.datetime) -> bool:
    return exp_dt.weekday() == 4 and exp_dt.hour == 12


@dataclass(frozen=True)
class CausalVolRegime:
    asset: str
    as_of_ts: int
    dvol: float
    har_rv: float
    rv1: float
    rv7: float
    rv30: float
    dvol_z60: float
    atm_iv_live: float | None
    iv_to_dvol_ratio: float | None
    vrp_live: float
    vrp_gate_passed: bool
    reason: str


def compute_causal_vol_regime(
    asset: str,
    snap_ts: int,
    ts_arr: np.ndarray,
    closes: np.ndarray,
    dvol_arr: np.ndarray,
    atm_iv_live: float | None = None,
) -> CausalVolRegime | None:
    """Strictly causal Corsi HAR-RV (24h/168h/720h) + 60d DVOL z-score using only bars with ts <= snap_ts."""
    if len(ts_arr) < 1500:
        return None
    idx = int(np.searchsorted(ts_arr, snap_ts, side="right")) - 1
    if idx < 1440:
        return None
    c_win = closes[idx - 720 : idx + 1]
    if len(c_win) < 721 or not np.all(np.isfinite(c_win)) or np.any(c_win <= 0.0):
        return None
    lrets = np.diff(np.log(c_win))
    ann = math.sqrt(365.0 * 24.0)
    rv1 = float(np.sqrt(np.mean(lrets[-24:] ** 2)) * ann)
    rv7 = float(np.sqrt(np.mean(lrets[-168:] ** 2)) * ann)
    rv30 = float(np.sqrt(np.mean(lrets[-720:] ** 2)) * ann)
    har_rv = float(0.35 * rv1 + 0.40 * rv7 + 0.25 * rv30)

    d_win = dvol_arr[idx - 1439 : idx + 1]
    finite_d = d_win[np.isfinite(d_win)]
    if len(finite_d) < 720 or not np.isfinite(dvol_arr[idx]):
        return None
    dvol = float(dvol_arr[idx])
    mu = float(np.mean(finite_d))
    sd = float(np.std(finite_d, ddof=1))
    z60 = float((dvol - mu) / sd) if sd > 1e-9 else 0.0

    iv_used = float(atm_iv_live) if (atm_iv_live is not None and math.isfinite(atm_iv_live) and atm_iv_live > 0.0) else dvol
    iv_ratio = round(float(atm_iv_live) / dvol, 4) if (atm_iv_live is not None and dvol > 1e-6) else None
    vrp = float(iv_used / max(har_rv, 0.10))

    iv_ok = iv_used >= VRP_GATE_IV_FLOOR
    vrp_ok = vrp >= VRP_GATE_MIN
    z_ok = z60 < VRP_GATE_MAX_DVOL_Z60
    passed = bool(iv_ok and vrp_ok and z_ok)
    if passed:
        reason = "PASS"
    elif not iv_ok:
        reason = "LOW_IV"
    elif not z_ok:
        reason = "VOL_SPIKE_Z60"
    else:
        reason = "LOW_VRP"

    return CausalVolRegime(
        asset=asset,
        as_of_ts=int(ts_arr[idx]),
        dvol=round(dvol, 5),
        har_rv=round(har_rv, 5),
        rv1=round(rv1, 5),
        rv7=round(rv7, 5),
        rv30=round(rv30, 5),
        dvol_z60=round(z60, 4),
        atm_iv_live=round(float(atm_iv_live), 5) if atm_iv_live is not None else None,
        iv_to_dvol_ratio=iv_ratio,
        vrp_live=round(vrp, 4),
        vrp_gate_passed=passed,
        reason=reason,
    )


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    asset: str
    opt_type: str       # "C" or "P"
    strike: float
    expiry_ts: int
    expiry_iso: str
    dte_days: float
    spot: float
    bid: float
    ask: float
    mid: float
    half_spread_pct: float
    iv: float
    abs_delta: float
    oi: float


@dataclass(frozen=True)
class SelectedLeg:
    role: str           # short_call, long_call, short_put, long_put
    symbol: str
    opt_type: str
    strike: float
    sign: int           # -1 short, +1 long
    bid: float
    ask: float
    mid: float
    fill_px: float
    iv: float
    abs_delta: float
    half_spread_pct: float
    model_half_spread_pct: float


@dataclass(frozen=True)
class IronCondorEntry:
    strategy_id: str
    asset: str
    entry_ts: int
    entry_day: str
    expiry_ts: int
    expiry_iso: str
    dte_days: float
    spot_entry: float
    contracts: int
    contract_value: float
    legs: tuple[SelectedLeg, ...]
    init_mid_credit_usd: float
    init_fill_credit_usd: float
    entry_fees_usd: float
    net_credit_usd: float
    wing_width_usd: float
    max_loss_usd: float
    credit_width_ratio: float
    entry_real_slip_usd: float
    model_live_slip_usd: float
    model_harsh2x_slip_usd: float
    slippage_regime: str
    atm_iv_live: float | None
    iv_to_dvol_ratio: float | None
    vrp_live: float | None
    dvol_z60: float | None


@dataclass(frozen=True)
class IronCondorSettlement:
    settle_ts: int
    settle_day: str
    spot_settle: float
    reason: str
    intrinsic_cost_usd: float
    settle_fees_usd: float
    realized_pnl_usd: float
    ret_on_risk: float


def parse_snapshot_quotes(snap: dict[str, Any], asset: str) -> tuple[int, float, list[OptionQuote]]:
    """Extract clean option quotes for `asset` from a Delta India snapshot dict."""
    ts = int(snap.get("ts") or 0)
    if ts <= 0:
        return 0, 0.0, []
    quotes: list[OptionQuote] = []
    spots: list[float] = []
    for item in snap.get("tickers") or []:
        sym = str(item.get("symbol") or "")
        parsed = parse_delta_symbol(sym)
        if parsed is None:
            continue
        opt_type, a_sym, strike, exp_dt = parsed
        if a_sym != asset:
            continue
        exp_ts = int(exp_dt.timestamp())
        dte = (exp_ts - ts) / 86400.0
        if dte <= 0.0:
            continue
        q = item.get("quotes") or {}
        g = item.get("greeks") or {}
        try:
            spot = float(item.get("spot_price") or g.get("spot") or 0.0)
            bid = float(q.get("best_bid") or 0.0)
            ask = float(q.get("best_ask") or 0.0)
            iv = float(q.get("mark_iv") or 0.0)
            if iv <= 0.0:
                biv = float(q.get("bid_iv") or 0.0)
                aiv = float(q.get("ask_iv") or 0.0)
                iv = 0.5 * (biv + aiv) if (biv > 0.0 and aiv > 0.0) else 0.0
            if iv > 5.0:
                iv /= 100.0
            ad = abs(float(g.get("delta") or 0.0))
            oi = float(item.get("oi") or 0.0)
        except (TypeError, ValueError):
            continue
        if spot > 0.0:
            spots.append(spot)
        if bid <= 0.0 or ask < bid or spot <= 0.0 or iv <= 0.05 or iv >= 3.0:
            continue
        mid = 0.5 * (bid + ask)
        hsp = 100.0 * (ask - bid) / (2.0 * mid)
        quotes.append(
            OptionQuote(
                symbol=sym,
                asset=asset,
                opt_type=opt_type,
                strike=strike,
                expiry_ts=exp_ts,
                expiry_iso=exp_dt.strftime("%Y-%m-%d"),
                dte_days=round(dte, 4),
                spot=spot,
                bid=bid,
                ask=ask,
                mid=mid,
                half_spread_pct=round(hsp, 4),
                iv=round(iv, 5),
                abs_delta=round(ad, 5),
                oi=oi,
            )
        )
    med_spot = float(np.median(spots)) if spots else 0.0
    return ts, med_spot, quotes


def extract_live_atm_iv(quotes: list[OptionQuote], target_exp_ts: int | None = None) -> float | None:
    """Median ATM IV (abs_delta in [0.42, 0.58]) for target expiry (or all 4-12.5d expiries)."""
    ivs: list[float] = []
    for q in quotes:
        if target_exp_ts is not None:
            if q.expiry_ts != target_exp_ts:
                continue
        else:
            if not (4.0 <= q.dte_days <= 12.5):
                continue
        if 0.42 <= q.abs_delta <= 0.58:
            ivs.append(q.iv)
    return float(np.median(ivs)) if ivs else None


def _pick_leg(
    cands: list[OptionQuote],
    target_delta: float,
    min_delta: float,
    max_delta: float,
    max_hsp: float,
    min_strike: float | None = None,
    max_strike: float | None = None,
) -> OptionQuote | None:
    filt = [
        q for q in cands
        if (min_delta <= q.abs_delta <= max_delta)
        and (q.half_spread_pct <= max_hsp)
        and (min_strike is None or q.strike > min_strike)
        and (max_strike is None or q.strike < max_strike)
    ]
    if not filt:
        return None
    return min(filt, key=lambda q: (abs(q.abs_delta - target_delta), q.half_spread_pct))


def select_weekly_ic(
    strategy_id: str,
    snap: dict[str, Any],
    asset: str,
    regime: CausalVolRegime | None = None,
    contracts: int = 1,
) -> tuple[IronCondorEntry | None, str]:
    """Select exact frozen Weekly Friday 22d/8d Iron Condor from a live Delta India snapshot."""
    ts, spot, quotes = parse_snapshot_quotes(snap, asset)
    if ts <= 0 or spot <= 0.0 or not quotes:
        return None, "NO_QUOTES"

    # Eligible Friday 12:00 UTC expiries strictly within [5.0, 12.5] DTE
    by_exp: dict[int, list[OptionQuote]] = {}
    for q in quotes:
        exp_dt = dt.datetime.fromtimestamp(q.expiry_ts, tz=dt.timezone.utc)
        if is_friday_expiry(exp_dt) and MIN_DTE_DAYS <= q.dte_days <= MAX_DTE_DAYS:
            by_exp.setdefault(q.expiry_ts, []).append(q)
    if not by_exp:
        return None, "NO_ELIGIBLE_FRIDAY_5_12D_EXPIRY"

    # Pick earliest eligible Friday expiry (matches PREREGISTRATION_CRYPTO.md)
    target_exp_ts = min(by_exp.keys())
    exp_quotes = by_exp[target_exp_ts]
    atm_iv = extract_live_atm_iv(exp_quotes, target_exp_ts=target_exp_ts)

    # Apply VRP Gate if IC7_VRP_GATE
    if strategy_id == "IC7_VRP_GATE":
        if regime is None:
            return None, "NO_VOL_REGIME"
        if not regime.vrp_gate_passed:
            return None, f"FILTERED_{regime.reason}"

    calls = [q for q in exp_quotes if q.opt_type == "C"]
    puts = [q for q in exp_quotes if q.opt_type == "P"]

    sc = _pick_leg(calls, SHORT_DELTA_TARGET, SHORT_DELTA_MIN, SHORT_DELTA_MAX, MAX_SHORT_HALF_SPREAD_PCT)
    sp = _pick_leg(puts, SHORT_DELTA_TARGET, SHORT_DELTA_MIN, SHORT_DELTA_MAX, MAX_SHORT_HALF_SPREAD_PCT)
    if sc is None or sp is None:
        return None, "MISSING_LIQUID_22D_SHORTS"
    if sp.strike >= sc.strike:
        return None, "INVALID_SHORT_STRIKE_ORDER"

    lc = _pick_leg(calls, WING_DELTA_TARGET, WING_DELTA_MIN, WING_DELTA_MAX, MAX_WING_HALF_SPREAD_PCT, min_strike=sc.strike)
    lp = _pick_leg(puts, WING_DELTA_TARGET, WING_DELTA_MIN, WING_DELTA_MAX, MAX_WING_HALF_SPREAD_PCT, max_strike=sp.strike)
    if lc is None or lp is None:
        return None, "MISSING_LIQUID_8D_WINGS"

    cval = CONTRACT_VALUE[asset]
    mhs = MODEL_HALF_SPREAD[asset]
    raw_legs = [
        ("short_call", sc, -1, mhs["short"]),
        ("long_call", lc, +1, mhs["wing"]),
        ("short_put", sp, -1, mhs["short"]),
        ("long_put", lp, +1, mhs["wing"]),
    ]

    selected: list[SelectedLeg] = []
    mid_cr_pts = 0.0
    fill_cr_pts = 0.0
    fees_usd = 0.0
    mod_live_slip_usd = 0.0
    for role, q, sgn, mh in raw_legs:
        fill_px = q.bid if sgn < 0 else q.ask
        mid_cr_pts += (-sgn) * q.mid
        fill_cr_pts += (-sgn) * fill_px
        fees_usd += delta_fee_usd(spot, fill_px, cval, contracts)
        mod_live_slip_usd += (q.mid * mh) * cval * contracts
        selected.append(
            SelectedLeg(
                role=role,
                symbol=q.symbol,
                opt_type=q.opt_type,
                strike=q.strike,
                sign=sgn,
                bid=q.bid,
                ask=q.ask,
                mid=q.mid,
                fill_px=fill_px,
                iv=q.iv,
                abs_delta=q.abs_delta,
                half_spread_pct=q.half_spread_pct,
                model_half_spread_pct=round(mh * 100.0, 4),
            )
        )

    init_mid_cr_usd = mid_cr_pts * cval * contracts
    init_fill_cr_usd = fill_cr_pts * cval * contracts
    net_cr_usd = init_fill_cr_usd - fees_usd
    wing_width_pts = max(lc.strike - sc.strike, sp.strike - lp.strike)
    wing_width_usd = wing_width_pts * cval * contracts
    if wing_width_usd <= 0.0 or net_cr_usd <= 0.0:
        return None, "NON_POSITIVE_NET_CREDIT"
    cr_ratio = net_cr_usd / wing_width_usd
    if cr_ratio < MIN_CREDIT_WIDTH_RATIO:
        return None, "CREDIT_WIDTH_BELOW_4PCT"
    max_loss_usd = wing_width_usd - net_cr_usd
    if max_loss_usd <= 0.0:
        return None, "INVALID_MAX_LOSS"

    real_slip_usd = max(0.0, init_mid_cr_usd - init_fill_cr_usd)
    mod_harsh_usd = 2.0 * mod_live_slip_usd
    slip_reg = classify_slippage_regime(real_slip_usd, mod_live_slip_usd, mod_harsh_usd)

    entry_day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    entry = IronCondorEntry(
        strategy_id=strategy_id,
        asset=asset,
        entry_ts=ts,
        entry_day=entry_day,
        expiry_ts=target_exp_ts,
        expiry_iso=sc.expiry_iso,
        dte_days=sc.dte_days,
        spot_entry=round(spot, 2),
        contracts=contracts,
        contract_value=cval,
        legs=tuple(selected),
        init_mid_credit_usd=round(init_mid_cr_usd, 4),
        init_fill_credit_usd=round(init_fill_cr_usd, 4),
        entry_fees_usd=round(fees_usd, 4),
        net_credit_usd=round(net_cr_usd, 4),
        wing_width_usd=round(wing_width_usd, 4),
        max_loss_usd=round(max_loss_usd, 4),
        credit_width_ratio=round(cr_ratio, 5),
        entry_real_slip_usd=round(real_slip_usd, 4),
        model_live_slip_usd=round(mod_live_slip_usd, 4),
        model_harsh2x_slip_usd=round(mod_harsh_usd, 4),
        slippage_regime=slip_reg,
        atm_iv_live=round(atm_iv, 5) if atm_iv is not None else None,
        iv_to_dvol_ratio=round(atm_iv / regime.dvol, 4) if (atm_iv is not None and regime is not None and regime.dvol > 1e-6) else None,
        vrp_live=regime.vrp_live if regime is not None else None,
        dvol_z60=regime.dvol_z60 if regime is not None else None,
    )
    return entry, "OK"


def settle_iron_condor_at_expiry(
    entry: IronCondorEntry,
    settle_ts: int,
    spot_settle: float,
) -> IronCondorSettlement:
    """Exact European Friday 12:00 UTC cash settlement (OTM expires at $0 with $0 fee)."""
    intr_cost_pts = 0.0
    settle_fees_usd = 0.0
    for leg in entry.legs:
        intr = max(0.0, spot_settle - leg.strike) if leg.opt_type == "C" else max(0.0, leg.strike - spot_settle)
        intr_cost_pts += (-leg.sign) * intr
        if intr > 0.0:
            settle_fees_usd += delta_fee_usd(spot_settle, intr, entry.contract_value, entry.contracts)
    intr_cost_usd = intr_cost_pts * entry.contract_value * entry.contracts
    realized_pnl_usd = entry.net_credit_usd - intr_cost_usd - settle_fees_usd
    # Enforce hard defined-risk cap (wing cap)
    realized_pnl_usd = max(-entry.max_loss_usd - settle_fees_usd, realized_pnl_usd)
    ror = max(-1.0, realized_pnl_usd / entry.max_loss_usd) if entry.max_loss_usd > 0.0 else 0.0
    settle_day = dt.datetime.fromtimestamp(settle_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    return IronCondorSettlement(
        settle_ts=settle_ts,
        settle_day=settle_day,
        spot_settle=round(spot_settle, 2),
        reason="EXPIRY_FRI_12UTC",
        intrinsic_cost_usd=round(intr_cost_usd, 4),
        settle_fees_usd=round(settle_fees_usd, 4),
        realized_pnl_usd=round(realized_pnl_usd, 4),
        ret_on_risk=round(ror, 5),
    )


def mark_open_iron_condor(
    entry: IronCondorEntry,
    snap: dict[str, Any],
) -> dict[str, Any] | None:
    """Live MTM snapshot of an open Iron Condor before Friday expiry (read-only telemetry)."""
    ts, spot, quotes = parse_snapshot_quotes(snap, entry.asset)
    if ts <= entry.entry_ts or spot <= 0.0:
        return None
    by_sym = {q.symbol: q for q in quotes}
    cur_mid_debit_pts = 0.0
    cur_fill_debit_pts = 0.0
    for leg in entry.legs:
        q = by_sym.get(leg.symbol)
        if q is None:
            return None
        cur_mid_debit_pts += (-leg.sign) * q.mid
        # Closing short buys at ask, closing long sells at bid
        close_px = q.ask if leg.sign < 0 else q.bid
        cur_fill_debit_pts += (-leg.sign) * close_px
    c_mult = entry.contract_value * entry.contracts
    mid_debit_usd = cur_mid_debit_pts * c_mult
    fill_debit_usd = cur_fill_debit_pts * c_mult
    unrl_mid_usd = entry.net_credit_usd - mid_debit_usd
    unrl_fill_usd = entry.net_credit_usd - fill_debit_usd
    return {
        "ts": ts,
        "spot": round(spot, 2),
        "dte_rem": round(max(0.0, (entry.expiry_ts - ts) / 86400.0), 3),
        "unrl_mid_usd": round(unrl_mid_usd, 4),
        "unrl_fill_usd": round(unrl_fill_usd, 4),
        "unrl_mid_ror_pct": round(100.0 * unrl_mid_usd / entry.max_loss_usd, 2) if entry.max_loss_usd > 0 else 0.0,
    }
