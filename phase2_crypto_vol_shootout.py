#!/usr/bin/env python3
"""Phase 2: Pre-Registered 5.7-Year Zero-Touch Crypto Volatility & Funding Shootout.

Strict adherence to PREREGISTRATION_CRYPTO.md:
- Zero parameter tuning, zero live code modified.
- 4 pre-registered hypotheses (K=4) + 2 null controls across 5.7y (2021-04..2026-12)
  on BTC + ETH using real hourly Deribit DVOL + Binance 1h Spot & 8h Funding.
- Exact 3.5y Zero-Touch Pre-Holdout (2021-04-01..2024-09-30) vs Discovery (2024-10-01..2026-12-09).
- 6 Stress Lenses (L1_LiveDelta_095x, L2_Harsh2x_088x, L3_FlatSmile_095x,
  L4_Delay4h_095x, L5_ZeroVRP_Adversarial, L6_LiveParity_103x).
- Real Friday 12:00 UTC European settlement, exact Delta Exchange India 18% GST fee model,
  and simultaneous BTC+ETH portfolio MaxDD & worst-month analysis.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/ubuntu/ovaiq-crypto")
BACKFILL = ROOT / "data_backfill"
sys.path.insert(0, str(ROOT))
import strategy as cstrat  # noqa: E402

HOURS_PER_YEAR = 365.0 * 24.0
SPLIT_TS = int(dt.datetime(2024, 10, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp())
START_TS = int(dt.datetime(2021, 4, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp())
GST_RATE = 0.18
FEE_RATE = 0.0001
RISK_PCT = 0.02  # 2% risk per trade on defined MaxLoss

# ─── Standalone Fast Black-76 Math ────────────────────────────────────────────


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = max(1e-12, min(1.0 - 1e-12, p))
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def b76_price(F: float, K: float, T: float, sigma: float, is_call: bool) -> float:
    if T <= 1e-9 or sigma <= 1e-6:
        return max(0.0, F - K) if is_call else max(0.0, K - F)
    s_t = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / s_t
    d2 = d1 - s_t
    if is_call:
        return max(0.0, F * _norm_cdf(d1) - K * _norm_cdf(d2))
    return max(0.0, K * _norm_cdf(-d2) - F * _norm_cdf(-d1))


def b76_abs_delta(F: float, K: float, T: float, sigma: float, is_call: bool) -> float:
    if T <= 1e-9 or sigma <= 1e-6:
        if is_call:
            return 1.0 if F > K else 0.0
        return 1.0 if K > F else 0.0
    s_t = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / s_t
    return _norm_cdf(d1) if is_call else _norm_cdf(-d1)


def strike_for_delta(F: float, T: float, sigma: float, target_abs_delta: float, is_call: bool) -> float:
    """Analytical inversion of Black-76 delta (exact, 100x faster than bisection)."""
    s_t = max(1e-6, sigma * math.sqrt(max(1e-9, T)))
    if is_call:
        d1 = _norm_ppf(target_abs_delta)
    else:
        d1 = -_norm_ppf(target_abs_delta)
    # d1 = (ln(F/K) + 0.5*sigma^2*T) / s_t => ln(K) = ln(F) + 0.5*sigma^2*T - d1*s_t
    return F * math.exp(0.5 * sigma * sigma * T - d1 * s_t)


def smile_iv(atm_iv: float, abs_delta: float, is_call: bool, use_smile: bool) -> float:
    if not use_smile:
        return max(0.10, atm_iv)
    dist = max(0.0, 0.50 - abs_delta)
    if is_call:
        mult = 1.0 - 0.07 * (dist / 0.35)
    else:
        mult = 1.0 + 0.35 * dist + 1.45 * (dist * dist)
    return max(0.10, atm_iv * mult)


def delta_half_spread(sym: str, abs_delta: float, spread_mult: float) -> float:
    """Calibrated from Phase 1 (2,950 live Delta Exchange India snapshots)."""
    if sym == "BTC":
        if abs_delta >= 0.40:
            base = 0.0025
        elif abs_delta >= 0.15:
            base = 0.0065
        else:
            base = 0.0115
    else:
        if abs_delta >= 0.40:
            base = 0.0056
        elif abs_delta >= 0.15:
            base = 0.0107
        else:
            base = 0.0195
    return min(0.25, base * spread_mult)


def delta_fee(spot: float, premium: float) -> float:
    if premium <= 0.0:
        return 0.0
    return min(FEE_RATE * spot, 0.035 * premium) * (1.0 + GST_RATE)


# ─── Data Alignment (Strict Causal, Zero Lookahead) ───────────────────────────


def load_asset(sym: str) -> dict[str, Any]:
    s_lo = sym.lower()
    f_k = np.load(BACKFILL / f"binance_{s_lo}usdt_1h.npz")
    f_f = np.load(BACKFILL / f"binance_{s_lo}usdt_funding.npz")
    f_d = np.load(BACKFILL / f"deribit_{s_lo}_dvol_1h.npz")

    k_ts = f_k["ts"].astype(np.int64)
    k_ohlcv = f_k["ohlcv"].astype(np.float64)
    f_ts = f_f["ts"].astype(np.int64)
    f_rate = f_f["rate"].astype(np.float64)
    d_ts = f_d["ts"].astype(np.int64)
    d_c = f_d["ohlc"][:, 3].astype(np.float64)

    d_map = {int(t): float(c) for t, c in zip(d_ts, d_c) if np.isfinite(c) and c > 0.05}
    f_map = {int(t): float(r) for t, r in zip(f_ts, f_rate) if np.isfinite(r)}

    start_clip = max(int(k_ts[0]), int(d_ts[0]))
    mask = k_ts >= start_clip
    ts = k_ts[mask]
    closes = k_ohlcv[mask, 3]
    highs = k_ohlcv[mask, 1]
    lows = k_ohlcv[mask, 2]
    opens = k_ohlcv[mask, 0]
    n = len(ts)

    # Align DVOL (causal forward-fill up to 6h)
    dvol = np.full(n, np.nan, dtype=np.float64)
    last_dv = np.nan
    last_dv_t = -10**12
    for i, t in enumerate(ts):
        v = d_map.get(int(t))
        if v is not None:
            last_dv = v
            last_dv_t = int(t)
            dvol[i] = v
        elif math.isfinite(last_dv) and (int(t) - last_dv_t) <= 6 * 3600:
            dvol[i] = last_dv

    # Align 8h funding strictly causally (forward-fill latest settled funding <= t)
    fund_8h = np.full(n, np.nan, dtype=np.float64)
    last_f = np.nan
    last_f_t = -10**12
    for i, t in enumerate(ts):
        v = f_map.get(int(t))
        if v is not None:
            last_f = v
            last_f_t = int(t)
        if math.isfinite(last_f) and (int(t) - last_f_t) <= 24 * 3600:
            fund_8h[i] = last_f

    # Trailing RV (24h, 168h, 720h) and Corsi HAR-RV
    lrets = np.diff(np.log(closes), prepend=np.nan)
    sq = lrets * lrets
    cs = np.nancumsum(np.where(np.isfinite(sq), sq, 0.0))

    def _rv(w: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(w, n):
            s2 = cs[i] - cs[i - w]
            out[i] = math.sqrt(max(0.0, s2 / w) * HOURS_PER_YEAR)
        return out

    rv1 = _rv(24)
    rv7 = _rv(168)
    rv30 = _rv(720)
    har = np.sqrt(0.35 * rv1**2 + 0.40 * rv7**2 + 0.25 * rv30**2)

    # Funding 8h rolling mean & 168h causal z-score (matches f1_shadow.py)
    f_z = np.full(n, np.nan, dtype=np.float64)
    for i in range(168, n):
        w = fund_8h[i - 167 : i + 1]
        if not np.all(np.isfinite(w)):
            continue
        f8 = float(np.mean(w[-8:]))
        mu = float(np.mean(w))
        sd = float(np.std(w, ddof=0))
        f_z[i] = (f8 - mu) / sd if sd > 1e-9 else 0.0

    # Causal 60d (1440h) DVOL z-score
    dv_z60 = np.full(n, np.nan, dtype=np.float64)
    for i in range(1440, n):
        w = dvol[i - 1439 : i + 1]
        if not np.all(np.isfinite(w)):
            continue
        sd = float(np.std(w, ddof=0))
        dv_z60[i] = (dvol[i] - float(np.mean(w))) / sd if sd > 1e-6 else 0.0

    # Exact 1h SuperTrend(10, 3.0) from ovaiq-crypto/strategy.py
    candles = [{"time": int(ts[i]), "open": float(opens[i]), "high": float(highs[i]),
                "low": float(lows[i]), "close": float(closes[i])} for i in range(n)]
    bands = cstrat.supertrend_bands(candles, 10, 3.0)
    st_dir = np.array([int(b[0]) if b is not None else 0 for b in bands], dtype=np.int8)

    # Pre-index ts -> idx for fast Friday 12:00 UTC expiry lookup
    ts_to_idx = {int(ts[i]): i for i in range(n)}

    return {
        "sym": sym, "ts": ts, "close": closes, "dvol": dvol,
        "rv1": rv1, "rv7": rv7, "rv30": rv30, "har": har,
        "f_z": f_z, "dv_z60": dv_z60, "st_dir": st_dir,
        "ts_to_idx": ts_to_idx,
    }


def find_friday_expiry_idx(asset: dict[str, Any], ent_idx: int, min_dte: float, max_dte: float) -> int | None:
    """Earliest real Friday 12:00 UTC settlement within [min_dte, max_dte] calendar days."""
    ts_ent = int(asset["ts"][ent_idx])
    d0 = dt.datetime.fromtimestamp(ts_ent, tz=dt.timezone.utc)
    days_to_fri = (4 - d0.weekday()) % 7
    base_fri = dt.datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=days_to_fri)
    ts_map = asset["ts_to_idx"]
    for week_add in (0, 7, 14, 21):
        cand = base_fri + dt.timedelta(days=week_add)
        dte = (cand.timestamp() - ts_ent) / 86400.0
        if min_dte <= dte <= max_dte:
            target_ts = int(cand.timestamp())
            # Exact bar or nearest bar within +-2h
            for off in (0, 3600, -3600, 7200, -7200):
                idx = ts_map.get(target_ts + off)
                if idx is not None and idx > ent_idx:
                    return idx
    return None


@dataclass
class Trade:
    hyp: str
    sym: str
    side: str
    ent_ts: int
    ex_ts: int
    dte: float
    s0: float
    s_ex: float
    atm_iv: float
    vrp: float
    credit_pct_w: float
    ror: float  # net_pnl / max_loss in [-1.0, credit/max_loss]
    net_pnl_per_1: float
    max_loss_per_1: float
    entry_fee_pct_cr: float


def run_asset_hyp(
    asset: dict[str, Any],
    hyp: str,
    *,
    iv_mult: float = 0.95,
    spread_mult: float = 1.0,
    use_smile: bool = True,
    delay_h: int = 0,
    zero_vrp: bool = False,
) -> list[Trade]:
    ts = asset["ts"]
    closes = asset["close"]
    dvol = asset["dvol"]
    rv7 = asset["rv7"]
    har = asset["har"]
    f_z = asset["f_z"]
    dv_z60 = asset["dv_z60"]
    st_dir = asset["st_dir"]
    sym = asset["sym"]
    n = len(ts)

    trades: list[Trade] = []
    i = int(np.searchsorted(ts, START_TS))
    while i < n - 48:
        dv = dvol[i]
        hr = har[i]
        r7 = rv7[i]
        fz = f_z[i]
        z60 = dv_z60[i]
        st = int(st_dir[i])
        if not (math.isfinite(dv) and math.isfinite(hr) and math.isfinite(r7) and hr > 0.05):
            i += 1
            continue

        vrp = (dv * iv_mult) / max(hr, 0.10)
        legs_spec: list[tuple[bool, float, int]] = []  # (is_call, target_delta, qsign)
        side_lbl = ""
        min_dte, max_dte = 5.0, 12.5

        if hyp == "X1_F1_Exact_Live":
            if dv * iv_mult >= 0.25 and vrp >= 1.10 and math.isfinite(fz):
                if fz >= 1.0 and st == 1:
                    side_lbl = "CALL_SPREAD"
                    legs_spec = [(True, 0.22, -1), (True, 0.08, +1)]
                elif fz <= -1.0 and st == -1:
                    side_lbl = "PUT_SPREAD"
                    legs_spec = [(False, 0.22, -1), (False, 0.08, +1)]
        elif hyp == "X2_F1_RichVRP_NoST":
            if dv * iv_mult >= 0.25 and vrp >= 1.20 and math.isfinite(fz) and math.isfinite(z60) and z60 < 1.5:
                if fz >= 1.0:
                    side_lbl = "CALL_SPREAD"
                    legs_spec = [(True, 0.22, -1), (True, 0.08, +1)]
                elif fz <= -1.0:
                    side_lbl = "PUT_SPREAD"
                    legs_spec = [(False, 0.22, -1), (False, 0.08, +1)]
        elif hyp == "X3_VRP_IronCondor_7d":
            if dv * iv_mult >= 0.25 and vrp >= 1.25 and math.isfinite(z60) and z60 < 1.25:
                side_lbl = "IC_7D"
                legs_spec = [(True, 0.22, -1), (True, 0.08, +1), (False, 0.22, -1), (False, 0.08, +1)]
        elif hyp == "X4_VRP_IronCondor_14d":
            min_dte, max_dte = 10.0, 18.0
            if dv * iv_mult >= 0.25 and vrp >= 1.20 and math.isfinite(z60) and z60 < 1.25:
                side_lbl = "IC_14D"
                legs_spec = [(True, 0.20, -1), (True, 0.08, +1), (False, 0.20, -1), (False, 0.08, +1)]
        elif hyp == "NULL_Uncond_IC_7d":
            side_lbl = "NULL_IC"
            legs_spec = [(True, 0.22, -1), (True, 0.08, +1), (False, 0.22, -1), (False, 0.08, +1)]
        elif hyp == "NULL_F1_AntiFund":
            if dv * iv_mult >= 0.25 and vrp >= 1.10 and math.isfinite(fz):
                if fz >= 1.0 and st == 1:
                    side_lbl = "ANTI_PUT"
                    legs_spec = [(False, 0.22, -1), (False, 0.08, +1)]
                elif fz <= -1.0 and st == -1:
                    side_lbl = "ANTI_CALL"
                    legs_spec = [(True, 0.22, -1), (True, 0.08, +1)]
        else:
            raise ValueError(hyp)

        if not legs_spec:
            i += 1
            continue

        ent_idx = i + delay_h
        if ent_idx >= n - 24:
            break
        ex_idx = find_friday_expiry_idx(asset, ent_idx, min_dte, max_dte)
        if ex_idx is None:
            i += 1
            continue

        s0 = float(closes[ent_idx])
        s_ex = float(closes[ex_idx])
        dte = (int(ts[ex_idx]) - int(ts[ent_idx])) / 86400.0
        tt0 = dte / 365.0
        if zero_vrp:
            atm_iv = max(0.15, float(rv7[ent_idx]))
        else:
            atm_iv = max(0.15, float(dvol[ent_idx]) * iv_mult)
        if not math.isfinite(atm_iv):
            i += 1
            continue

        built: list[tuple[bool, float, int]] = []
        mid_credit = 0.0
        fill_credit = 0.0
        entry_fees = 0.0
        for is_call, t_delta, qsign in legs_spec:
            leg_iv = smile_iv(atm_iv, t_delta, is_call, use_smile)
            k_st = strike_for_delta(s0, tt0, leg_iv, t_delta, is_call)
            # Re-evaluate true delta & price with 1 smile refinement step
            d_abs = b76_abs_delta(s0, k_st, tt0, leg_iv, is_call)
            leg_iv2 = smile_iv(atm_iv, d_abs, is_call, use_smile)
            mid_px = b76_price(s0, k_st, tt0, leg_iv2, is_call)
            hs = delta_half_spread(sym, d_abs, spread_mult)
            bid_px = max(0.0, mid_px * (1.0 - hs))
            ask_px = mid_px * (1.0 + hs)
            fill_px = bid_px if qsign < 0 else ask_px
            mid_credit += (-qsign) * mid_px
            fill_credit += (-qsign) * fill_px
            entry_fees += delta_fee(s0, fill_px)
            built.append((is_call, k_st, qsign))

        call_ks = sorted(k for ic, k, _ in built if ic)
        put_ks = sorted(k for ic, k, _ in built if not ic)
        w_call = (call_ks[-1] - call_ks[0]) if len(call_ks) == 2 else 0.0
        w_put = (put_ks[-1] - put_ks[0]) if len(put_ks) == 2 else 0.0
        width = max(w_call, w_put)
        net_credit = fill_credit - entry_fees
        if width <= 0.0 or net_credit <= 0.0 or (net_credit / width) < 0.04:
            i += 1
            continue

        max_loss = width - net_credit
        if max_loss <= 0.0:
            i += 1
            continue

        # Exact European Friday 12:00 UTC cash settlement
        close_cost = 0.0
        close_fees = 0.0
        for is_call, k_st, qsign in built:
            intr = max(0.0, s_ex - k_st) if is_call else max(0.0, k_st - s_ex)
            if intr > 0.0:
                close_cost += (-qsign) * intr
                close_fees += delta_fee(s_ex, intr)

        net_pnl = net_credit - close_cost - close_fees
        ror = max(-1.0, net_pnl / max_loss)
        trades.append(Trade(
            hyp=hyp, sym=sym, side=side_lbl,
            ent_ts=int(ts[ent_idx]), ex_ts=int(ts[ex_idx]), dte=dte,
            s0=s0, s_ex=s_ex, atm_iv=atm_iv, vrp=vrp,
            credit_pct_w=100.0 * net_credit / width,
            ror=ror, net_pnl_per_1=net_pnl, max_loss_per_1=max_loss,
            entry_fee_pct_cr=100.0 * (mid_credit - net_credit) / max(1e-9, mid_credit),
        ))
        # Non-overlapping: jump to next bar after settlement
        i = ex_idx + 1

    return trades


# ─── Statistical & Portfolio Metrics ──────────────────────────────────────────


def deflated_sharpe(rors: np.ndarray, n_trials: int) -> float:
    n = len(rors)
    if n < 5:
        return 0.0
    sd = float(np.std(rors, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(rors)) / sd
    z = (rors - float(np.mean(rors))) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    gamma_e = 0.5772156649
    if n_trials > 1:
        e_max = (1.0 - gamma_e) * _norm_ppf(1.0 - 1.0 / n_trials) + gamma_e * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_star = e_max / math.sqrt(max(1, n - 1))
    else:
        sr_star = 0.0
    denom_sq = max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr))
    z_dsr = (sr - sr_star) * math.sqrt(max(1, n - 1)) / math.sqrt(denom_sq)
    return _norm_cdf(z_dsr)


def summarize(trades: list[Trade], n_trials: int, years_span: float) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "mean_ror": 0.0, "tot_eq_pct": 0.0,
                "max_dd_pct": 0.0, "sr_ann": 0.0, "t_stat": 0.0, "p_one": 1.0,
                "dsr": 0.0, "avg_cr_w": 0.0, "avg_fric": 0.0, "btc_pct": 0.0, "eth_pct": 0.0}
    ts_sorted = sorted(trades, key=lambda t: (t.ex_ts, t.ent_ts))
    rors = np.array([t.ror for t in ts_sorted], dtype=np.float64)
    wins = float(np.sum(rors[rors > 0]))
    losses = float(abs(np.sum(rors[rors < 0])))
    pf = wins / losses if losses > 0 else (99.0 if wins > 0 else 0.0)
    wr = 100.0 * float(np.mean(rors > 0))
    mean_r = float(np.mean(rors))
    sd = float(np.std(rors, ddof=1)) if n > 1 else 0.0
    t_stat = mean_r / (sd / math.sqrt(n)) if sd > 1e-12 else 0.0
    p_one = 1.0 - _norm_cdf(t_stat)
    sr_tr = mean_r / sd if sd > 1e-12 else 0.0
    tpy = n / max(0.25, years_span)
    sr_ann = sr_tr * math.sqrt(tpy)
    dsr = deflated_sharpe(rors, n_trials)

    # Compounded simultaneous BTC+ETH portfolio equity curve at 2% risk/trade
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    btc_sum = 0.0
    eth_sum = 0.0
    for t in ts_sorted:
        ret_eq = RISK_PCT * t.ror
        eq *= (1.0 + ret_eq)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
        if t.sym == "BTC":
            btc_sum += ret_eq * 100.0
        else:
            eth_sum += ret_eq * 100.0

    return {
        "n": n, "wr": wr, "pf": pf, "mean_ror": mean_r * 100.0,
        "tot_eq_pct": (eq - 1.0) * 100.0, "max_dd_pct": max_dd * 100.0,
        "sr_ann": sr_ann, "t_stat": t_stat, "p_one": p_one, "dsr": dsr,
        "avg_cr_w": float(np.mean([t.credit_pct_w for t in ts_sorted])),
        "avg_fric": float(np.mean([t.entry_fee_pct_cr for t in ts_sorted])),
        "btc_pct": btc_sum, "eth_pct": eth_sum,
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    rm = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        rm = max(rm, adj)
        out[k] = rm
    return out


def split_trades(trades: list[Trade]) -> tuple[list[Trade], list[Trade]]:
    pre = [t for t in trades if t.ent_ts < SPLIT_TS]
    dis = [t for t in trades if t.ent_ts >= SPLIT_TS]
    return pre, dis


def main() -> int:
    print("Loading 5.7-year BTC + ETH hourly Deribit DVOL + Binance Spot & Funding...", flush=True)
    btc = load_asset("BTC")
    eth = load_asset("ETH")
    t_start = dt.datetime.fromtimestamp(START_TS, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    t_end = dt.datetime.fromtimestamp(int(btc["ts"][-1]), tz=dt.timezone.utc).strftime("%Y-%m-%d")
    print("=" * 136)
    print(f"PHASE 2 ZERO-TOUCH 5.7-YEAR CRYPTO VOLATILITY & FUNDING SHOOTOUT | {t_start} .. {t_end} (5.69y)")
    print("Splits: ZERO-TOUCH PRE-HOLDOUT = 2021-04-01..2024-09-30 (3.50y) | DISCOVERY = 2024-10-01..2026-12-09 (2.19y)")
    print("=" * 136)

    candidates = ["X1_F1_Exact_Live", "X2_F1_RichVRP_NoST", "X3_VRP_IronCondor_7d", "X4_VRP_IronCondor_14d"]
    nulls = ["NULL_Uncond_IC_7d", "NULL_F1_AntiFund"]
    all_hyps = candidates + nulls

    lenses = [
        ("L1_LiveDelta_095x",      dict(iv_mult=0.95, spread_mult=1.0, use_smile=True,  delay_h=0, zero_vrp=False)),
        ("L2_Harsh2x_088x",        dict(iv_mult=0.88, spread_mult=2.0, use_smile=True,  delay_h=0, zero_vrp=False)),
        ("L3_FlatSmile_095x",      dict(iv_mult=0.95, spread_mult=1.0, use_smile=False, delay_h=0, zero_vrp=False)),
        ("L4_Delay4h_095x",        dict(iv_mult=0.95, spread_mult=1.0, use_smile=True,  delay_h=4, zero_vrp=False)),
        ("L5_ZeroVRP_Adversarial", dict(iv_mult=1.00, spread_mult=1.0, use_smile=True,  delay_h=0, zero_vrp=True)),
        ("L6_LiveParity_103x",     dict(iv_mult=1.03, spread_mult=1.0, use_smile=True,  delay_h=0, zero_vrp=False)),
    ]

    results: dict[str, dict[str, list[Trade]]] = {ln: {} for ln, _ in lenses}
    for ln, kw in lenses:
        for h in all_hyps:
            tr = run_asset_hyp(btc, h, **kw) + run_asset_hyp(eth, h, **kw)
            results[ln][h] = tr

    # Holm-Bonferroni on L1 Full across K=4 candidates
    l1_p = {h: summarize(results["L1_LiveDelta_095x"][h], 4, 5.69)["p_one"] for h in candidates}
    l1_pholm = holm_bonferroni(l1_p)

    for ln, _ in lenses:
        print(f"\n--- LENS: {ln} ---")
        print(f"{'Hypothesis':23} {'Split':6} {'N':>4} {'WR%':>6} {'PF':>6} {'MeanRoR':>8} {'TotEq%':>8} {'MaxDD%':>7} {'SR_ann':>7} {'t-stat':>7} {'pHolm':>7} {'DSR4':>6} {'BTC%':>7} {'ETH%':>7}")
        print("-" * 136)
        for h in all_hyps:
            tr = results[ln][h]
            pre, dis = split_trades(tr)
            for sname, arr, yspan in [("FULL", tr, 5.69), ("PRE3.5", pre, 3.50), ("DIS2.2", dis, 2.19)]:
                s = summarize(arr, 4, yspan)
                ph = f"{l1_pholm[h]:.4f}" if (ln == "L1_LiveDelta_095x" and sname == "FULL" and h in l1_pholm) else "  -   "
                print(f"{h:23} {sname:6} {s['n']:4d} {s['wr']:5.1f}% {s['pf']:6.2f} {s['mean_ror']:+7.2f}% "
                      f"{s['tot_eq_pct']:+7.1f}% {s['max_dd_pct']:6.1f}% {s['sr_ann']:+7.2f} {s['t_stat']:+7.2f} "
                      f"{ph:>7} {s['dsr']:6.3f} {s['btc_pct']:+6.1f}% {s['eth_pct']:+6.1f}%")

    # Year-by-year breakdown on L1_LiveDelta_095x
    print("\n" + "=" * 136)
    print("YEAR-BY-YEAR EQUITY CONTRIBUTION % & PF (L1_LiveDelta_095x, 2% Risk/Trade, BTC+ETH)")
    print("=" * 136)
    years = ["2021", "2022", "2023", "2024", "2025", "2026"]
    print(f"{'Hypothesis':23}" + "".join(f"{y:>17}" for y in years) + "   PosYrs")
    print("-" * 136)
    for h in all_hyps:
        cols = []
        pos_y = 0
        for y in years:
            sub = [t for t in results["L1_LiveDelta_095x"][h]
                   if dt.datetime.fromtimestamp(t.ent_ts, tz=dt.timezone.utc).strftime("%Y") == y]
            sy = summarize(sub, 4, 1.0)
            if sy["tot_eq_pct"] > 0:
                pos_y += 1
            cols.append(f"n={sy['n']:2d} {sy['tot_eq_pct']:+5.1f}%({sy['pf']:4.2f})")
        print(f"{h:23}" + "".join(f"{c:>17}" for c in cols) + f"    {pos_y}/6")

    # Side breakdown (CALL_SPREAD vs PUT_SPREAD) for X1 and X2 on PRE vs DIS
    print("\n" + "=" * 136)
    print("SIDE DECOMPOSITION (CALL_SPREAD vs PUT_SPREAD) ON PRE-HOLDOUT (2021-2024) vs DISCOVERY (2024-2026) — L1_LiveDelta_095x")
    print("=" * 136)
    for h in ["X1_F1_Exact_Live", "X2_F1_RichVRP_NoST", "NULL_F1_AntiFund"]:
        pre, dis = split_trades(results["L1_LiveDelta_095x"][h])
        for lbl, arr, ys in [("PRE3.5", pre, 3.50), ("DIS2.2", dis, 2.19)]:
            cs = [t for t in arr if "CALL" in t.side]
            ps = [t for t in arr if "PUT" in t.side]
            sc = summarize(cs, 4, ys)
            sp = summarize(ps, 4, ys)
            print(f"{h:21} {lbl:6} | CALL_SPD: N={sc['n']:3d} WR={sc['wr']:5.1f}% PF={sc['pf']:5.2f} RoR={sc['mean_ror']:+6.2f}% "
                  f"| PUT_SPD: N={sp['n']:3d} WR={sp['wr']:5.1f}% PF={sp['pf']:5.2f} RoR={sp['mean_ror']:+6.2f}%")

    # Formal Pre-Registered 5-Gate Verdict
    print("\n" + "=" * 136)
    print("FORMAL PRE-REGISTERED 5-GATE PASS / KILL VERDICT (ALL 5 GATES MUST PASS)")
    print("=" * 136)
    null_ic_full = summarize(results["L1_LiveDelta_095x"]["NULL_Uncond_IC_7d"], 4, 5.69)
    null_anti_pre = summarize(split_trades(results["L1_LiveDelta_095x"]["NULL_F1_AntiFund"])[0], 4, 3.50)

    for h in candidates:
        l1_full = summarize(results["L1_LiveDelta_095x"][h], 4, 5.69)
        l1_pre = summarize(split_trades(results["L1_LiveDelta_095x"][h])[0], 4, 3.50)
        l1_dis = summarize(split_trades(results["L1_LiveDelta_095x"][h])[1], 4, 2.19)
        l2_pre = summarize(split_trades(results["L2_Harsh2x_088x"][h])[0], 4, 3.50)
        l3_full = summarize(results["L3_FlatSmile_095x"][h], 4, 5.69)
        l4_full = summarize(results["L4_Delay4h_095x"][h], 4, 5.69)
        l5_full = summarize(results["L5_ZeroVRP_Adversarial"][h], 4, 5.69)
        l6_full = summarize(results["L6_LiveParity_103x"][h], 4, 5.69)

        pos_y = sum(1 for y in years if summarize(
            [t for t in results["L1_LiveDelta_095x"][h]
             if dt.datetime.fromtimestamp(t.ent_ts, tz=dt.timezone.utc).strftime("%Y") == y], 4, 1.0)["tot_eq_pct"] > 0)

        g1 = (l1_pre["pf"] >= 1.30) and (l1_pre["mean_ror"] > 2.0) and (l2_pre["pf"] >= 1.15)
        g2 = (l1_full["n"] >= 100) and (l1_full["t_stat"] >= 2.0) and (l1_pholm[h] < 0.05) and (l1_full["dsr"] >= 0.95)
        g3 = (l1_pre["tot_eq_pct"] > 0) and (l1_dis["tot_eq_pct"] > 0) and (l1_full["btc_pct"] > 0) and (l1_full["eth_pct"] > 0) and (pos_y >= 4) and (l1_full["max_dd_pct"] < 15.0)
        g4 = (l3_full["pf"] >= 1.25) and (l4_full["pf"] >= 1.25)
        beats_null_ic = (l1_full["sr_ann"] > null_ic_full["sr_ann"]) or (l1_full["max_dd_pct"] < null_ic_full["max_dd_pct"] * 0.70)
        beats_anti = (l1_pre["pf"] > null_anti_pre["pf"]) if h in ("X1_F1_Exact_Live", "X2_F1_RichVRP_NoST") else True
        g5 = beats_null_ic and beats_anti

        verdict = "PASS -> SHADOW VALIDATED" if (g1 and g2 and g3 and g4 and g5) else "FAIL / KILLED"
        print(f"{h:23} | G1_Pre3.5={g1} (PF={l1_pre['pf']:.2f},RoR={l1_pre['mean_ror']:+.1f}%,H2x={l2_pre['pf']:.2f}) "
              f"| G2_Stat={g2} (N={l1_full['n']},t={l1_full['t_stat']:+.2f},pH={l1_pholm[h]:.4f},DSR={l1_full['dsr']:.3f}) "
              f"| G3_Rob={g3} (Pre={l1_pre['tot_eq_pct']:+.1f}%,Dis={l1_dis['tot_eq_pct']:+.1f}%,BTC={l1_full['btc_pct']:+.1f}%,ETH={l1_full['eth_pct']:+.1f}%,Yrs={pos_y}/6,DD={l1_full['max_dd_pct']:.1f}%) "
              f"| G4_Stress={g4} (Flat={l3_full['pf']:.2f},Lag4h={l4_full['pf']:.2f},ZeroVRP={l5_full['pf']:.2f},Live103={l6_full['pf']:.2f}) "
              f"| G5_Null={g5} (SR={l1_full['sr_ann']:+.2f} vs NullIC={null_ic_full['sr_ann']:+.2f}, AntiPrePF={null_anti_pre['pf']:.2f}) => **{verdict}**")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
