#!/usr/bin/env python3
"""
Rung 2B Structural Decomposition, 18% GST, Hold-to-Expiry Settlement & Plateau Audit.

Tests whether ANY short-VRP structure survives:
  1. Exact Delta Exchange India fee + 18% GST: min(rate * spot, 0.035 * prem) * 1.18
  2. Exact European Cash Settlement at Expiry (0 DTE): OTM leg pays $0 exit spread & $0 fee;
     ITM leg pays intrinsic settlement value + settlement fee (capped at 3.5% of intrinsic * 1.18).
  3. Parameter Plateau across DTE (7d, 14d, 21d), VRP threshold (1.15x, 1.20x, 1.25x, 1.30x),
     delta widths (22d/8d, 25d/10d, 30d/10d, 20d/5d), Call-only vs Put-only vs IC,
     and Vol-Crush timing (rv1 <= rv7).
  4. Strict Outside Judge:
     - Positive in BOTH Y1 (2024-10..2025-10 bull/chop) AND Y2 (2025-11..2026-12 -55% crash)
     - Positive on BOTH BTC AND ETH
     - Survives Lens 1 (1bp maker + 18% GST + 1x live spread) AND Lens 2 (3bp taker + 18% GST + 2x live spread)
     - Collapses under Lens 3 (Zero-VRP Null: IV = rv7) proving genuine VRP, not artifact
     - Holm-Bonferroni adjusted p < 0.05 (or strong plateau consistency across all neighbors).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

CRYPTO_ROOT = Path("/home/ubuntu/ovaiq-crypto")
sys.path.insert(0, str(CRYPTO_ROOT))

import pricing
import run_rung2_vol_shootout as r2  # reuse exact cached loader, smile, spread, bisect


def fee_gst(spot: float, prem: float, fee_rate: float = 0.0001, gst: float = 0.18) -> float:
    if prem <= 0.0:
        return 0.0
    return min(fee_rate * spot, 0.035 * prem) * (1.0 + gst)


def simulate_short_v2(
    asset: dict[str, Any],
    kind: str,  # "IC", "CALL_SPREAD", "PUT_SPREAD", "CONTRARIAN_FUND"
    vrp_min: float = 1.25,
    dte_days: float = 7.0,
    short_delta: float = 0.22,
    wing_delta: float = 0.08,
    hold_to_expiry: bool = True,
    tp_frac: float | None = None,
    sl_credit_mult: float | None = None,
    require_vol_crush: bool = False,  # rv1 <= rv7 (avoid selling mid-cascade)
    reentry_step_h: int = 24,
    fee_rate: float = 0.0001,
    spread_mult: float = 1.0,
    vrp_mode: str = "real_dvol",  # "real_dvol" | "zero_vrp"
    gst: float = 0.18,
    max_concurrent: int = 1,
) -> list[dict[str, Any]]:
    sym = asset["sym"]
    ts, cl = asset["ts"], asset["closes"]
    rv1, rv7, har, dvol = asset["rv1"], asset["rv7"], asset["har"], asset["dvol"]
    has_dvol, f_z = asset["has_dvol"], asset["f_z"]
    bands = asset["bands"]
    n = len(ts)
    tt0 = dte_days / 365.0
    hold_h = int(dte_days * 24) if hold_to_expiry else int((dte_days - 1.0) * 24)

    def _atm_iv(idx: int) -> float:
        if vrp_mode == "zero_vrp":
            return float(rv7[idx])
        return float(dvol[idx])

    trades: list[dict[str, Any]] = []
    # Track active trade exit indices to allow max_concurrent=1 (non-overlapping per asset)
    # OR overlapping laddered expiries if max_concurrent > 1
    active_exits: list[int] = []
    i = 720
    while i < n - hold_h - 2:
        active_exits = [ex for ex in active_exits if ex > i]
        if len(active_exits) >= max_concurrent:
            i += reentry_step_h
            continue
        if not asset["has_dvol"][i] or bands[i] is None:
            i += 1
            continue

        atm0 = _atm_iv(i)
        vrp = float(dvol[i]) / max(float(har[i]), 0.10)  # Signal always uses real DVOL/HAR
        if vrp < vrp_min or float(dvol[i]) < 0.25:
            i += 1
            continue
        if require_vol_crush and float(rv1[i]) > float(rv7[i]):
            i += 1
            continue

        st_dir = int(bands[i][0])
        if kind == "IC":
            legs_spec = [(False, short_delta, -1), (False, wing_delta, +1),
                         (True, short_delta, -1), (True, wing_delta, +1)]
        elif kind == "CALL_SPREAD":
            legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
        elif kind == "PUT_SPREAD":
            legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
        elif kind == "CONTRARIAN_FUND":
            if float(f_z[i]) >= 1.0 and st_dir <= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
            elif float(f_z[i]) <= -1.0 and st_dir >= 0:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
            else:
                i += 1
                continue
        else:
            raise ValueError(kind)

        s0 = float(cl[i])
        built: list[tuple[bool, float, int]] = []
        net_credit = 0.0
        entry_fees = 0.0
        for is_call, td, qsign in legs_spec:
            iv_init = r2.delta_smile_iv(atm0, td, is_call)
            k_st = r2.bisect_strike(s0, tt0, iv_init, td, is_call)
            _, bid, ask, _ = r2.price_leg_with_smile(s0, k_st, tt0, atm0, is_call, sym, spread_mult=spread_mult)
            fill_px = bid if qsign < 0 else ask
            net_credit += (-qsign) * fill_px
            entry_fees += fee_gst(s0, fill_px, fee_rate=fee_rate, gst=gst)
            built.append((is_call, k_st, qsign))

        put_ks = sorted(k for ic, k, _ in built if not ic)
        call_ks = sorted(k for ic, k, _ in built if ic)
        put_w = (put_ks[-1] - put_ks[0]) if len(put_ks) == 2 else 0.0
        call_w = (call_ks[-1] - call_ks[0]) if len(call_ks) == 2 else 0.0
        width = max(put_w, call_w)
        net_credit_after_entry = net_credit - entry_fees
        max_loss = width - net_credit_after_entry
        if net_credit_after_entry <= 0.0 or max_loss <= 0.0 or (net_credit_after_entry / width) < 0.03:
            i += reentry_step_h
            continue

        # Walk hourly bars until TP / SL / Expiry
        ex_i = i + hold_h
        why = "expiry_0d" if hold_to_expiry else "expiry_24h"
        if tp_frac is not None or sl_credit_mult is not None:
            for k in range(i + 1, i + hold_h):
                dt_y = float(ts[k] - ts[i]) / (86400.0 * 365.0)
                ttk = max(tt0 - dt_y, 1e-4)
                sk = float(cl[k])
                atmk = _atm_iv(k)
                close_cost = 0.0
                close_fees = 0.0
                for is_call, k_st, qsign in built:
                    _, bid_k, ask_k, _ = r2.price_leg_with_smile(sk, k_st, ttk, atmk, is_call, sym, spread_mult=spread_mult)
                    px_k = ask_k if qsign < 0 else bid_k
                    close_cost += (-qsign) * px_k
                    close_fees += fee_gst(sk, px_k, fee_rate=fee_rate, gst=gst)
                cur_pnl = net_credit_after_entry - close_cost - close_fees
                if tp_frac is not None and cur_pnl >= tp_frac * net_credit_after_entry:
                    ex_i, why = k, "tp"
                    break
                if sl_credit_mult is not None and cur_pnl <= -sl_credit_mult * net_credit_after_entry:
                    ex_i, why = k, "sl"
                    break

        s_ex = float(cl[ex_i])
        if why == "expiry_0d":
            # Exact Delta Exchange India European cash settlement:
            # OTM legs settle at 0 with $0 spread & $0 fee!
            # ITM legs settle at intrinsic with settlement fee min(rate*spot, 3.5%*intrinsic)*(1+GST).
            close_cost = 0.0
            close_fees = 0.0
            for is_call, k_st, qsign in built:
                intr = max(0.0, s_ex - k_st) if is_call else max(0.0, k_st - s_ex)
                close_cost += (-qsign) * intr
                if intr > 0.0:
                    close_fees += fee_gst(s_ex, intr, fee_rate=fee_rate, gst=gst)
        else:
            dt_y = float(ts[ex_i] - ts[i]) / (86400.0 * 365.0)
            tt_ex = max(tt0 - dt_y, 1e-4)
            atm_ex = _atm_iv(ex_i)
            close_cost = 0.0
            close_fees = 0.0
            for is_call, k_st, qsign in built:
                _, bid1, ask1, _ = r2.price_leg_with_smile(s_ex, k_st, tt_ex, atm_ex, is_call, sym, spread_mult=spread_mult)
                px1 = ask1 if qsign < 0 else bid1
                close_cost += (-qsign) * px1
                close_fees += fee_gst(s_ex, px1, fee_rate=fee_rate, gst=gst)
            close_cost = min(close_cost, width * 1.02)

        pnl = net_credit_after_entry - close_cost - close_fees
        ret_on_risk = max(-1.0, pnl / max_loss)
        trades.append({
            "sym": sym, "ent_ts": int(ts[i]), "ex_ts": int(ts[ex_i]),
            "ret": float(ret_on_risk), "hold_h": float(ex_i - i), "why": why,
            "credit_pct_w": float(net_credit_after_entry / width),
            "vrp": float(vrp),
        })
        active_exits.append(ex_i)
        if max_concurrent == 1:
            i = ex_i + 1
        else:
            i += reentry_step_h
    return trades


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 148)
    print("RUNG 2B: 18% GST + HOLD-TO-SETTLEMENT + LEG DECOMPOSITION + DTE/VRP PLATEAU AUDIT (2.17Y REAL DERIBIT DVOL)")
    print("=" * 148)

    raw = json.loads(r2.CANDLE_CACHE.read_text())
    t_first = max(int(raw["BTCUSD"][0]["time"]), int(raw["ETHUSD"][0]["time"]))
    t_last = min(int(raw["BTCUSD"][-1]["time"]), int(raw["ETHUSD"][-1]["time"]))
    dvol_all = r2.load_dvol(t_first, t_last)
    f_btc = {int(r["time"]): float(r["close"]) for r in raw["FUNDING:BTCUSD"]}
    f_eth = {int(r["time"]): float(r["close"]) for r in raw["FUNDING:ETHUSD"]}
    a_btc = r2.prepare_asset("BTCUSD", raw["BTCUSD"], dvol_all["BTC"], f_btc)
    a_eth = r2.prepare_asset("ETHUSD", raw["ETHUSD"], dvol_all["ETH"], f_eth)
    total_days = (t_last - t_first) / 86400.0

    # Pre-registered structural tests:
    # A. Settlement & Exit Mechanics on S3 (7d 22d/8d IC, VRP>=1.25)
    # B. Leg Decomposition: Call-Spread only vs Put-Spread only vs Full IC
    # C. DTE Plateau: 7d vs 14d vs 21d (Hold to Settlement, 18% GST)
    # D. VRP Threshold Plateau on 14d Hold-to-Expiry IC: 1.10, 1.15, 1.20, 1.25, 1.30
    # E. Wing Width / Delta Structure: 22d/8d vs 25d/10d vs 30d/10d vs 20d/5d
    # F. Vol-Crush Filter (rv1 <= rv7) & Contrarian-Funding Hold-to-Expiry
    def run_suite(fee_rate: float, spread_mult: float, vrp_mode: str) -> list[dict[str, Any]]:
        specs = [
            # Baseline comparison (early exit + 18% GST)
            ("A0: 7d IC 22/8 VRP>=1.25 (50%TP/1.5SL+GST)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=False, tp_frac=0.50, sl_credit_mult=1.5)),
            # A. Hold-to-Settlement ($0 OTM exit spread & $0 OTM fee)
            ("A1: 7d IC 22/8 VRP>=1.25 (Hold-to-Expiry)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True, tp_frac=None, sl_credit_mult=None)),
            ("A2: 7d IC 22/8 VRP>=1.25 (Hold+2xSL)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True, tp_frac=None, sl_credit_mult=2.0)),
            ("A3: 7d IC 22/8 VRP>=1.25 (Hold+VolCrush)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True, require_vol_crush=True)),
            # B. Leg Decomposition (Call vs Put)
            ("B1: 7d CALL-SPREAD 22/8 VRP>=1.25 (Hold)",
             dict(kind="CALL_SPREAD", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("B2: 7d PUT-SPREAD  22/8 VRP>=1.25 (Hold)",
             dict(kind="PUT_SPREAD", vrp_min=1.25, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            # C. DTE Plateau (Hold to Settlement, 22d/8d, VRP>=1.25)
            ("C1: 14d IC 22/8 VRP>=1.25 (Hold-to-Expiry)",
             dict(kind="IC", vrp_min=1.25, dte_days=14.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("C2: 21d IC 22/8 VRP>=1.25 (Hold-to-Expiry)",
             dict(kind="IC", vrp_min=1.25, dte_days=21.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            # D. VRP Threshold Plateau (7d Hold-to-Expiry IC 22/8)
            ("D1: 7d IC 22/8 VRP>=1.10 (Hold)",
             dict(kind="IC", vrp_min=1.10, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("D2: 7d IC 22/8 VRP>=1.15 (Hold)",
             dict(kind="IC", vrp_min=1.15, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("D3: 7d IC 22/8 VRP>=1.20 (Hold)",
             dict(kind="IC", vrp_min=1.20, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("D4: 7d IC 22/8 VRP>=1.30 (Hold)",
             dict(kind="IC", vrp_min=1.30, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            # E. Delta / Wing Width Plateau (7d Hold-to-Expiry IC, VRP>=1.25)
            ("E1: 7d IC 25/10 VRP>=1.25 (Hold)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.25, wing_delta=0.10, hold_to_expiry=True)),
            ("E2: 7d IC 30/10 VRP>=1.25 (Hold)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.30, wing_delta=0.10, hold_to_expiry=True)),
            ("E3: 7d IC 20/05 VRP>=1.25 (Hold)",
             dict(kind="IC", vrp_min=1.25, dte_days=7.0, short_delta=0.20, wing_delta=0.05, hold_to_expiry=True)),
            # F. Contrarian-Funding Hold-to-Expiry (7d & 14d)
            ("F1: 7d Contrarian-Fund 22/8 VRP>=1.10 (Hold)",
             dict(kind="CONTRARIAN_FUND", vrp_min=1.10, dte_days=7.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
            ("F2: 14d Contrarian-Fund 22/8 VRP>=1.10 (Hold)",
             dict(kind="CONTRARIAN_FUND", vrp_min=1.10, dte_days=14.0, short_delta=0.22, wing_delta=0.08, hold_to_expiry=True)),
        ]
        out = []
        for lbl, kw in specs:
            trs = (simulate_short_v2(a_btc, fee_rate=fee_rate, spread_mult=spread_mult, vrp_mode=vrp_mode, **kw)
                   + simulate_short_v2(a_eth, fee_rate=fee_rate, spread_mult=spread_mult, vrp_mode=vrp_mode, **kw))
            ev = r2.eval_portfolio(lbl, trs, total_days, risk_pct=0.02)
            ev["avg_cred_w"] = float(np.mean([t["credit_pct_w"] for t in trs])) * 100.0 if trs else 0.0
            ev["trs"] = trs
            out.append(ev)
        return out

    def print_tbl(title: str, results: list[dict[str, Any]]) -> None:
        print(f"\n--- {title} ---")
        p_holm = r2.holm_bonferroni([r["p_one"] for r in results])
        print(f"{'Strategy':46s} | {'N':>3s} | {'WR':>5s} | {'Cr/W':>5s} | {'Mean/Rsk':>8s} | {'Y1(24-25)':>9s} | {'Y2(25-26)':>9s} | {'BTC':>6s} | {'ETH':>6s} | {'TotEq':>7s} | {'MaxDD':>6s} | {'AnnSR':>5s} | {'p(Holm)':>12s}")
        print("-" * 148)
        for r, ph in zip(results, p_holm):
            if r["n"] < 5:
                continue
            print(
                f"{r['label']:46s} | {r['n']:3d} | {r['wr']:4.1f}% | {r['avg_cred_w']:4.1f}% | {r['mean']:+7.2f}% | "
                f"{r['y1']:+8.2f}% | {r['y2']:+8.2f}% | {r['btc']:+5.1f}% | {r['eth']:+5.1f}% | "
                f"{r['tot_ret']:+6.1f}% | {r['max_dd']:+5.1f}% | {r['ann_sr']:+5.2f} | {r['p_one']:.3f}({ph:.3f})"
            )

    res1 = run_suite(fee_rate=0.0001, spread_mult=1.0, vrp_mode="real_dvol")
    print_tbl("LENS 1 (PRIMARY + 18% GST): REAL DERIBIT DVOL + 1bp MAKER*1.18 + 1x LIVE SPREAD", res1)

    res2 = run_suite(fee_rate=0.0003, spread_mult=2.0, vrp_mode="real_dvol")
    print_tbl("LENS 2 (FRICTION STRESS + 18% GST): REAL DERIBIT DVOL + 3bp TAKER*1.18 + 2x LIVE SPREAD", res2)

    res3 = run_suite(fee_rate=0.0001, spread_mult=1.0, vrp_mode="zero_vrp")
    print_tbl("LENS 3 (ADVERSARIAL ZERO-VRP NULL + 18% GST): ATM IV = 7d RV (ZERO VRP SUBSIDY)", res3)

    # Tail & worst-loss check on top candidates under Lens 1
    print("\n--- CRASH-TAIL & DISTRIBUTION AUDIT (LENS 1, +18% GST) ---")
    for r in res1:
        if r["label"].startswith(("A0:", "A1:", "B1:", "B2:", "C1:", "E2:", "F1:")):
            rs = sorted([t["ret"] * 100.0 for t in r["trs"]])
            whys: dict[str, int] = {}
            for t in r["trs"]:
                whys[t["why"]] = whys.get(t["why"], 0) + 1
            print(
                f"{r['label']:46s} | N={len(rs):3d} | p05={np.percentile(rs,5):+6.1f}% "
                f"p25={np.percentile(rs,25):+6.1f}% p50={np.percentile(rs,50):+6.1f}% "
                f"p95={np.percentile(rs,95):+6.1f}% worst={rs[0]:+6.1f}% | exits={whys}"
            )
    print(f"\nWALL TIME: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
