#!/usr/bin/env python3
"""
RUNG 2C FORENSIC FALSIFICATION & REAL-EXECUTION AUDIT
Tries to DESTROY both F1 (7d Contrarian-Fund) and A1 (7d IC Hold-to-Expiry):
  1. Inspects raw FUNDING:BTCUSD / ETHUSD timestamps & distributions for any lookahead or sparsity.
  2. Ablates F1 into 6 components (SuperTrend-only, Anti-ST, Fund-only, Anti-Fund, +1h/+4h/+8h/+24h delay).
  3. Prints F1 trade breakdown by asset, side (Call vs Put), half-year, and 7d spot move distribution.
  4. Measures REAL 7d ATM IV vs 30d Deribit DVOL ratio from live Delta India snapshots.
  5. Stress-tests A1 & F1 under:
     - Term-Structure Contango (7d IV = 0.90x DVOL and 0.85x DVOL)
     - Strict Friday 12:00 UTC Weekly Expiry Alignment (real Delta India calendar!)
     - Simultaneous BTC+ETH portfolio drawdown, monthly P&L, and $588 minimum-lot feasibility.
"""
from __future__ import annotations
import datetime as dt
import glob
import gzip
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

CRYPTO_ROOT = Path("/home/ubuntu/ovaiq-crypto")
sys.path.insert(0, str(CRYPTO_ROOT))

import pricing
import run_rung2_vol_shootout as r2
import run_rung2b_plateau_and_gst as r2b


def inspect_funding_and_snapshots(raw: dict[str, Any], dvol_all: dict[str, dict[int, float]]) -> None:
    print("\n--- 1. FORENSIC CHECK: RAW FUNDING SERIES & ALIGNMENT ---")
    for sym in ("BTCUSD", "ETHUSD"):
        cs = raw[sym]
        fs = raw[f"FUNDING:{sym}"]
        c_ts = [int(c["time"]) for c in cs]
        f_ts = [int(c["time"]) for c in fs]
        f_vals = np.asarray([float(c["close"]) for c in fs], dtype=np.float64)
        overlap = len(set(c_ts) & set(f_ts))
        diffs = np.diff(f_ts) if len(f_ts) > 1 else np.asarray([])
        nonzero = float(np.mean(np.abs(f_vals) > 1e-12)) * 100.0
        # Check if funding changes every 1h or only every 8h
        chg = np.abs(np.diff(f_vals)) > 1e-12
        chg_pct = float(np.mean(chg)) * 100.0
        print(
            f"  FUNDING:{sym}: n={len(fs)} overlap_with_spot={overlap}/{len(cs)} "
            f"dt_median={np.median(diffs):.0f}s nonzero={nonzero:.1f}% hourly_change={chg_pct:.1f}% "
            f"min={np.min(f_vals):.6f} med={np.median(f_vals):.6f} max={np.max(f_vals):.6f}"
        )
        print(f"    sample first 6 bars: {[(fs[k]['time'], round(float(fs[k]['close']), 6)) for k in range(6)]}")
        print(f"    sample last  6 bars: {[(fs[k]['time'], round(float(fs[k]['close']), 6)) for k in range(-6, 0)]}")

    print("\n--- 2. LIVE DELTA INDIA SNAPSHOT AUDIT (gzipped *.jsonl.gz): 7d ATM IV vs DERIBIT 30d DVOL, SPREADS & LOT SIZE ---")
    snap_files = sorted((CRYPTO_ROOT / "data" / "snapshots").glob("*.jsonl.gz"))
    print(f"  Total live snapshot files: {len(snap_files)}")
    if not snap_files:
        return
    step = max(1, len(snap_files) // 120)
    sampled = snap_files[::step]
    ratios: dict[str, list[float]] = {"BTC": [], "ETH": []}
    dte_buckets: dict[str, list[tuple[float, float, float]]] = {"BTC": [], "ETH": []}
    strike_gaps: dict[str, list[float]] = {"BTC": [], "ETH": []}
    spread_22d: dict[str, list[float]] = {"BTC": [], "ETH": []}
    spread_08d: dict[str, list[float]] = {"BTC": [], "ETH": []}
    spread_width_usd: dict[str, list[float]] = {"BTC": [], "ETH": []}
    credit_pct_live: dict[str, list[float]] = {"BTC": [], "ETH": []}
    ts_min, ts_max = 10**18, 0
    for sf in sampled:
        try:
            with gzip.open(sf, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    ts = int(rec.get("ts") or rec.get("time") or 0)
                    if ts <= 0:
                        continue
                    ts_min = min(ts_min, ts)
                    ts_max = max(ts_max, ts)
                    ts_hr = (ts // 3600) * 3600
                    rows = rec.get("tickers") or []
                    by_ue: dict[tuple[str, str], list[dict[str, Any]]] = {}
                    for r in rows:
                        s = r.get("symbol", "")
                        if not (s.startswith("C-") or s.startswith("P-")):
                            continue
                        parts = s.split("-")
                        if len(parts) != 4:
                            continue
                        cur = parts[1]
                        exp_s = parts[3]
                        if cur not in ("BTC", "ETH"):
                            continue
                        by_ue.setdefault((cur, exp_s), []).append(r)

                    for (cur, exp_s), items in by_ue.items():
                        spot = 0.0
                        for it in items:
                            sp_v = float(it.get("spot_price") or it.get("underlying_price") or 0.0)
                            if sp_v > 0:
                                spot = sp_v
                                break
                        if spot <= 0:
                            continue
                        try:
                            d_exp = dt.datetime.strptime(exp_s, "%d%m%y").replace(
                                hour=12, tzinfo=dt.timezone.utc
                            )
                            dte = (d_exp.timestamp() - ts) / 86400.0
                        except Exception:
                            continue
                        if not (4.0 <= dte <= 11.0):
                            continue
                        strikes = sorted({float(it["symbol"].split("-")[2]) for it in items})
                        if len(strikes) >= 3:
                            near = [k for k in strikes if 0.85 * spot <= k <= 1.15 * spot]
                            if len(near) >= 2:
                                gaps = np.diff(near)
                                strike_gaps[cur].append(float(np.median(gaps)) / spot * 100.0)

                        atm_ivs = []
                        best_22_c = None
                        best_08_c = None
                        best_22_p = None
                        best_08_p = None
                        for it in items:
                            g = it.get("greeks") or {}
                            q = it.get("quotes") or {}
                            try:
                                delta = abs(float(g.get("delta") or 0.0))
                                bid = float(q.get("best_bid") or 0.0)
                                ask = float(q.get("best_ask") or 0.0)
                                b_iv = float(q.get("bid_iv") or 0.0)
                                a_iv = float(q.get("ask_iv") or 0.0)
                                iv = 0.5 * (b_iv + a_iv) if (b_iv > 0 and a_iv > 0) else float(q.get("mark_iv") or it.get("mark_iv") or 0.0)
                                k_st = float(it.get("strike_price") or 0.0)
                            except Exception:
                                continue
                            if iv > 3.0:
                                iv /= 100.0
                            if 0.42 <= delta <= 0.58 and 0.10 <= iv <= 2.5:
                                atm_ivs.append(iv)
                            if bid > 0 and ask > bid:
                                hsp = (ask - bid) / (ask + bid)
                                if 0.17 <= delta <= 0.27:
                                    spread_22d[cur].append(hsp)
                                elif 0.05 <= delta <= 0.12:
                                    spread_08d[cur].append(hsp)
                                is_c = it["symbol"].startswith("C-")
                                if is_c:
                                    if best_22_c is None or abs(delta - 0.22) < best_22_c[0]:
                                        best_22_c = (abs(delta - 0.22), k_st, bid, ask, iv)
                                    if best_08_c is None or abs(delta - 0.08) < best_08_c[0]:
                                        best_08_c = (abs(delta - 0.08), k_st, bid, ask, iv)
                                else:
                                    if best_22_p is None or abs(delta - 0.22) < best_22_p[0]:
                                        best_22_p = (abs(delta - 0.22), k_st, bid, ask, iv)
                                    if best_08_p is None or abs(delta - 0.08) < best_08_p[0]:
                                        best_08_p = (abs(delta - 0.08), k_st, bid, ask, iv)
                        # Live quote sanity check for real 22d/8d credit spreads
                        for s_leg, w_leg, is_c in ((best_22_c, best_08_c, True), (best_22_p, best_08_p, False)):
                            if s_leg and w_leg and s_leg[0] <= 0.06 and w_leg[0] <= 0.04:
                                w_usd = (w_leg[1] - s_leg[1]) if is_c else (s_leg[1] - w_leg[1])
                                if w_usd > 0:
                                    net_cr = s_leg[2] - w_leg[3]  # sell at BID, buy at ASK
                                    spread_width_usd[cur].append(w_usd)
                                    credit_pct_live[cur].append(net_cr / w_usd * 100.0)
                        if atm_ivs:
                            iv_7d = float(np.median(atm_ivs))
                            dv = dvol_all[cur].get(ts_hr)
                            if dv and dv > 0.1:
                                ratios[cur].append(iv_7d / dv)
                                dte_buckets[cur].append((dte, iv_7d, dv))
        except Exception:
            continue
    if ts_max > 0:
        t0_s = dt.datetime.fromtimestamp(ts_min, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        t1_s = dt.datetime.fromtimestamp(ts_max, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        print(f"  Snapshot date span ({len(sampled)} sampled files): {t0_s} .. {t1_s}")

    for cur in ("BTC", "ETH"):
        c_val = 0.001 if cur == "BTC" else 0.01
        if ratios[cur]:
            arr = np.asarray(ratios[cur])
            print(
                f"  {cur} Live 4-11 DTE ATM IV / Deribit 30d DVOL: n={len(arr)} "
                f"p10={np.percentile(arr,10):.3f} med={np.median(arr):.3f} "
                f"mean={np.mean(arr):.3f} p90={np.percentile(arr,90):.3f}"
            )
            ivs = [x[1] * 100 for x in dte_buckets[cur]]
            dvs = [x[2] * 100 for x in dte_buckets[cur]]
            print(f"    Live Delta 4-11d ATM IV med={np.median(ivs):.1f}% vs Deribit 30d DVOL med={np.median(dvs):.1f}%")
        if strike_gaps[cur]:
            print(f"    {cur} ATM strike spacing: median={np.median(strike_gaps[cur]):.2f}% of spot")
        if spread_22d[cur]:
            print(
                f"    {cur} 17-27d half-spread: med={np.median(spread_22d[cur])*100:.2f}% "
                f"p75={np.percentile(spread_22d[cur],75)*100:.2f}% (n={len(spread_22d[cur])})"
            )
        if spread_08d[cur]:
            print(
                f"    {cur} 05-12d half-spread: med={np.median(spread_08d[cur])*100:.2f}% "
                f"p75={np.percentile(spread_08d[cur],75)*100:.2f}% (n={len(spread_08d[cur])})"
            )
        if spread_width_usd[cur]:
            w_med = float(np.median(spread_width_usd[cur]))
            cr_med = float(np.median(credit_pct_live[cur]))
            max_loss_1c = w_med * (1.0 - cr_med / 100.0) * c_val
            print(
                f"    {cur} LIVE 22d/8d Spread Quote Check (sell BID, buy ASK): n={len(spread_width_usd[cur])} "
                f"width_med=${w_med:.0f} | net_credit/width med={cr_med:.1f}% | 1-contract max-loss=${max_loss_1c:.2f} (contract_value={c_val})"
            )


def simulate_forensic(
    asset: dict[str, Any],
    *,
    mode: str,
    vrp_min: float = 1.10,
    dte_days: float = 7.0,
    short_delta: float = 0.22,
    wing_delta: float = 0.08,
    delay_h: int = 0,
    iv_term_mult: float = 1.0,
    friday_only: bool = False,
    fee_rate: float = 0.0001,
    spread_mult: float = 1.0,
    vrp_mode: str = "real_dvol",
    gst: float = 0.18,
    fz_thresh: float = 1.0,
) -> list[dict[str, Any]]:
    sym = asset["sym"]
    ts, cl = asset["ts"], asset["closes"]
    rv1, rv7, har, dvol = asset["rv1"], asset["rv7"], asset["har"], asset["dvol"]
    has_dvol, f_z = asset["has_dvol"], asset["f_z"]
    bands = asset["bands"]
    n = len(ts)
    hold_h_default = int(dte_days * 24)

    def _atm_iv(idx: int) -> float:
        base = float(rv7[idx]) if vrp_mode == "zero_vrp" else float(dvol[idx])
        return max(0.10, base * iv_term_mult)

    def _next_friday_12utc_idx(cur_i: int) -> int | None:
        """Find exact bar index of next Friday 12:00 UTC that is 4.0..8.5 days away."""
        t0 = int(ts[cur_i])
        d0 = dt.datetime.fromtimestamp(t0, tz=dt.timezone.utc)
        # Days until Friday (weekday == 4)
        days_ahead = (4 - d0.weekday()) % 7
        cand = dt.datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=days_ahead)
        dte = (cand.timestamp() - t0) / 86400.0
        if dte < 4.0:
            cand += dt.timedelta(days=7)
            dte = (cand.timestamp() - t0) / 86400.0
        if not (4.0 <= dte <= 8.5):
            return None
        target_ts = int(cand.timestamp())
        # Map to closest bar index
        est_i = cur_i + int(round((target_ts - t0) / 3600.0))
        if est_i >= n:
            return None
        # Adjust locally if missing bars
        while est_i < n - 1 and int(ts[est_i]) < target_ts:
            est_i += 1
        while est_i > cur_i + 24 and int(ts[est_i]) > target_ts:
            est_i -= 1
        return est_i

    trades: list[dict[str, Any]] = []
    i = 720
    while i < n - hold_h_default - delay_h - 48:
        if not has_dvol[i] or bands[i] is None:
            i += 1
            continue
        vrp = float(dvol[i]) / max(float(har[i]), 0.10)
        if vrp < vrp_min:
            i += 1
            continue

        st_dir = int(bands[i][0])
        fz = float(f_z[i])
        legs_spec: list[tuple[bool, float, int]] = []
        side_lbl = ""

        if mode == "IC":
            legs_spec = [
                (True, short_delta, -1), (True, wing_delta, +1),
                (False, short_delta, -1), (False, wing_delta, +1),
            ]
            side_lbl = "IC"
        elif mode == "F1_CONTRARIAN":
            if fz >= fz_thresh and st_dir <= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            elif fz <= -fz_thresh and st_dir >= 0:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "ST_ONLY":
            if st_dir <= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            else:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "ST_ANTI":
            if st_dir >= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            else:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "FUND_ONLY":
            if fz >= fz_thresh:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            elif fz <= -fz_thresh:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "FUND_ANTI_WITH_ST":
            # Same SuperTrend alignment, OPPOSITE funding sign
            if fz <= -fz_thresh and st_dir <= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            elif fz >= fz_thresh and st_dir >= 0:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "FUND_ANTI_ALONE":
            # Opposite funding sign alone
            if fz <= -fz_thresh:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            elif fz >= fz_thresh:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"
        elif mode == "F1_WITH_ST_ZERO_GAP":
            # Strictly check bar i-1 funding vs bar i spot (explicit 1-bar lag)
            fz_prev = float(f_z[i - 1])
            st_prev = int(bands[i - 1][0]) if bands[i - 1] is not None else 0
            if fz_prev >= fz_thresh and st_prev <= 0:
                legs_spec = [(True, short_delta, -1), (True, wing_delta, +1)]
                side_lbl = "CALL_SPREAD"
            elif fz_prev <= -fz_thresh and st_prev >= 0:
                legs_spec = [(False, short_delta, -1), (False, wing_delta, +1)]
                side_lbl = "PUT_SPREAD"

        if not legs_spec:
            i += 1
            continue

        ent_i = i + delay_h
        if friday_only:
            ex_i = _next_friday_12utc_idx(ent_i)
            if ex_i is None:
                i += 1
                continue
            tt0 = max((int(ts[ex_i]) - int(ts[ent_i])) / (86400.0 * 365.0), 1e-4)
        else:
            ex_i = ent_i + hold_h_default
            if ex_i >= n:
                break
            tt0 = dte_days / 365.0

        s0 = float(cl[ent_i])
        atm0 = _atm_iv(ent_i)
        built: list[tuple[bool, float, int]] = []
        net_credit = 0.0
        entry_fees = 0.0
        for is_call, td, qsign in legs_spec:
            iv_init = r2.delta_smile_iv(atm0, td, is_call)
            k_st = r2.bisect_strike(s0, tt0, iv_init, td, is_call)
            _, bid, ask, _ = r2.price_leg_with_smile(s0, k_st, tt0, atm0, is_call, sym, spread_mult=spread_mult)
            fill_px = bid if qsign < 0 else ask
            net_credit += (-qsign) * fill_px
            entry_fees += r2b.fee_gst(s0, fill_px, fee_rate=fee_rate, gst=gst)
            built.append((is_call, k_st, qsign))

        put_ks = sorted(k for ic, k, _ in built if not ic)
        call_ks = sorted(k for ic, k, _ in built if ic)
        put_w = (put_ks[-1] - put_ks[0]) if len(put_ks) == 2 else 0.0
        call_w = (call_ks[-1] - call_ks[0]) if len(call_ks) == 2 else 0.0
        width = max(put_w, call_w)
        net_credit_after_entry = net_credit - entry_fees
        max_loss = width - net_credit_after_entry
        if net_credit_after_entry <= 0.0 or max_loss <= 0.0 or (net_credit_after_entry / width) < 0.04:
            i += 1
            continue

        s_ex = float(cl[ex_i])
        close_cost = 0.0
        close_fees = 0.0
        for is_call, k_st, qsign in built:
            intr = max(0.0, s_ex - k_st) if is_call else max(0.0, k_st - s_ex)
            close_cost += (-qsign) * intr
            if intr > 0.0:
                close_fees += r2b.fee_gst(s_ex, intr, fee_rate=fee_rate, gst=gst)

        pnl = net_credit_after_entry - close_cost - close_fees
        ret_on_risk = max(-1.0, pnl / max_loss)
        spot_ret = (s_ex - s0) / s0
        trades.append({
            "sym": sym, "side": side_lbl, "ent_ts": int(ts[ent_i]), "ex_ts": int(ts[ex_i]),
            "ret": ret_on_risk, "hold_h": ex_i - ent_i, "why": "expiry_0d",
            "credit_pct_w": net_credit_after_entry / width, "vrp": vrp,
            "fz": fz, "st_dir": st_dir, "spot_ret": spot_ret,
            "s0": s0, "s_ex": s_ex, "strikes": [round(k, 1) for _, k, _ in built],
        })
        i = ex_i + 1
    return trades


def eval_pair(label: str, a_btc: dict[str, Any], a_eth: dict[str, Any], total_days: float, **kw: Any) -> dict[str, Any]:
    tb = simulate_forensic(a_btc, **kw)
    te = simulate_forensic(a_eth, **kw)
    trs = tb + te
    ev = r2.eval_portfolio(label, trs, total_days, risk_pct=0.02)
    ev["trs"] = trs
    ev["avg_cred_w"] = float(np.mean([t["credit_pct_w"] for t in trs])) * 100.0 if trs else 0.0
    return ev


def print_rows(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n--- {title} ---")
    p_holm = r2.holm_bonferroni([r["p_one"] for r in rows])
    print(f"{'Strategy':50s} | {'N':>4s} | {'WR':>5s} | {'Cr/W':>5s} | {'Mean/Rsk':>8s} | {'Y1(24-25)':>9s} | {'Y2(25-26)':>9s} | {'BTC':>6s} | {'ETH':>6s} | {'TotEq':>7s} | {'MaxDD':>6s} | {'AnnSR':>6s} | {'p(Holm)':>12s}")
    print("-" * 160)
    for r, ph in zip(rows, p_holm):
        print(
            f"{r['label']:50s} | {r['n']:4d} | {r['wr']:4.1f}% | {r['avg_cred_w']:4.1f}% | "
            f"{r['mean']:+7.2f}% | {r['y1']:+8.2f}% | {r['y2']:+8.2f}% | "
            f"{r['btc']:+5.1f}% | {r['eth']:+5.1f}% | {r['tot_ret']:+6.1f}% | "
            f"{r['max_dd']:+5.1f}% | {r['ann_sr']:+5.2f} | {r['p_one']:.3f}({ph:.3f})"
        )


def analyze_trades_detail(label: str, trs: list[dict[str, Any]]) -> None:
    print(f"\n--- DETAILED TRADE AUDIT: {label} (N={len(trs)}) ---")
    calls = [t for t in trs if t["side"] == "CALL_SPREAD"]
    puts = [t for t in trs if t["side"] == "PUT_SPREAD"]
    for name, grp in [("ALL", trs), ("CALL_SPREAD (st<=0, fz>=+1)", calls), ("PUT_SPREAD (st>=0, fz<=-1)", puts)]:
        if not grp:
            continue
        rets = [t["ret"] * 100.0 for t in grp]
        srets = [t["spot_ret"] * 100.0 for t in grp]
        wr = np.mean([x > 0 for x in rets]) * 100.0
        print(
            f"  {name:30s}: N={len(grp):3d} WR={wr:5.1f}% MeanRsk={np.mean(rets):+6.2f}% "
            f"Spot7d[med={np.median(srets):+5.1f}%, mean={np.mean(srets):+5.1f}%, "
            f"min={np.min(srets):+5.1f}%, max={np.max(srets):+5.1f}%]"
        )
    # Quarterly breakdown
    by_q: dict[str, list[dict[str, Any]]] = {}
    for t in trs:
        d = dt.datetime.fromtimestamp(t["ent_ts"], tz=dt.timezone.utc)
        q = f"{d.year}-Q{(d.month - 1)//3 + 1}"
        by_q.setdefault(q, []).append(t)
    print("  Quarterly breakdown:")
    for q in sorted(by_q):
        grp = by_q[q]
        rets = [t["ret"] * 100.0 for t in grp]
        wr = np.mean([x > 0 for x in rets]) * 100.0
        sides = f"C={sum(1 for t in grp if t['side']=='CALL_SPREAD')}/P={sum(1 for t in grp if t['side']=='PUT_SPREAD')}"
        print(f"    {q}: N={len(grp):2d} ({sides:9s}) WR={wr:5.1f}% Mean={np.mean(rets):+6.2f}% Worst={np.min(rets):+6.1f}%")
    # Show worst 5 trades
    worst5 = sorted(trs, key=lambda x: x["ret"])[:5]
    print("  5 worst trades:")
    for t in worst5:
        d = dt.datetime.fromtimestamp(t["ent_ts"], tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(
            f"    {d} {t['sym']:6s} {t['side']:11s} fz={t['fz']:+5.2f} st={t['st_dir']:+d} "
            f"vrp={t['vrp']:.2f} spot7d={t['spot_ret']*100:+6.2f}% ret={t['ret']*100:+6.1f}% K={t['strikes']}"
        )


def analyze_simultaneous_portfolio(label: str, trs: list[dict[str, Any]], risk_pct: float = 0.02) -> None:
    """Check simultaneous BTC+ETH weekly drawdowns, worst month, and overlapping crashes."""
    print(f"\n--- PORTFOLIO CORRELATION & WORST-MONTH AUDIT: {label} (risk={risk_pct*100:.1f}%/asset) ---")
    by_month: dict[str, float] = {}
    by_week: dict[str, list[dict[str, Any]]] = {}
    for t in sorted(trs, key=lambda x: x["ex_ts"]):
        d = dt.datetime.fromtimestamp(t["ex_ts"], tz=dt.timezone.utc)
        m = f"{d.year}-{d.month:02d}"
        iso = d.isocalendar()
        w = f"{iso.year}-W{iso.week:02d}"
        by_month[m] = by_month.get(m, 0.0) + risk_pct * t["ret"] * 100.0
        by_week.setdefault(w, []).append(t)
    m_vals = list(by_month.values())
    pos_m = sum(1 for v in m_vals if v > 0)
    worst_m = min(by_month.items(), key=lambda kv: kv[1])
    best_m = max(by_month.items(), key=lambda kv: kv[1])
    # Check weeks where BOTH BTC and ETH lost money
    dual_loss_weeks = []
    for w, grp in by_week.items():
        b_los = [t for t in grp if t["sym"] == "BTCUSD" and t["ret"] < 0]
        e_los = [t for t in grp if t["sym"] == "ETHUSD" and t["ret"] < 0]
        if b_los and e_los:
            tot_w = sum(risk_pct * t["ret"] * 100.0 for t in grp)
            dual_loss_weeks.append((w, tot_w, [round(t["ret"] * 100, 1) for t in grp]))
    print(
        f"  Active months: {len(m_vals)} | Positive months: {pos_m}/{len(m_vals)} ({pos_m/len(m_vals)*100:.0f}%) | "
        f"Worst month: {worst_m[0]} ({worst_m[1]:+.2f}%) | Best month: {best_m[0]} ({best_m[1]:+.2f}%)"
    )
    print(f"  Dual BTC+ETH simultaneous losing weeks: {len(dual_loss_weeks)}")
    for w, tot_w, rlist in sorted(dual_loss_weeks, key=lambda x: x[1])[:5]:
        print(f"    {w}: portfolio_wk_pnl={tot_w:+.2f}% | trade_rets={rlist}")


def main() -> None:
    t0 = time.perf_counter()
    raw = json.loads(r2.CANDLE_CACHE.read_text())
    t_first = max(int(raw["BTCUSD"][0]["time"]), int(raw["ETHUSD"][0]["time"]))
    t_last = min(int(raw["BTCUSD"][-1]["time"]), int(raw["ETHUSD"][-1]["time"]))
    dvol_all = r2.load_dvol(t_first, t_last)
    f_btc = {int(r["time"]): float(r["close"]) for r in raw["FUNDING:BTCUSD"]}
    f_eth = {int(r["time"]): float(r["close"]) for r in raw["FUNDING:ETHUSD"]}
    a_btc = r2.prepare_asset("BTCUSD", raw["BTCUSD"], dvol_all["BTC"], f_btc)
    a_eth = r2.prepare_asset("ETHUSD", raw["ETHUSD"], dvol_all["ETH"], f_eth)
    total_days = (t_last - t_first) / 86400.0

    inspect_funding_and_snapshots(raw, dvol_all)

    # 3. F1 ABLATION & LOOKAHEAD DESTRUCTION MATRIX (Lens 1 + Lens 3 Zero-VRP)
    ablation_specs = [
        ("F1: Contrarian-Fund + ST (vrp>=1.10, delay=0h)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, delay_h=0)),
        ("F1_VRP0: Contrarian-Fund + ST (NO VRP filter!)", dict(mode="F1_CONTRARIAN", vrp_min=0.0, delay_h=0)),
        ("F1_LAG1: Contrarian-Fund + ST (explicit 1h lag)", dict(mode="F1_WITH_ST_ZERO_GAP", vrp_min=1.10, delay_h=0)),
        ("F1_D4H: Contrarian-Fund + ST (+4h entry delay)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, delay_h=4)),
        ("F1_D12H: Contrarian-Fund + ST (+12h entry delay)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, delay_h=12)),
        ("F1_D24H: Contrarian-Fund + ST (+24h entry delay)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, delay_h=24)),
        ("ABL1_ST_ONLY: SuperTrend-Aligned ONLY (no fund)", dict(mode="ST_ONLY", vrp_min=1.10)),
        ("ABL2_ST_ANTI: ANTI-SuperTrend ONLY (fade trend)", dict(mode="ST_ANTI", vrp_min=1.10)),
        ("ABL3_FUND_ONLY: Contrarian-Fund ONLY (no ST)", dict(mode="FUND_ONLY", vrp_min=1.10)),
        ("ABL4_FUND_ANTI_ST: Same ST + OPPOSITE Funding", dict(mode="FUND_ANTI_WITH_ST", vrp_min=1.10)),
        ("ABL5_FUND_ANTI_ALONE: OPPOSITE Funding ONLY", dict(mode="FUND_ANTI_ALONE", vrp_min=1.10)),
        ("F1_FZ05: Contrarian-Fund + ST (|fz|>=0.5)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, fz_thresh=0.5)),
        ("F1_FZ15: Contrarian-Fund + ST (|fz|>=1.5)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, fz_thresh=1.5)),
    ]
    rows_l1 = [eval_pair(lbl, a_btc, a_eth, total_days, fee_rate=0.0001, spread_mult=1.0, vrp_mode="real_dvol", **kw) for lbl, kw in ablation_specs]
    print_rows("3A. F1 FORENSIC ABLATION & DELAY MATRIX (LENS 1: 1bp+GST, 1x SPREAD)", rows_l1)

    rows_l3 = [eval_pair(lbl, a_btc, a_eth, total_days, fee_rate=0.0001, spread_mult=1.0, vrp_mode="zero_vrp", **kw) for lbl, kw in ablation_specs]
    print_rows("3B. F1 FORENSIC ABLATION & DELAY MATRIX (LENS 3: ZERO-VRP NULL, IV=rv7)", rows_l3)

    # Detailed trade inspection of F1 and ST_ONLY and FUND_ONLY
    analyze_trades_detail("F1: Contrarian-Fund + ST (vrp>=1.10)", rows_l1[0]["trs"])
    analyze_trades_detail("ABL1_ST_ONLY (no funding filter)", rows_l1[6]["trs"])
    analyze_trades_detail("ABL3_FUND_ONLY (no SuperTrend)", rows_l1[8]["trs"])

    # 4. TERM-STRUCTURE CONTANGO & REAL FRIDAY-12:00-UTC EXPIRY STRESS ON A1 AND F1
    stress_specs = [
        ("A1_BASE: 7d IC 22/8 VRP>=1.25 (1.00x DVOL, roll)", dict(mode="IC", vrp_min=1.25, iv_term_mult=1.00, friday_only=False)),
        ("A1_CONT90: 7d IC 22/8 VRP>=1.25 (0.90x DVOL)", dict(mode="IC", vrp_min=1.25, iv_term_mult=0.90, friday_only=False)),
        ("A1_CONT85: 7d IC 22/8 VRP>=1.25 (0.85x DVOL)", dict(mode="IC", vrp_min=1.25, iv_term_mult=0.85, friday_only=False)),
        ("A1_FRI: 7d IC 22/8 VRP>=1.25 (REAL FRI 12UTC)", dict(mode="IC", vrp_min=1.25, iv_term_mult=1.00, friday_only=True)),
        ("A1_FRI_C90: 7d IC 22/8 (REAL FRI + 0.90x DVOL)", dict(mode="IC", vrp_min=1.25, iv_term_mult=0.90, friday_only=True)),
        ("A1_FRI_L2: 7d IC (REAL FRI + 3bp + 2x SPREAD)", dict(mode="IC", vrp_min=1.25, iv_term_mult=1.00, friday_only=True, fee_rate=0.0003, spread_mult=2.0)),
        ("A1_FRI_C90_L2: 7d IC (FRI + 0.90x + 3bp + 2x)", dict(mode="IC", vrp_min=1.25, iv_term_mult=0.90, friday_only=True, fee_rate=0.0003, spread_mult=2.0)),
        ("F1_BASE: 7d ContrFund (1.00x DVOL, roll)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, iv_term_mult=1.00, friday_only=False)),
        ("F1_CONT85: 7d ContrFund (0.85x DVOL, roll)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, iv_term_mult=0.85, friday_only=False)),
        ("F1_FRI: 7d ContrFund (REAL FRI 12UTC)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, iv_term_mult=1.00, friday_only=True)),
        ("F1_FRI_C90_L2: 7d ContrFund (FRI+0.90x+3bp+2x)", dict(mode="F1_CONTRARIAN", vrp_min=1.10, iv_term_mult=0.90, friday_only=True, fee_rate=0.0003, spread_mult=2.0)),
        ("ST_FRI: 7d ST-ONLY (REAL FRI 12UTC)", dict(mode="ST_ONLY", vrp_min=1.10, iv_term_mult=1.00, friday_only=True)),
        ("ST_FRI_C90_L2: 7d ST-ONLY (FRI+0.90x+3bp+2x)", dict(mode="ST_ONLY", vrp_min=1.10, iv_term_mult=0.90, friday_only=True, fee_rate=0.0003, spread_mult=2.0)),
    ]
    rows_stress = []
    for lbl, kw in stress_specs:
        kw2 = dict(kw)
        fr = kw2.pop("fee_rate", 0.0001)
        sm = kw2.pop("spread_mult", 1.0)
        rows_stress.append(eval_pair(lbl, a_btc, a_eth, total_days, fee_rate=fr, spread_mult=sm, vrp_mode="real_dvol", **kw2))
    print_rows("4. REAL-EXECUTION STRESS: TERM-STRUCTURE CONTANGO (0.90x/0.85x DVOL) & FRIDAY 12:00 UTC EXPIRIES", rows_stress)

    # 5. Simultaneous portfolio audit on A1_FRI and F1_FRI
    analyze_simultaneous_portfolio("A1_FRI (7d IC, Real Friday 12UTC)", rows_stress[3]["trs"], risk_pct=0.02)
    analyze_simultaneous_portfolio("F1_FRI (7d Contrarian-Fund, Real Friday 12UTC)", rows_stress[9]["trs"], risk_pct=0.02)

    print(f"\nFORENSIC AUDIT WALL TIME: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
