#!/usr/bin/env python3
"""Phase 1 Read-Only Diagnostic: 5.7-Year Crypto Volatility Risk Premium (Deribit DVOL vs Forward RV),
5.7-Year Funding-Regime / Contrarian Edge Audit, and Delta Exchange India Live Microstructure Audit.

Zero strategy tuning, zero live code modified.
"""
from __future__ import annotations

import datetime as dt
import glob
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/ubuntu/ovaiq-crypto")
BACKFILL = ROOT / "data_backfill"
SNAP_DIR = ROOT / "data" / "snapshots"
sys.path.insert(0, str(ROOT))
import strategy as cstrat  # noqa: E402

HOURS_PER_YEAR = 365.0 * 24.0


def _pct(arr: list[float] | np.ndarray) -> tuple[float, float, float, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (float("nan"),) * 4
    return (
        float(np.mean(a)),
        float(np.median(a)),
        float(np.percentile(a, 75)),
        float(np.percentile(a, 90)),
    )


def load_hourly_aligned(sym: str) -> dict[str, Any]:
    """Load strictly aligned 1h spot, Deribit DVOL, and causal 8h Binance funding on exact UTC hourly grid."""
    cur = "btc" if sym == "BTC" else "eth"
    k = np.load(BACKFILL / f"binance_{cur}usdt_1h.npz")
    f = np.load(BACKFILL / f"binance_{cur}usdt_funding.npz")
    d = np.load(BACKFILL / f"deribit_{cur}_dvol_1h.npz")

    k_ts = k["ts"].astype(np.int64)
    k_ohlcv = k["ohlcv"].astype(np.float64)
    d_map = {int(t): float(c) for t, c in zip(d["ts"], d["ohlc"][:, 3]) if np.isfinite(c) and c > 0.05}
    f_ts = f["ts"].astype(np.int64)
    f_rate = f["rate"].astype(np.float64)
    f_map = {int(t): float(r) for t, r in zip(f_ts, f_rate)}

    # Keep range where DVOL starts (2021-03-24) through end of funding+klines
    t_start = int(d["ts"][0])
    t_end = int(k_ts[-1])
    mask = (k_ts >= t_start) & (k_ts <= t_end)
    ts = k_ts[mask]
    ohlcv = k_ohlcv[mask]
    n = len(ts)
    closes = ohlcv[:, 3]
    opens = ohlcv[:, 0]
    highs = ohlcv[:, 1]
    lows = ohlcv[:, 2]

    # Align DVOL (causal forward-fill up to 6h for occasional Deribit maintenance gaps)
    dvol = np.full(n, np.nan, dtype=np.float64)
    last_dv = float("nan")
    last_dv_t = -10**12
    for i, t in enumerate(ts):
        v = d_map.get(int(t))
        if v is not None:
            last_dv = v
            last_dv_t = int(t)
            dvol[i] = v
        elif math.isfinite(last_dv) and (int(t) - last_dv_t) <= 6 * 3600:
            dvol[i] = last_dv

    # Align 8h funding strictly causally: at hour t, use most recent settled funding timestamp <= t
    # Store both settlement-level 8h rate (forward-filled across the 8h window) and exact settlement indicator
    fund_8h = np.full(n, np.nan, dtype=np.float64)
    last_f = float("nan")
    last_f_t = -10**12
    for i, t in enumerate(ts):
        v = f_map.get(int(t))
        if v is not None:
            last_f = v
            last_f_t = int(t)
        if math.isfinite(last_f) and (int(t) - last_f_t) <= 24 * 3600:
            fund_8h[i] = last_f

    # Log returns (hourly)
    lrets = np.diff(np.log(closes), prepend=np.nan)

    def trail_rv(win_h: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        sq = lrets ** 2
        cs = np.nancumsum(np.where(np.isfinite(sq), sq, 0.0))
        cnt = np.cumsum(np.isfinite(sq).astype(np.int64))
        for i in range(win_h, n):
            if cnt[i] - cnt[i - win_h] == win_h:
                # Sample std of hourly log-returns annualized by sqrt(8760)
                w = lrets[i - win_h + 1 : i + 1]
                out[i] = float(np.std(w, ddof=1) * math.sqrt(HOURS_PER_YEAR))
        return out

    def fwd_rv(win_h: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(0, n - win_h):
            w = lrets[i + 1 : i + win_h + 1]
            if np.all(np.isfinite(w)):
                out[i] = float(np.std(w, ddof=1) * math.sqrt(HOURS_PER_YEAR))
        return out

    rv1 = trail_rv(24)
    rv7 = trail_rv(168)
    rv30 = trail_rv(720)
    har = np.sqrt(0.35 * rv1**2 + 0.40 * rv7**2 + 0.25 * rv30**2)
    frv7 = fwd_rv(168)
    frv14 = fwd_rv(336)
    frv30 = fwd_rv(720)

    # Forward 7d spot return
    fwd_ret7 = np.full(n, np.nan, dtype=np.float64)
    fwd_ret7[:-168] = (closes[168:] - closes[:-168]) / closes[:-168]

    # Causal 8h funding mean and 7d (168h) z-score (exact parity with f1_shadow.py)
    f_8h_mean = np.full(n, np.nan, dtype=np.float64)
    f_z = np.full(n, np.nan, dtype=np.float64)
    for i in range(168, n):
        w = fund_8h[i - 167 : i + 1]
        if np.all(np.isfinite(w)):
            m8 = float(np.mean(w[-8:]))
            f_8h_mean[i] = m8
            sd = float(np.std(w, ddof=1))
            if sd > 1e-10:
                f_z[i] = (m8 - float(np.mean(w))) / sd

    # Causal 60d (1440h) DVOL z-score
    dvol_z60 = np.full(n, np.nan, dtype=np.float64)
    for i in range(1440, n):
        w = dvol[i - 1439 : i + 1]
        if np.all(np.isfinite(w)):
            sd = float(np.std(w, ddof=1))
            if sd > 1e-6:
                dvol_z60[i] = (dvol[i] - float(np.mean(w))) / sd

    # SuperTrend(10, 3.0) on 1h bars (exact parity with f1_shadow.py)
    candles = [
        {"time": int(ts[i]), "open": float(opens[i]), "high": float(highs[i]), "low": float(lows[i]), "close": float(closes[i])}
        for i in range(n)
    ]
    bands = cstrat.supertrend_bands(candles, 10, 3.0)
    st_dir = np.asarray([int(b[0]) if b is not None else 0 for b in bands], dtype=np.int8)

    # Also compute daily timestamps (UTC 12:00 UTC each day) for non-overlapping daily diagnostics
    utc_str = [dt.datetime.fromtimestamp(int(t), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M") for t in ts]
    is_noon = np.asarray([s.endswith("12:00") for s in utc_str], dtype=bool)
    days = np.asarray([s[:10] for s in utc_str])

    return {
        "sym": sym,
        "ts": ts,
        "days": days,
        "is_noon": is_noon,
        "closes": closes,
        "dvol": dvol,
        "rv1": rv1,
        "rv7": rv7,
        "rv30": rv30,
        "har": har,
        "frv7": frv7,
        "frv14": frv14,
        "frv30": frv30,
        "fwd_ret7": fwd_ret7,
        "fund_8h": fund_8h,
        "f_z": f_z,
        "dvol_z60": dvol_z60,
        "st_dir": st_dir,
    }


def check_delta_vs_binance_funding_parity(btc: dict[str, Any], eth: dict[str, Any]) -> None:
    cache_p = Path("/tmp/ovaiq_crypto_2y_cache.json")
    if not cache_p.exists():
        print("  (Delta 2y cache not present in /tmp; skipping funding parity check)")
        return
    raw = json.loads(cache_p.read_text(encoding="utf-8"))
    print("\n--- CROSS-VENUE FUNDING PARITY CHECK (Binance 8h vs Delta 2y Hourly Funding, 2024-10..2026-11) ---")
    for sym, dkey, dat in [("BTC", "FUNDING:BTCUSD", btc), ("ETH", "FUNDING:ETHUSD", eth)]:
        d_rows = raw.get(dkey, [])
        d_map = {int(r["time"]): float(r["close"]) for r in d_rows}
        xs, ys = [], []
        for t, fv in zip(dat["ts"], dat["fund_8h"]):
            if np.isfinite(fv) and int(t) in d_map:
                # Delta funding is reported in % per 8h (e.g. 0.01 = 0.01% = 0.0001) or decimal
                xs.append(float(fv))
                ys.append(float(d_map[int(t)]))
        if len(xs) > 100:
            xa, ya = np.asarray(xs), np.asarray(ys)
            corr = float(np.corrcoef(xa, ya)[0, 1])
            same_sign = float(np.mean(np.sign(xa) == np.sign(ya)) * 100.0)
            print(f"  {sym}: overlap_hours={len(xs)} | corr(Binance, Delta)={corr:+.3f} | sign_agreement={same_sign:.1f}% | med_Bin={np.median(xa)*10000:.2f}bps med_Delta={np.median(ya):.4f}")


def print_part1(btc: dict[str, Any], eth: dict[str, Any]) -> dict[str, Any]:
    print("=" * 108)
    print("PART 1: 5.7-YEAR CRYPTO VOLATILITY RISK PREMIUM (DERIBIT 30D DVOL vs FORWARD REALIZED VOL) | 2021-03..2026-12")
    print("=" * 108)
    print(f"{'Asset':6s} {'Horizon':7s} {'Split':24s} {'Days':>5s} {'MeanDVOL':>9s} {'MeanFRV':>9s} {'MeanVRP':>9s} {'MedVRP':>9s} {'IV>RV%':>7s} {'IV/RV':>6s}")
    print("-" * 108)
    latest: dict[str, Any] = {}
    for dat in (btc, eth):
        sym = dat["sym"]
        noon = dat["is_noon"]
        days = dat["days"]
        latest[sym] = {
            "dvol_last": float(dat["dvol"][np.isfinite(dat["dvol"])][-1] * 100.0),
            "rv7_last": float(dat["rv7"][np.isfinite(dat["rv7"])][-1] * 100.0),
            "rv30_last": float(dat["rv30"][np.isfinite(dat["rv30"])][-1] * 100.0),
        }
        splits = [
            ("ALL (2021-03..2026-12)", np.ones(len(days), dtype=bool)),
            ("PRE-HOLD (2021-04..2024-09)", (days >= "2021-04-01") & (days <= "2024-09-30")),
            ("DISCOVERY (2024-10..2026-12)", days >= "2024-10-01"),
        ]
        for h_lbl, frv in [("7d", dat["frv7"]), ("14d", dat["frv14"]), ("30d", dat["frv30"])]:
            for s_lbl, smask in splits:
                m = noon & smask & np.isfinite(dat["dvol"]) & np.isfinite(frv)
                iv = dat["dvol"][m] * 100.0
                rv = frv[m] * 100.0
                vrp = iv - rv
                print(
                    f"{sym:6s} {h_lbl:7s} {s_lbl:24s} {len(vrp):5d} "
                    f"{np.mean(iv):8.2f}% {np.mean(rv):8.2f}% {np.mean(vrp):+8.2f}% {np.median(vrp):+8.2f}% "
                    f"{np.mean(vrp > 0)*100:6.1f}% {np.mean(iv)/np.mean(rv):5.2f}x"
                )
        print("-" * 108)

    # Year-by-year 7d VRP (BTC & ETH)
    print("\n--- YEAR-BY-YEAR 7-DAY CRYPTO VRP (Deribit DVOL vs Forward 7d RV, daily 12:00 UTC) ---")
    print(f"{'Year':6s} | {'BTC_N':>5s} {'BTC_IV':>7s} {'BTC_RV7':>7s} {'BTC_VRP':>8s} {'MedVRP':>8s} {'Win%':>6s} | {'ETH_N':>5s} {'ETH_IV':>7s} {'ETH_RV7':>7s} {'ETH_VRP':>8s} {'MedVRP':>8s} {'Win%':>6s}")
    print("-" * 108)
    for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
        cols = []
        for dat in (btc, eth):
            m = dat["is_noon"] & np.char.startswith(dat["days"], yr) & np.isfinite(dat["dvol"]) & np.isfinite(dat["frv7"])
            iv = dat["dvol"][m] * 100.0
            rv = dat["frv7"][m] * 100.0
            vrp = iv - rv
            cols.append(f"{len(vrp):5d} {np.mean(iv):6.1f}% {np.mean(rv):6.1f}% {np.mean(vrp):+7.2f}% {np.median(vrp):+7.2f}% {np.mean(vrp>0)*100:5.1f}%")
        print(f"{yr:6s} | {cols[0]} | {cols[1]}")

    # Causal VRP & Funding Regime Stratification (daily 12:00 UTC, Pre-Holdout vs Discovery!)
    print("\n--- CAUSAL REGIME STRATIFICATION (7d Forward VRP & 7d Forward Spot Return, BTC+ETH Pooled Daily) ---")
    print(f"{'Regime':38s} | {'--- PRE-HOLDOUT (2021-04..2024-09) ---':38s} | {'--- DISCOVERY (2024-10..2026-12) ---':38s}")
    print(f"{'':38s} | {'N':>5s} {'VRP7':>7s} {'MedVRP':>7s} {'FwdRet7':>8s} {'Tail>10%':>8s} | {'N':>5s} {'VRP7':>7s} {'MedVRP':>7s} {'FwdRet7':>8s} {'Tail>10%':>8s}")
    print("-" * 124)

    def _pool_stats(cond_fn, split_start: str, split_end: str) -> str:
        vrps, rets = [], []
        for dat in (btc, eth):
            m = (
                dat["is_noon"]
                & (dat["days"] >= split_start)
                & (dat["days"] <= split_end)
                & np.isfinite(dat["dvol"])
                & np.isfinite(dat["frv7"])
                & np.isfinite(dat["har"])
                & np.isfinite(dat["fwd_ret7"])
                & cond_fn(dat)
            )
            if np.any(m):
                vrps.append((dat["dvol"][m] - dat["frv7"][m]) * 100.0)
                rets.append(dat["fwd_ret7"][m] * 100.0)
        if not vrps:
            return f"{0:5d} {'nan':>7s} {'nan':>7s} {'nan':>8s} {'nan':>8s}"
        v = np.concatenate(vrps)
        r = np.concatenate(rets)
        return f"{len(v):5d} {np.mean(v):+6.2f}% {np.median(v):+6.2f}% {np.mean(r):+7.2f}% {np.mean(np.abs(r) > 10.0)*100:7.1f}%"

    regimes = [
        ("ALL DAYS (Unconditional)", lambda d: np.ones(len(d["ts"]), dtype=bool)),
        ("VRP = DVOL/HAR >= 1.25 (Rich IV)", lambda d: d["dvol"] / np.maximum(d["har"], 0.10) >= 1.25),
        ("VRP = DVOL/HAR 1.10..1.25", lambda d: (d["dvol"] / np.maximum(d["har"], 0.10) >= 1.10) & (d["dvol"] / np.maximum(d["har"], 0.10) < 1.25)),
        ("VRP = DVOL/HAR < 1.00 (Cheap IV)", lambda d: d["dvol"] / np.maximum(d["har"], 0.10) < 1.00),
        ("DVOL Spike (z60 >= +1.5)", lambda d: np.isfinite(d["dvol_z60"]) & (d["dvol_z60"] >= 1.5)),
        ("DVOL Calm/Normal (z60 < +1.25)", lambda d: np.isfinite(d["dvol_z60"]) & (d["dvol_z60"] < 1.25)),
        ("Funding Crowded Long (fz >= +1.0)", lambda d: np.isfinite(d["f_z"]) & (d["f_z"] >= 1.0)),
        ("Funding Crowded Short (fz <= -1.0)", lambda d: np.isfinite(d["f_z"]) & (d["f_z"] <= -1.0)),
        ("F1 CALL-SPD Trigger (fz>=+1 & ST=+1)", lambda d: np.isfinite(d["f_z"]) & (d["f_z"] >= 1.0) & (d["st_dir"] == 1)),
        ("F1 PUT-SPD Trigger  (fz<=-1 & ST=-1)", lambda d: np.isfinite(d["f_z"]) & (d["f_z"] <= -1.0) & (d["st_dir"] == -1)),
        ("Trend-Follow PUT (ST=+1 & fz<+1)", lambda d: np.isfinite(d["f_z"]) & (d["st_dir"] == 1) & (d["f_z"] < 1.0)),
        ("Trend-Follow CALL (ST=-1 & fz>-1)", lambda d: np.isfinite(d["f_z"]) & (d["st_dir"] == -1) & (d["f_z"] > -1.0)),
    ]
    for lbl, fn in regimes:
        s_pre = _pool_stats(fn, "2021-04-01", "2024-09-30")
        s_dis = _pool_stats(fn, "2024-10-01", "2026-12-09")
        print(f"{lbl:38s} | {s_pre} | {s_dis}")

    check_delta_vs_binance_funding_parity(btc, eth)
    return latest


def print_part2_delta_microstructure(btc: dict[str, Any], eth: dict[str, Any]) -> None:
    print("\n" + "=" * 108)
    print("PART 2: LIVE DELTA EXCHANGE INDIA OPTION MICROSTRUCTURE AUDIT (2,950 RECORDED SNAPSHOTS)")
    print("=" * 108)
    snaps = sorted(SNAP_DIR.glob("*.jsonl.gz"))
    if not snaps:
        print("No snapshots found.")
        return
    # Sample ~200 evenly spaced snapshots across the full recorded span
    step = max(1, len(snaps) // 200)
    sampled = snaps[::step]
    dvol_maps = {
        "BTC": {int(t): float(c) for t, c in zip(btc["ts"], btc["dvol"]) if np.isfinite(c)},
        "ETH": {int(t): float(c) for t, c in zip(eth["ts"], eth["dvol"]) if np.isfinite(c)},
    }
    by_cur_dte_ratio: dict[str, dict[str, list[float]]] = {"BTC": defaultdict(list), "ETH": defaultdict(list)}
    by_cur_bucket: dict[str, dict[str, dict[str, list[float]]]] = {
        "BTC": defaultdict(lambda: defaultdict(list)),
        "ETH": defaultdict(lambda: defaultdict(list)),
    }
    credit_stats: dict[str, list[tuple[float, float, float, float]]] = {"BTC": [], "ETH": []}
    days_seen: set[str] = set()

    for sf in sampled:
        with gzip.open(sf, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ts = int(rec.get("ts") or rec.get("time") or 0)
                if ts <= 0:
                    continue
                days_seen.add(dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d"))
                ts_hr = (ts // 3600) * 3600
                by_ue: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
                for r in rec.get("tickers", []):
                    sym = str(r.get("symbol", ""))
                    parts = sym.split("-")
                    if len(parts) != 4 or parts[0] not in ("C", "P") or parts[1] not in ("BTC", "ETH"):
                        continue
                    by_ue[(parts[1], parts[3])].append(r)

                for (cur, exp_s), items in by_ue.items():
                    try:
                        d_exp = dt.datetime.strptime(exp_s, "%d%m%y").replace(hour=12, tzinfo=dt.timezone.utc)
                    except Exception:
                        continue
                    dte = (d_exp.timestamp() - ts) / 86400.0
                    if not (3.0 <= dte <= 18.0):
                        continue
                    dte_grp = "04-11d" if dte <= 11.0 else "12-18d"
                    atm_ivs = []
                    calls_22, calls_08, puts_22, puts_08 = [], [], [], []
                    for it in items:
                        g = it.get("greeks") or {}
                        q = it.get("quotes") or {}
                        bid = float(q.get("best_bid") or 0.0)
                        ask = float(q.get("best_ask") or 0.0)
                        delta = abs(float(g.get("delta") or 0.0))
                        iv = 0.5 * (float(q.get("bid_iv") or 0.0) + float(q.get("ask_iv") or 0.0))
                        if iv <= 0:
                            iv = float(it.get("mark_vol") or g.get("iv") or 0.0)
                        if iv > 3.0:
                            iv /= 100.0
                        if bid <= 0 or ask <= bid or iv <= 0.05 or iv >= 2.5:
                            continue
                        hsp = (ask - bid) / (ask + bid) * 100.0
                        mid = 0.5 * (bid + ask)
                        spot = float(it.get("spot_price") or 0.0)
                        k = float(str(it["symbol"]).split("-")[2])
                        is_c = str(it["symbol"]).startswith("C-")
                        if 0.42 <= delta <= 0.58:
                            atm_ivs.append(iv)
                            bkt = "ATM_50d"
                        elif 0.17 <= delta <= 0.27:
                            bkt = "22d_Call" if is_c else "22d_Put"
                            (calls_22 if is_c else puts_22).append((abs(delta - 0.22), k, bid, ask, mid, iv, spot))
                        elif 0.05 <= delta <= 0.12:
                            bkt = "08d_Call" if is_c else "08d_Put"
                            (calls_08 if is_c else puts_08).append((abs(delta - 0.08), k, bid, ask, mid, iv, spot))
                        else:
                            continue
                        by_cur_bucket[cur][bkt]["hsp"].append(hsp)
                        by_cur_bucket[cur][bkt]["iv"].append(iv * 100.0)
                    dv = dvol_maps[cur].get(ts_hr)
                    if atm_ivs and dv:
                        by_cur_dte_ratio[cur][dte_grp].append(float(np.median(atm_ivs)) / dv)
                    # Measure live 22d/8d vertical spread economics (1 contract = 0.001 BTC / 0.01 ETH)
                    c_val = 0.001 if cur == "BTC" else 0.01
                    for shorts, longs, is_c in [(calls_22, calls_08, True), (puts_22, puts_08, False)]:
                        if not shorts or not longs:
                            continue
                        s = min(shorts, key=lambda x: x[0])
                        l = min(longs, key=lambda x: x[0])
                        w = (l[1] - s[1]) if is_c else (s[1] - l[1])
                        if w <= 0:
                            continue
                        mid_cr = s[4] - l[4]
                        bid_ask_cr = s[2] - l[3]
                        if mid_cr > 0 and bid_ask_cr > 0:
                            # Round-trip spread drag on entry (assuming OTM expiry exit=0) + 18% GST fees
                            spot = s[6]
                            ent_slip = (s[4] - s[2]) + (l[3] - l[4])
                            fee_s = min(0.0001 * spot, 0.035 * s[2]) * 1.18
                            fee_l = min(0.0001 * spot, 0.035 * l[3]) * 1.18
                            tot_cost = ent_slip + fee_s + fee_l
                            max_loss_usd = (w - (bid_ask_cr - fee_s - fee_l)) * c_val
                            cr_pct_w = (bid_ask_cr - fee_s - fee_l) / w * 100.0
                            cost_pct_cr = tot_cost / mid_cr * 100.0
                            credit_stats[cur].append((bid_ask_cr * c_val, max_loss_usd, cr_pct_w, cost_pct_cr))

    print(f"Sampled {len(sampled)} / {len(snaps)} snapshot files across days: {sorted(days_seen)}")
    for cur in ("BTC", "ETH"):
        print(f"\n  >>> {cur} LIVE DELTA EXCHANGE INDIA CHAIN:")
        for dg in ("04-11d", "12-18d"):
            arr = by_cur_dte_ratio[cur].get(dg, [])
            if arr:
                print(f"      Term Structure ({dg} ATM IV / Deribit 30d DVOL): N={len(arr):4d} | med={np.median(arr):.3f}x (p10={np.percentile(arr,10):.3f}x, p90={np.percentile(arr,90):.3f}x)")
        print(f"      {'Bucket':12s} {'Quotes':>7s} {'MedHalfSpr':>11s} {'P75HalfSpr':>11s} {'MedIV':>8s}")
        for bkt in ("ATM_50d", "22d_Call", "22d_Put", "08d_Call", "08d_Put"):
            hs = by_cur_bucket[cur][bkt].get("hsp", [])
            ivs = by_cur_bucket[cur][bkt].get("iv", [])
            if hs:
                _, med_hs, p75_hs, _ = _pct(hs)
                print(f"      {bkt:12s} {len(hs):7d} {med_hs:10.2f}% {p75_hs:10.2f}% {np.median(ivs):7.1f}%")
        if credit_stats[cur]:
            cs = np.asarray(credit_stats[cur])
            print(
                f"      Live 22d/8d Spread (1 contract, N={len(cs)}): "
                f"MedCredit=${np.median(cs[:,0]):.2f} | MedMaxLoss=${np.median(cs[:,1]):.2f} | "
                f"NetCredit/Width={np.median(cs[:,2]):.1f}% | Entry(Spr+Fee)/MidCredit={np.median(cs[:,3]):.1f}%"
            )


def main() -> int:
    btc = load_hourly_aligned("BTC")
    eth = load_hourly_aligned("ETH")
    print_part1(btc, eth)
    print_part2_delta_microstructure(btc, eth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
