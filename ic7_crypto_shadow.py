#!/usr/bin/env python3
"""Read-Only Live Shadow Scorer for Frozen Crypto Weekly VRP Iron Condors.

STRICTLY ZERO-NETWORK / ZERO-BROKER / `SHADOW_ONLY`:
- Never imports `DeltaClient`, never places orders, never touches `data/ledger*.sqlite`.
- Reads causal hourly Binance spot + Deribit DVOL from `data_backfill/` (zero lookahead)
  and live Delta Exchange India option snapshots from `data/snapshots/*.jsonl.gz`.
- Evaluates BOTH frozen structural strategies side-by-side across BTC & ETH:
  1. `IC7_UNCOND`: Zero-parameter Weekly Friday 22d/8d Iron Condor
  2. `IC7_VRP_GATE`: VRP-gated Weekly Friday 22d/8d Iron Condor (`VRP >= 1.25, z60 < +1.25`)
- Writes atomic `reports/ic7_shadow/ic7_shadow_ledger.jsonl` and `ic7_shadow_summary.json`.

Usage:
  python3 ic7_crypto_shadow.py --selftest
  python3 ic7_crypto_shadow.py --score-snapshots
  python3 ic7_crypto_shadow.py --report --brief
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import gzip
import json
import math
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ic7_crypto_strategy as strat  # noqa: E402

DEFAULT_BACKFILL_DIR = ROOT / "data_backfill"
DEFAULT_SNAP_DIR = ROOT / "data" / "snapshots"
DEFAULT_REPORT_DIR = ROOT / "reports" / "ic7_shadow"
TARGET_SHADOW_CYCLES = 12  # >= 12 weekly Friday settlements (~3 months) before any live $ consideration


def load_hourly_vol_series(backfill_dir: Path = DEFAULT_BACKFILL_DIR) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load strictly aligned hourly (ts, close, dvol) arrays for BTC and ETH from `data_backfill/`."""
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for asset in strat.UNDERLYINGS:
        k_path = backfill_dir / f"binance_{asset.lower()}usdt_1h.npz"
        d_path = backfill_dir / f"deribit_{asset.lower()}_dvol_1h.npz"
        if not k_path.exists() or not d_path.exists():
            continue
        k = np.load(k_path, allow_pickle=True)
        d = np.load(d_path, allow_pickle=True)
        k_ts = k["ts"].astype(np.int64)
        k_c = k["ohlcv"][:, 3].astype(np.float64)
        d_map = {int(t): float(v) for t, v in zip(d["ts"], d["ohlc"][:, 3]) if np.isfinite(v) and v > 0.0}
        # Strictly causal forward-fill DVOL up to 6h for minor exchange gaps
        dvol = np.full(len(k_ts), np.nan, dtype=np.float64)
        last_dv = np.nan
        last_t = -10**12
        for i, t in enumerate(k_ts):
            v = d_map.get(int(t))
            if v is not None:
                last_dv = v
                last_t = int(t)
                dvol[i] = v
            elif math.isfinite(last_dv) and (int(t) - last_t) <= 6 * 3600:
                dvol[i] = last_dv
        out[asset] = (k_ts, k_c, dvol)
    return out


def iter_recorded_snapshots(snap_dir: Path = DEFAULT_SNAP_DIR, stride: int = 1) -> list[dict[str, Any]]:
    """Load recorded Delta India `.jsonl.gz` snapshots chronologically (optional stride for speed)."""
    files = sorted(glob.glob(str(snap_dir / "*.jsonl.gz")))
    if stride > 1 and len(files) > stride:
        # Always include first and last snapshot
        idxs = sorted(set(list(range(0, len(files), stride)) + [len(files) - 1]))
        files = [files[i] for i in idxs]
    snaps: list[dict[str, Any]] = []
    for fp in files:
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if isinstance(rec, dict) and rec.get("ts"):
                        snaps.append(rec)
        except Exception:
            continue
    snaps.sort(key=lambda r: int(r.get("ts") or 0))
    return snaps


def replay_crypto_snapshots(
    snaps: list[dict[str, Any]],
    vol_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    contracts: int = 1,
) -> dict[str, Any]:
    """Replay Delta India snapshots chronologically for BOTH IC7_UNCOND and IC7_VRP_GATE across BTC & ETH."""
    # State keyed by (strategy_id, asset)
    open_pos: dict[tuple[str, str], strat.IronCondorEntry | None] = {
        (sid, a): None for sid in strat.STRATEGIES for a in strat.UNDERLYINGS
    }
    last_mtm: dict[tuple[str, str], dict[str, Any] | None] = {
        (sid, a): None for sid in strat.STRATEGIES for a in strat.UNDERLYINGS
    }
    closed_cycles: list[dict[str, Any]] = []
    skip_counts: dict[str, dict[str, int]] = {sid: {} for sid in strat.STRATEGIES}
    iv_ratios: dict[str, list[float]] = {a: [] for a in strat.UNDERLYINGS}
    days_seen: set[str] = set()

    for snap in snaps:
        ts = int(snap.get("ts") or 0)
        if ts <= 0:
            continue
        day_str = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        days_seen.add(day_str)

        for asset in strat.UNDERLYINGS:
            _, spot, quotes = strat.parse_snapshot_quotes(snap, asset)
            if spot <= 0.0:
                continue
            atm_iv = strat.extract_live_atm_iv(quotes)
            regime: strat.CausalVolRegime | None = None
            if asset in vol_data:
                k_ts, k_c, dvol = vol_data[asset]
                regime = strat.compute_causal_vol_regime(asset, ts, k_ts, k_c, dvol, atm_iv_live=atm_iv)
                if regime is not None and regime.iv_to_dvol_ratio is not None:
                    iv_ratios[asset].append(regime.iv_to_dvol_ratio)

            for sid in strat.STRATEGIES:
                key = (sid, asset)
                pos = open_pos[key]
                if pos is not None:
                    # Check Friday 12:00 UTC settlement
                    if ts >= pos.expiry_ts:
                        st = strat.settle_iron_condor_at_expiry(pos, ts, spot)
                        closed_cycles.append(
                            {
                                "strategy_id": sid,
                                "mode": strat.MODE,
                                "asset": asset,
                                "entry_ts": pos.entry_ts,
                                "entry_day": pos.entry_day,
                                "expiry_iso": pos.expiry_iso,
                                "dte_days": pos.dte_days,
                                "settle_ts": st.settle_ts,
                                "settle_day": st.settle_day,
                                "spot_entry": pos.spot_entry,
                                "spot_settle": st.spot_settle,
                                "net_credit_usd": pos.net_credit_usd,
                                "max_loss_usd": pos.max_loss_usd,
                                "credit_width_ratio": pos.credit_width_ratio,
                                "entry_fees_usd": pos.entry_fees_usd,
                                "settle_fees_usd": st.settle_fees_usd,
                                "entry_real_slip_usd": pos.entry_real_slip_usd,
                                "model_live_slip_usd": pos.model_live_slip_usd,
                                "model_harsh2x_slip_usd": pos.model_harsh2x_slip_usd,
                                "slippage_regime": pos.slippage_regime,
                                "iv_to_dvol_ratio": pos.iv_to_dvol_ratio,
                                "vrp_live": pos.vrp_live,
                                "realized_pnl_usd": st.realized_pnl_usd,
                                "ret_on_risk": st.ret_on_risk,
                                "reason": st.reason,
                            }
                        )
                        open_pos[key] = None
                        last_mtm[key] = None
                    else:
                        mtm = strat.mark_open_iron_condor(pos, snap)
                        if mtm is not None:
                            last_mtm[key] = mtm
                    continue

                # Flat: evaluate entry
                entry, reason = strat.select_weekly_ic(sid, snap, asset, regime=regime, contracts=contracts)
                if entry is not None:
                    open_pos[key] = entry
                else:
                    skip_counts[sid][reason] = skip_counts[sid].get(reason, 0) + 1

    # Aggregate summary per strategy
    by_strategy: dict[str, Any] = {}
    for sid in strat.STRATEGIES:
        s_cycles = [c for c in closed_cycles if c["strategy_id"] == sid]
        pnls = [float(c["realized_pnl_usd"]) for c in s_cycles]
        rors = [float(c["ret_on_risk"]) for c in s_cycles]
        wins = sum(x for x in pnls if x > 0.0)
        losses = abs(sum(x for x in pnls if x < 0.0))
        pf = round(wins / losses, 3) if losses > 0.0 else (99.0 if wins > 0.0 else 0.0)

        # Include open entries in entry-slippage diagnostics (exact live quote fills!)
        entries_for_slip: list[tuple[float, float, float]] = [
            (float(c["entry_real_slip_usd"]), float(c["model_live_slip_usd"]), float(c["model_harsh2x_slip_usd"]))
            for c in s_cycles
        ]
        open_dict: dict[str, Any] = {}
        for a in strat.UNDERLYINGS:
            p = open_pos[(sid, a)]
            if p is not None:
                entries_for_slip.append((p.entry_real_slip_usd, p.model_live_slip_usd, p.model_harsh2x_slip_usd))
                open_dict[a] = {
                    "entry": asdict(p),
                    "latest_mtm": last_mtm[(sid, a)],
                }
            else:
                open_dict[a] = None

        avg_real = round(float(np.mean([x[0] for x in entries_for_slip])), 4) if entries_for_slip else 0.0
        avg_mod = round(float(np.mean([x[1] for x in entries_for_slip])), 4) if entries_for_slip else 0.0
        avg_h2 = round(float(np.mean([x[2] for x in entries_for_slip])), 4) if entries_for_slip else 0.0
        slip_ratio = round(avg_real / avg_mod, 3) if avg_mod > 0.0 else 0.0
        slip_reg = strat.classify_slippage_regime(avg_real, avg_mod, avg_h2) if entries_for_slip else "NO_DATA"

        by_strategy[sid] = {
            "closed_cycles": len(s_cycles),
            "open_positions": sum(1 for v in open_dict.values() if v is not None),
            "target_cycles": TARGET_SHADOW_CYCLES,
            "progress_pct": round(min(100.0, 100.0 * len(s_cycles) / TARGET_SHADOW_CYCLES), 1),
            "total_pnl_usd": round(sum(pnls), 4),
            "mean_ror_pct": round(100.0 * float(np.mean(rors)), 2) if rors else 0.0,
            "pf": pf,
            "win_pct": round(100.0 * sum(1 for x in pnls if x > 0.0) / len(pnls), 1) if pnls else 0.0,
            "n_entry_fills_observed": len(entries_for_slip),
            "avg_entry_real_slip_usd": avg_real,
            "avg_entry_model_slip_usd": avg_mod,
            "real_to_model_slip_ratio": slip_ratio,
            "slippage_regime": slip_reg,
            "open_by_asset": open_dict,
            "skip_reason_counts": dict(sorted(skip_counts[sid].items())),
        }

    iv_parity = {
        a: {
            "n_obs": len(iv_ratios[a]),
            "med_iv_to_dvol": round(float(np.median(iv_ratios[a])), 4) if iv_ratios[a] else None,
        }
        for a in strat.UNDERLYINGS
    }

    summary = {
        "schema_version": "ovaiq.crypto_ic7_shadow.v1",
        "mode": strat.MODE,
        "zero_broker_orders": True,
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "days_observed": sorted(days_seen),
        "snapshots_scanned": len(snaps),
        "live_iv_to_dvol_parity": iv_parity,
        "by_strategy": by_strategy,
    }
    return {"summary": summary, "cycles": closed_cycles}


def save_shadow_outputs(
    res: dict[str, Any],
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = report_dir / "ic7_shadow_ledger.jsonl"
    summary_path = report_dir / "ic7_shadow_summary.json"
    tmp_l = ledger_path.with_suffix(".jsonl.tmp")
    tmp_l.write_text(
        "".join(json.dumps(c, separators=(",", ":")) + "\n" for c in res["cycles"]),
        encoding="utf-8",
    )
    tmp_l.replace(ledger_path)
    tmp_s = summary_path.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
    tmp_s.replace(summary_path)
    return ledger_path, summary_path


def format_brief_report(summary: dict[str, Any]) -> str:
    ivp = summary.get("live_iv_to_dvol_parity") or {}
    lines = [
        f"Delta Crypto Weekly IC7 Shadow Scorecard ({summary.get('mode', 'SHADOW_ONLY')} | zero_broker_orders={summary.get('zero_broker_orders', True)})",
        f"Updated: {summary.get('updated_at_utc')} | Days: {len(summary.get('days_observed') or [])} | Snaps: {summary.get('snapshots_scanned', 0)} | "
        f"Live IV/DVOL: BTC={((ivp.get('BTC') or {}).get('med_iv_to_dvol'))}x ETH={((ivp.get('ETH') or {}).get('med_iv_to_dvol'))}x",
    ]
    for sid in strat.STRATEGIES:
        bs = (summary.get("by_strategy") or {}).get(sid) or {}
        open_parts = []
        for a in strat.UNDERLYINGS:
            oa = (bs.get("open_by_asset") or {}).get(a)
            if oa:
                e = oa["entry"]
                m = oa.get("latest_mtm") or {}
                open_parts.append(
                    f"{a}({e['expiry_iso']} cr=${e['net_credit_usd']:.2f} maxL=${e['max_loss_usd']:.2f} "
                    f"mtm=${m.get('unrl_mid_usd', 0.0):+.2f})"
                )
        lines.append(
            f"  {sid:12s} | Closed={bs.get('closed_cycles', 0)}/{bs.get('target_cycles', TARGET_SHADOW_CYCLES)} "
            f"Open={bs.get('open_positions', 0)} | PnL=${bs.get('total_pnl_usd', 0.0):+.2f} PF={bs.get('pf', 0.0):.2f} | "
            f"EntrySlip=${bs.get('avg_entry_real_slip_usd', 0.0):.3f} vs Mod=${bs.get('avg_entry_model_slip_usd', 0.0):.3f} "
            f"(x{bs.get('real_to_model_slip_ratio', 0.0):.2f}, {bs.get('slippage_regime', 'NO_DATA')})"
        )
        if open_parts:
            lines.append(f"    Open: {', '.join(open_parts)}")
    return "\n".join(lines)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _b76_price_delta(F: float, K: float, T: float, iv: float, is_call: bool) -> tuple[float, float]:
    sq = max(iv * math.sqrt(max(T, 1e-9)), 1e-9)
    d1 = (math.log(F / K) + 0.5 * iv * iv * T) / sq
    d2 = d1 - sq
    if is_call:
        return F * _norm_cdf(d1) - K * _norm_cdf(d2), _norm_cdf(d1)
    return K * _norm_cdf(-d2) - F * _norm_cdf(-d1), _norm_cdf(d1) - 1.0


def build_synthetic_snapshot(
    ts: int,
    expiry_str: str,
    btc_spot: float = 50000.0,
    eth_spot: float = 1500.0,
    iv: float = 0.65,
    half_spread_pct: float = 0.006,
) -> dict[str, Any]:
    exp_dt = dt.datetime.strptime(expiry_str, "%d%m%y").replace(hour=12, tzinfo=dt.timezone.utc)
    T = max((exp_dt.timestamp() - ts) / (365.0 * 86400.0), 1e-6)
    tickers: list[dict[str, Any]] = []
    for asset, spot, step in (("BTC", btc_spot, 1000.0), ("ETH", eth_spot, 50.0)):
        atm = round(spot / step) * step
        for mult in range(-12, 13):
            k = atm + mult * step
            if k <= 0:
                continue
            for ot in ("C", "P"):
                px, delta = _b76_price_delta(spot, k, T, iv, ot == "C")
                if px < 0.05:
                    continue
                hs = max(0.02, px * half_spread_pct)
                tickers.append(
                    {
                        "symbol": f"{ot}-{asset}-{int(k)}-{expiry_str}",
                        "strike_price": str(int(k)),
                        "spot_price": str(spot),
                        "oi": "50.0",
                        "quotes": {
                            "best_bid": str(round(max(0.01, px - hs), 4)),
                            "best_ask": str(round(px + hs, 4)),
                            "mark_iv": str(iv),
                        },
                        "greeks": {"delta": str(round(delta, 5)), "spot": str(spot)},
                    }
                )
    return {"ts": ts, "tickers": tickers}


def run_selftest() -> int:
    # 1. Build causal 65-day hourly series with rich VRP (DVOL 65% vs ~35% RV -> VRP ~ 1.85, calm z60)
    rng = np.random.default_rng(7)
    n = 1600
    t0 = int(dt.datetime(2026, 10, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    ts_arr = np.arange(t0, t0 + n * 3600, 3600, dtype=np.int64)
    vol_data = {}
    for asset, base_px in (("BTC", 50000.0), ("ETH", 1500.0)):
        rets = rng.normal(0.0, 0.35 / math.sqrt(365.0 * 24.0), size=n)
        closes = base_px * np.exp(np.cumsum(rets))
        dvol = np.full(n, 0.65) + rng.normal(0.0, 0.01, size=n)
        dvol[-1] = 0.65
        vol_data[asset] = (ts_arr, closes, dvol)

    # 2. Entry on Fri 2026-12-04 12:00 UTC targeting Fri 2026-12-11 12:00 UTC (7.0 DTE), settle OTM on 12-11
    t_ent = int(dt.datetime(2026, 12, 4, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    t_mid = int(dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    t_exp = int(dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    # Align synthetic series end to cover t_ent
    shift = t_ent - int(ts_arr[-1])
    vol_data = {a: (v[0] + shift, v[1], v[2]) for a, v in vol_data.items()}

    snaps = [
        build_synthetic_snapshot(t_ent, "111226", btc_spot=50000.0, eth_spot=1500.0, iv=0.65, half_spread_pct=0.006),
        build_synthetic_snapshot(t_mid, "111226", btc_spot=50200.0, eth_spot=1505.0, iv=0.58, half_spread_pct=0.006),
        # At 12:00 UTC expiry, expired 111226 chain rolls to next Friday 181226 carrying live spot
        build_synthetic_snapshot(t_exp, "181226", btc_spot=50100.0, eth_spot=1502.0, iv=0.55, half_spread_pct=0.006),
    ]
    res = replay_crypto_snapshots(snaps, vol_data, contracts=1)
    assert res["summary"]["mode"] == "SHADOW_ONLY"
    assert res["summary"]["zero_broker_orders"] is True
    for sid in strat.STRATEGIES:
        bs = res["summary"]["by_strategy"][sid]
        assert bs["closed_cycles"] == 2, f"{sid}: expected 2 closed cycles (BTC+ETH), got {bs}"
        assert bs["total_pnl_usd"] > 0.0
        assert bs["win_pct"] == 100.0

    with tempfile.TemporaryDirectory() as tmp:
        lp, sp = save_shadow_outputs(res, Path(tmp))
        assert lp.exists() and sp.exists()
        brief = format_brief_report(json.loads(sp.read_text(encoding="utf-8")))
        assert "SHADOW_ONLY" in brief and "IC7_UNCOND" in brief and "IC7_VRP_GATE" in brief

    print("ALL CRYPTO_IC7_SHADOW SELFTESTS PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-Only Live Shadow Scorer for Frozen Crypto Weekly IC7 Strategies")
    ap.add_argument("--selftest", action="store_true", help="Run offline deterministic self-test")
    ap.add_argument("--score-snapshots", action="store_true", help="Replay recorded Delta India snapshots and update report")
    ap.add_argument("--stride", type=int, default=20, help="Snapshot sampling stride (default 20 = ~10m cadence; always keeps first/last)")
    ap.add_argument("--report", action="store_true", help="Print cumulative shadow scorecard")
    ap.add_argument("--brief", action="store_true", help="Print compact human-readable scorecard")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if args.score_snapshots:
        vol_data = load_hourly_vol_series()
        snaps = iter_recorded_snapshots(stride=max(1, args.stride))
        res = replay_crypto_snapshots(snaps, vol_data, contracts=1)
        save_shadow_outputs(res)
        print(format_brief_report(res["summary"]))
        return 0
    if args.report:
        sp = DEFAULT_REPORT_DIR / "ic7_shadow_summary.json"
        if not sp.exists():
            print("No IC7 crypto shadow summary yet (run --score-snapshots first).")
            return 0
        txt = sp.read_text(encoding="utf-8")
        print(format_brief_report(json.loads(txt)) if args.brief else txt)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
