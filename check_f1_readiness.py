#!/usr/bin/env python3
"""Strictly read-only Rung 3 -> Rung 4 pre-flight readiness gate checker for F1.

NEVER places orders, NEVER modifies HALT_live, NEVER changes margin mode, and
NEVER writes to any ledger. Only executes authenticated GET requests (when not
--offline) and read-only SQLite / filesystem / systemd checks.

Usage:
    /home/ubuntu/ovaiq-crypto/.venv/bin/python /home/ubuntu/ovaiq-crypto/check_f1_readiness.py
    /home/ubuntu/ovaiq-crypto/.venv/bin/python /home/ubuntu/ovaiq-crypto/check_f1_readiness.py --offline
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_client import DeltaClient


def _read_sqlite_ro(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.exists():
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _fmt_ts(ts: int | None) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")


def check_services() -> dict[str, str]:
    units = [
        "ovaiq-crypto-collector-prod",
        "ovaiq-crypto-harness-paper",
        "ovaiq-crypto-harness-prod-live",
    ]
    out: dict[str, str] = {}
    for u in units:
        try:
            r = subprocess.run(
                ["systemctl", "is-active", u],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            out[u] = r.stdout.strip() or r.stderr.strip() or f"rc={r.returncode}"
        except Exception as exc:
            out[u] = f"error:{type(exc).__name__}"
    return out


def check_f1_ledger(data_dir: Path, capital_usd: float, min_days: float) -> dict:
    db_path = data_dir / "ledger_f1_shadow.sqlite"
    con = _read_sqlite_ro(db_path)
    if con is None:
        return {"exists": False, "min_days": min_days}
    try:
        spreads = [dict(r) for r in con.execute("SELECT * FROM spreads ORDER BY id").fetchall()]
        trow = con.execute(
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
        latest = [
            dict(r)
            for r in con.execute(
                """SELECT t.* FROM telemetry t
                   INNER JOIN (
                       SELECT underlying, MAX(bar_ts) AS max_bar
                       FROM telemetry GROUP BY underlying
                   ) m ON t.underlying = m.underlying AND t.bar_ts = m.max_bar
                   ORDER BY t.underlying"""
            ).fetchall()
        ]
    finally:
        con.close()

    open_sp = [s for s in spreads if s["status"] == "OPEN"]
    settled = [s for s in spreads if s["status"] == "SETTLED"]
    wins = sum(1 for s in settled if float(s["realized_pnl_usd"] or 0.0) > 0)
    tot_pnl = sum(float(s["realized_pnl_usd"] or 0.0) for s in settled)
    mean_ror = (
        statistics.mean(float(s["ret_on_risk"]) for s in settled) * 100.0
        if settled
        else None
    )
    bars = int(trow["bars"] or 0) if trow else 0
    first_ts = int(trow["first_bar_ts"]) if trow and trow["first_bar_ts"] is not None else None
    last_ts = int(trow["last_bar_ts"]) if trow and trow["last_bar_ts"] is not None else None
    span_days = (
        (last_ts - first_ts) / 86400.0
        if first_ts is not None and last_ts is not None
        else 0.0
    )
    return {
        "exists": True,
        "db_path": str(db_path),
        "min_days": min_days,
        "bars": bars,
        "first_bar_ts": first_ts,
        "last_bar_ts": last_ts,
        "span_days": span_days,
        "days_gate_passed": span_days >= min_days,
        "signals": int(trow["signals"] or 0) if trow else 0,
        "opens": int(trow["opens"] or 0) if trow else 0,
        "low_vrp": int(trow["low_vrp"] or 0) if trow else 0,
        "no_quote": int(trow["no_quote"] or 0) if trow else 0,
        "blocked": int(trow["blocked"] or 0) if trow else 0,
        "open_count": len(open_sp),
        "settled_count": len(settled),
        "wins": wins,
        "realized_pnl_usd": tot_pnl,
        "equity_realized_usd": capital_usd + tot_pnl,
        "mean_ret_on_risk_pct": mean_ror,
        "open_spreads": open_sp,
        "latest_telemetry": latest,
    }


def check_halt_live(data_dir: Path) -> dict:
    halt_path = data_dir / "HALT_live"
    if not halt_path.exists():
        return {"active": False, "path": str(halt_path), "note": ""}
    return {
        "active": True,
        "path": str(halt_path),
        "note": halt_path.read_text(encoding="utf-8", errors="replace").strip(),
    }


def check_live_venue_readonly(env: str = "prod") -> dict:
    client = DeltaClient.from_env(env)
    if not client.has_keys:
        return {"ok": False, "error": "Delta API keys not configured"}
    profile = client._request("GET", "/v2/profile", signed=True)
    positions = client.positions()
    open_pos = [p for p in positions if int(p.get("size") or 0) != 0]
    orders = client._request("GET", "/v2/orders", {"state": "open"}, signed=True) or []
    wallets = client.wallet_balances()
    usd_wallet = next(
        (w for w in wallets if str(w.get("asset_symbol") or "").upper() == "USD"),
        None,
    )
    margin_mode = str(profile.get("margin_mode") or "unknown")
    return {
        "ok": True,
        "margin_mode": margin_mode,
        "portfolio_margin_active": margin_mode == "portfolio",
        "open_positions_count": len(open_pos),
        "open_positions": [
            {
                "symbol": p.get("product_symbol") or (p.get("product") or {}).get("symbol"),
                "size": int(p.get("size") or 0),
                "entry_price": p.get("entry_price"),
                "unrealized_pnl": p.get("unrealized_pnl"),
                "margin_mode": p.get("margin_mode"),
            }
            for p in open_pos
        ],
        "open_orders_count": len(orders),
        "ready_for_margin_switch": (len(open_pos) == 0 and len(orders) == 0),
        "usd_balance": float(usd_wallet.get("balance") or 0.0) if usd_wallet else None,
        "usd_available": float(usd_wallet.get("available_balance") or 0.0) if usd_wallet else None,
    }


def build_report(data_dir: Path, config_path: Path, offline: bool = False) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    f1_cfg = cfg.get("f1_shadow") or {}
    capital_usd = float(f1_cfg.get("capital_usd", cfg.get("capital_usd", 588.24)))
    min_days = float(f1_cfg.get("rung3_min_days", 30.0))

    halt = check_halt_live(data_dir)
    f1 = check_f1_ledger(data_dir, capital_usd=capital_usd, min_days=min_days)
    svcs = check_services()
    venue: dict | None = None
    if not offline:
        try:
            venue = check_live_venue_readonly("prod")
        except Exception as exc:
            venue = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    rung4_gates = {
        "rung3_30d_paper_complete": bool(f1.get("days_gate_passed", False)),
        "legacy_live_positions_flat": bool(venue and venue.get("ok") and venue.get("ready_for_margin_switch")),
        "portfolio_margin_enabled": bool(venue and venue.get("ok") and venue.get("portfolio_margin_active")),
        "halt_live_active": bool(halt["active"]),
    }
    return {
        "checked_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "services": svcs,
        "halt_live": halt,
        "f1_paper": f1,
        "venue_live": venue,
        "rung4_gates": rung4_gates,
    }


def print_report(rep: dict) -> None:
    print(f"=== F1 RUNG 3 -> RUNG 4 READINESS CHECK ({rep['checked_utc']}) ===")
    svcs = rep["services"]
    print(
        "Services: "
        + ", ".join(f"{k.removeprefix('ovaiq-crypto-')}={v}" for k, v in svcs.items())
    )
    h = rep["halt_live"]
    print(
        f"Gate 1 [HALT_live latch]: {'ACTIVE (SAFE)' if h['active'] else 'MISSING!'} | {h['path']}"
    )
    if h["note"]:
        print(f"  note: {h['note']}")

    v = rep["venue_live"]
    if v is None:
        print("Gate 2/3 [Delta India Live Venue]: SKIPPED (--offline)")
    elif not v.get("ok"):
        print(f"Gate 2/3 [Delta India Live Venue]: ERROR ({v.get('error')})")
    else:
        pos_s = (
            ", ".join(
                f"{p['symbol']} sz={p['size']} entry={p['entry_price']} upnl={p['unrealized_pnl']}"
                for p in v["open_positions"]
            )
            if v["open_positions"]
            else "NONE (FLAT)"
        )
        switch_s = (
            "READY to switch cross -> portfolio"
            if (v["ready_for_margin_switch"] and not v["portfolio_margin_active"])
            else (
                "ALREADY portfolio"
                if v["portfolio_margin_active"]
                else "WAIT (open position/orders must exit cleanly first)"
            )
        )
        print(
            f"Gate 2 [Legacy Live Exposure]: positions={v['open_positions_count']} orders={v['open_orders_count']} | {pos_s}"
        )
        print(
            f"Gate 3 [Delta Margin Mode]:    mode={v['margin_mode']} | {switch_s} | "
            f"usd_bal=${v['usd_balance']:.2f} avail=${v['usd_available']:.2f}"
            if v["usd_balance"] is not None
            else f"Gate 3 [Delta Margin Mode]:    mode={v['margin_mode']} | {switch_s}"
        )

    f1 = rep["f1_paper"]
    if not f1.get("exists"):
        print("Gate 4 [Rung 3 Paper >=30d]:   NO LEDGER FOUND")
    else:
        ror_s = (
            f"{f1['mean_ret_on_risk_pct']:+.2f}%"
            if f1["mean_ret_on_risk_pct"] is not None
            else "n/a"
        )
        status = "PASS" if f1["days_gate_passed"] else "ACCUMULATING"
        print(
            f"Gate 4 [Rung 3 Paper >=30d]:   {status} | span={f1['span_days']:.2f}/{f1['min_days']:.0f}d "
            f"({_fmt_ts(f1['first_bar_ts'])} .. {_fmt_ts(f1['last_bar_ts'])}) | "
            f"bars={f1['bars']} signals={f1['signals']} opens={f1['opens']} "
            f"settled={f1['settled_count']} wins={f1['wins']} pnl=${f1['realized_pnl_usd']:+.2f} mean_ror={ror_s}"
        )
        for row in f1["latest_telemetry"]:
            iv_s = f"{row['atm_iv']:.3f}" if row["atm_iv"] is not None else "n/a"
            vrp_s = f"{row['vrp']:.3f}" if row["vrp"] is not None else "n/a"
            print(
                f"  TELEM {row['underlying']} bar={_fmt_ts(row['bar_ts'])} spot={row['spot']:.2f} "
                f"st={row['st_dir']:+d} fz={row['fz']:+.2f} har={row['har_rv']:.3f} "
                f"iv={iv_s} vrp={vrp_s} sig={row['signal']} act={row['action']}"
            )

    g = rep["rung4_gates"]
    all_ready = (
        g["rung3_30d_paper_complete"]
        and g["legacy_live_positions_flat"]
        and g["portfolio_margin_enabled"]
    )
    print(
        f"Verdict [Rung 4 Live 1-Lot]:   {'ALL PRE-FLIGHT GATES PASSED' if all_ready else 'HOLD IN RUNG 3 PAPER/SHADOW'}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only F1 Rung 3 -> Rung 4 pre-flight checker.")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--offline", action="store_true", help="Skip authenticated Delta India GET calls.")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = ap.parse_args()

    rep = build_report(Path(args.data_dir), Path(args.config), offline=args.offline)
    if args.as_json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print_report(rep)


if __name__ == "__main__":
    main()
