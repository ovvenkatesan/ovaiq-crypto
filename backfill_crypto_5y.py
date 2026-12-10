#!/usr/bin/env python3
"""5.7-Year Multi-Venue Crypto Research Backfill (2021-03-24 -> 2026-12-10, Strictly Isolated).

Downloads and saves compact `.npz` + `manifest.json` into gitignored `data_backfill/`:
  1. `binance_btcusdt_1h.npz` & `binance_ethusdt_1h.npz`:
     Binance UM Perpetual 1h OHLCV (`2021-03 -> 2026-12-09`), ~50,500 hourly bars each.
  2. `binance_btcusdt_funding.npz` & `binance_ethusdt_funding.npz`:
     Binance UM Perpetual 8h Funding Rates (`2021-03 -> 2026-11`), ~6,200 8h settlements each.
  3. `deribit_btc_dvol_1h.npz` & `deribit_eth_dvol_1h.npz`:
     Real Deribit 30-Day Implied Volatility Index (DVOL, 1h, `2021-03-24 -> 2026-12-10`), ~50,000 bars each.

Zero live files touched. Zero Delta API calls.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/ubuntu/ovaiq-crypto")
OUT_DIR = ROOT / "data_backfill"
UA = {"User-Agent": "ovaiq-crypto-research-backfill/1.0"}


def _fetch_bytes(url: str, timeout: int = 20, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt < retries - 1:
                time.sleep(0.5 * (attempt + 1))
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.5 * (attempt + 1))
    return None


def _month_list(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, m = start_ym
    while (y, m) <= end_ym:
        out.append((y, m))
        m += 1
        if m > 12:
            y += 1
            m = 1
    return out


def _parse_binance_kline_zip(raw: bytes) -> list[tuple[int, float, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float, float]] = []
    zf = zipfile.ZipFile(io.BytesIO(raw))
    text = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
    for line in text.splitlines():
        if not line or not line[0].isdigit():
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        ts_raw = int(parts[0])
        ts_s = ts_raw // 1000 if ts_raw > 10**11 else ts_raw
        o, h, l, c, v = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        if o > 0 and h > 0 and l > 0 and c > 0:
            rows.append((ts_s, o, h, l, c, v))
    return rows


def _parse_binance_funding_zip(raw: bytes) -> list[tuple[int, float, float]]:
    rows: list[tuple[int, float, float]] = []
    zf = zipfile.ZipFile(io.BytesIO(raw))
    text = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
    for line in text.splitlines():
        if not line or not line[0].isdigit():
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        ts_ms = int(parts[0])
        # Snap calc_time (e.g. 1617235200025) to nearest exact hour
        ts_s = int(round((ts_ms / 1000.0) / 3600.0) * 3600)
        interval_h = float(parts[1]) if parts[1] else 8.0
        rate = float(parts[2])
        rows.append((ts_s, rate, interval_h))
    return rows


def backfill_binance_klines(sym: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    months = _month_list((2021, 3), (2026, 11))
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{y:04d}-{m:02d}.zip"
        for y, m in months
    ]
    # Add daily files for Dec 2026
    for day in range(1, 10):
        urls.append(
            f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-2026-12-{day:02d}.zip"
        )
    all_rows: dict[int, tuple[float, float, float, float, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for raw in ex.map(_fetch_bytes, urls):
            if raw is None:
                continue
            for ts_s, o, h, l, c, v in _parse_binance_kline_zip(raw):
                all_rows[ts_s] = (o, h, l, c, v)
    ts_sorted = sorted(all_rows.keys())
    ts_arr = np.asarray(ts_sorted, dtype=np.int64)
    ohlcv = np.asarray([all_rows[t] for t in ts_sorted], dtype=np.float64)
    out_path = OUT_DIR / f"binance_{sym.lower()}_1h.npz"
    np.savez_compressed(out_path, ts=ts_arr, ohlcv=ohlcv)
    meta = {
        "file": out_path.name,
        "rows": int(len(ts_arr)),
        "start_utc": dt.datetime.fromtimestamp(int(ts_arr[0]), tz=dt.timezone.utc).isoformat(),
        "end_utc": dt.datetime.fromtimestamp(int(ts_arr[-1]), tz=dt.timezone.utc).isoformat(),
        "close_min": round(float(np.min(ohlcv[:, 3])), 2),
        "close_max": round(float(np.max(ohlcv[:, 3])), 2),
        "close_last": round(float(ohlcv[-1, 3]), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  -> {out_path.name:28s} {meta['rows']:6d} rows ({meta['start_utc'][:10]}..{meta['end_utc'][:10]}) last={meta['close_last']} in {meta['elapsed_s']}s", flush=True)
    return meta


def backfill_binance_funding(sym: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    months = _month_list((2021, 3), (2026, 11))
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{y:04d}-{m:02d}.zip"
        for y, m in months
    ]
    all_rows: dict[int, tuple[float, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for raw in ex.map(_fetch_bytes, urls):
            if raw is None:
                continue
            for ts_s, rate, interval_h in _parse_binance_funding_zip(raw):
                all_rows[ts_s] = (rate, interval_h)
    ts_sorted = sorted(all_rows.keys())
    ts_arr = np.asarray(ts_sorted, dtype=np.int64)
    rates = np.asarray([all_rows[t][0] for t in ts_sorted], dtype=np.float64)
    intervals = np.asarray([all_rows[t][1] for t in ts_sorted], dtype=np.float64)
    out_path = OUT_DIR / f"binance_{sym.lower()}_funding.npz"
    np.savez_compressed(out_path, ts=ts_arr, rate=rates, interval_h=intervals)
    meta = {
        "file": out_path.name,
        "rows": int(len(ts_arr)),
        "start_utc": dt.datetime.fromtimestamp(int(ts_arr[0]), tz=dt.timezone.utc).isoformat(),
        "end_utc": dt.datetime.fromtimestamp(int(ts_arr[-1]), tz=dt.timezone.utc).isoformat(),
        "med_rate_bps": round(float(np.median(rates) * 10000.0), 3),
        "p95_rate_bps": round(float(np.percentile(rates, 95) * 10000.0), 3),
        "p05_rate_bps": round(float(np.percentile(rates, 5) * 10000.0), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  -> {out_path.name:28s} {meta['rows']:6d} rows ({meta['start_utc'][:10]}..{meta['end_utc'][:10]}) med={meta['med_rate_bps']}bps in {meta['elapsed_s']}s", flush=True)
    return meta


def backfill_deribit_dvol(cur: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    start_s = int(dt.datetime(2021, 3, 24, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    end_s = int(dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    chunk_s = 86400 * 35  # ~840 hourly rows per call (Deribit limit ~1000)
    jobs: list[tuple[int, int]] = []
    s = start_s
    while s < end_s:
        e = min(end_s, s + chunk_s)
        jobs.append((s, e))
        s = e

    def _fetch_chunk(se: tuple[int, int]) -> list[tuple[int, float, float, float, float]]:
        s_ms, e_ms = se[0] * 1000, se[1] * 1000
        url = (
            f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency={cur}&start_timestamp={s_ms}&end_timestamp={e_ms}&resolution=3600"
        )
        raw = _fetch_bytes(url, timeout=20, retries=4)
        if not raw:
            return []
        try:
            data = json.loads(raw.decode("utf-8")).get("result", {}).get("data", [])
            return [
                (int(r[0]) // 1000, float(r[1]) / 100.0, float(r[2]) / 100.0, float(r[3]) / 100.0, float(r[4]) / 100.0)
                for r in data
                if len(r) >= 5 and float(r[4]) > 0
            ]
        except Exception:
            return []

    all_rows: dict[int, tuple[float, float, float, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for chunk in ex.map(_fetch_chunk, jobs):
            for ts_s, o, h, l, c in chunk:
                all_rows[ts_s] = (o, h, l, c)
    ts_sorted = sorted(all_rows.keys())
    ts_arr = np.asarray(ts_sorted, dtype=np.int64)
    ohlc = np.asarray([all_rows[t] for t in ts_sorted], dtype=np.float64)
    out_path = OUT_DIR / f"deribit_{cur.lower()}_dvol_1h.npz"
    np.savez_compressed(out_path, ts=ts_arr, ohlc=ohlc)
    meta = {
        "file": out_path.name,
        "rows": int(len(ts_arr)),
        "start_utc": dt.datetime.fromtimestamp(int(ts_arr[0]), tz=dt.timezone.utc).isoformat(),
        "end_utc": dt.datetime.fromtimestamp(int(ts_arr[-1]), tz=dt.timezone.utc).isoformat(),
        "dvol_min": round(float(np.min(ohlc[:, 3]) * 100.0), 2),
        "dvol_med": round(float(np.median(ohlc[:, 3]) * 100.0), 2),
        "dvol_max": round(float(np.max(ohlc[:, 3]) * 100.0), 2),
        "dvol_last": round(float(ohlc[-1, 3] * 100.0), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  -> {out_path.name:28s} {meta['rows']:6d} rows ({meta['start_utc'][:10]}..{meta['end_utc'][:10]}) med={meta['dvol_med']}% last={meta['dvol_last']}% in {meta['elapsed_s']}s", flush=True)
    return meta


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("Backfilling 5.7y Crypto Research Archive (2021-03 -> 2026-12)...", flush=True)
    manifest: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "series": {},
    }
    for sym in ("BTCUSDT", "ETHUSDT"):
        manifest["series"][f"{sym.lower()}_1h"] = backfill_binance_klines(sym)
        manifest["series"][f"{sym.lower()}_funding"] = backfill_binance_funding(sym)
    for cur in ("BTC", "ETH"):
        manifest["series"][f"{cur.lower()}_dvol_1h"] = backfill_deribit_dvol(cur)
    manifest["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {manifest['total_elapsed_s']}s. Saved {OUT_DIR / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
