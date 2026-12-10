"""Delta Exchange options chain recorder. Public endpoints only, no key needed.

Writes one gzipped JSONL file per snapshot plus the daily product catalogue.
DELTA_ENV picks the venue for everything at once: "prod" (default, live site, data/)
or "demo" (testnet, data_demo/). The two have different product ids and quotes, so
their data, ledgers and API keys (.env.prod, .env.demo) never share a folder or host.
Retention: the newest KEEP_RECORDS snapshots, every snapshot within the last 24h (RAW_RETENTION_S), plus 15-minute archived snapshots for KEEP_DAYS (90d); catalogues older than KEEP_DAYS are pruned.
"""
import argparse
import fcntl
import gzip
import json
import logging
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import IO

HOSTS = {"prod": "https://api.india.delta.exchange", "demo": "https://cdn-ind.testnet.deltaex.org"}
ENV = os.environ.get("DELTA_ENV", "prod")
if ENV not in HOSTS:
    raise SystemExit(f"DELTA_ENV must be one of {sorted(HOSTS)}, got {ENV!r}")
BASE = HOSTS[ENV]
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data" if ENV == "prod" else f"data_{ENV}")
TYPES = "call_options,put_options"
UNDERLYINGS = {"BTC", "ETH", "SOL"}  # buy-side scope; XAUT and other RWAs excluded
KEEP_DAYS = 90  # product catalogue and 15-minute archive retention
KEEP_RECORDS = 50  # minimum latest raw snapshot records retained
RAW_RETENTION_S = 24 * 3600  # keep every snapshot for the latest 24 hours
ARCHIVE_BUCKET_S = 900  # retain 1 snapshot per 15-minute bucket across KEEP_DAYS (~90d)

TICKER_FIELDS = (
    "symbol", "product_id", "contract_type", "strike_price", "mark_price",
    "spot_price", "volume", "oi", "quotes", "greeks",
    "underlying_asset_symbol", "timestamp",
)
PRODUCT_FIELDS = (
    "symbol", "id", "contract_type", "contract_value", "tick_size", "strike_price",
    "settlement_time", "initial_margin", "maintenance_margin",
    "maker_commission_rate", "taker_commission_rate", "position_size_limit",
    "state", "trading_status",
)

log = logging.getLogger("delta_data")


def acquire_lock(name: str = ".recorder.lock") -> IO[str]:
    # one process per role: two recorders corrupt files, two harnesses double-trade
    os.makedirs(DATA, exist_ok=True)
    fh = open(os.path.join(DATA, name), "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log.error("another process already holds %s; exiting", name)
        raise SystemExit(1)
    return fh


def fetch(path: str, tries: int = 3) -> list[dict]:
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "ovaiq-crypto/0.1"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.load(r)
            if not d.get("success"):
                raise RuntimeError(d.get("error"))
            return d["result"]
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2**i)
    raise AssertionError("unreachable")


def trim_ticker(t: dict) -> dict:
    return {k: t.get(k) for k in TICKER_FIELDS}


def trim_product(p: dict) -> dict:
    out = {k: p.get(k) for k in PRODUCT_FIELDS}
    out["underlying_asset_symbol"] = (p.get("underlying_asset") or {}).get("symbol")
    return out


def prune(now: float | None = None, tmp_path: str | None = None) -> None:
    now = time.time() if now is None else now
    cutoff = (datetime.fromtimestamp(now, timezone.utc) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    base_dir = DATA if tmp_path is None else tmp_path
    pdir = os.path.join(base_dir, "products")
    if os.path.isdir(pdir):
        for name in os.listdir(pdir):
            if name[:10] < cutoff:
                os.remove(os.path.join(pdir, name))
                log.info("pruned products/%s", name)
    sdir = os.path.join(base_dir, "snapshots")
    if not os.path.isdir(sdir):
        return
    names = sorted(n for n in os.listdir(sdir) if n.endswith(".jsonl.gz"))
    protected = set(names[-KEEP_RECORDS:])
    raw_cutoff = now - RAW_RETENTION_S
    archive_cutoff = now - KEEP_DAYS * 86400
    seen_buckets: set[int] = set()
    pruned = 0
    for name in names:
        stem = name[:-9]
        try:
            ts = int(stem)
        except ValueError:
            continue
        if name in protected or ts >= raw_cutoff:
            continue
        if ts >= archive_cutoff:
            bucket = ts // ARCHIVE_BUCKET_S
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                continue
        os.remove(os.path.join(sdir, name))
        pruned += 1
    if pruned:
        log.info("pruned %d snapshots", pruned)


def snapshot() -> tuple[int, int]:
    ts = int(time.time())
    products = [
        p for p in fetch(f"/v2/products?contract_types={TYPES}")
        if (p.get("underlying_asset") or {}).get("symbol") in UNDERLYINGS
    ]
    tickers = [
        t for t in fetch(f"/v2/tickers?contract_types={TYPES}")
        if t.get("underlying_asset_symbol") in UNDERLYINGS
    ]
    day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    pdir, sdir = os.path.join(DATA, "products"), os.path.join(DATA, "snapshots")
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    # write-then-rename so readers (the harness) never see a half-written file;
    # the catalogue is rewritten every cycle because new expiries list intraday
    ppath = os.path.join(pdir, day + ".json")
    with open(ppath + ".tmp", "w") as f:
        json.dump([trim_product(p) for p in products], f)
    os.replace(ppath + ".tmp", ppath)
    spath = os.path.join(sdir, f"{ts}.jsonl.gz")
    with gzip.open(spath + ".tmp", "wt") as f:
        f.write(json.dumps({"ts": ts, "tickers": [trim_ticker(t) for t in tickers]}) + "\n")
    os.replace(spath + ".tmp", spath)
    prune()
    return len(products), len(tickers)


def read_snapshots(n: int = KEEP_RECORDS) -> list[dict]:
    """Latest n snapshot records, oldest first: [{"ts": int, "tickers": [...]}]."""
    sdir = os.path.join(DATA, "snapshots")
    names = sorted(x for x in os.listdir(sdir) if x.endswith(".jsonl.gz"))[-n:]
    out = []
    for name in names:
        try:
            with gzip.open(os.path.join(sdir, name), "rt") as f:
                out.append(json.loads(f.readline()))
        except (OSError, EOFError, ValueError):  # pruned or damaged between list and read
            log.warning("skipping unreadable snapshot %s", name)
    return out


def read_snapshots_since(since_ts: int, step_s: int = 0, tmp_path: str | None = None) -> list[dict]:
    """Chronological snapshot records >= since_ts, optionally downsampled to 1 per step_s bucket."""
    sdir = os.path.join(tmp_path or DATA, "snapshots")
    if not os.path.isdir(sdir):
        return []
    names = sorted(x for x in os.listdir(sdir) if x.endswith(".jsonl.gz"))
    out: list[dict] = []
    seen_buckets: set[int] = set()
    for name in names:
        stem = name[:-9]
        try:
            ts = int(stem)
        except ValueError:
            continue
        if ts < since_ts:
            continue
        if step_s > 0:
            bucket = ts // step_s
            if bucket in seen_buckets:
                continue
        try:
            with gzip.open(os.path.join(sdir, name), "rt") as f:
                rec = json.loads(f.readline())
        except (OSError, EOFError, ValueError):
            log.warning("skipping unreadable snapshot %s", name)
            continue
        if step_s > 0:
            seen_buckets.add(ts // step_s)
        out.append(rec)
    return out


def read_products() -> dict[str, dict]:
    """Latest product catalogue keyed by symbol."""
    pdir = os.path.join(DATA, "products")
    name = sorted(x for x in os.listdir(pdir) if x.endswith(".json"))[-1]
    with open(os.path.join(pdir, name)) as f:
        return {p["symbol"]: p for p in json.load(f)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _lock = acquire_lock()
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    while True:
        try:
            np, nt = snapshot()
            log.info("products=%d tickers=%d", np, nt)
        except Exception:
            log.exception("snapshot failed")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
