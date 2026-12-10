"""Tiered 90-day snapshot retention and chronological reader tests for delta_data.py."""
import gzip
import json
import os

import delta_data


def _write_snap(sdir: str, ts: int) -> None:
    os.makedirs(sdir, exist_ok=True)
    with gzip.open(os.path.join(sdir, f"{ts}.jsonl.gz"), "wt") as f:
        f.write(json.dumps({"ts": ts, "tickers": []}) + "\n")


def test_tiered_prune_keeps_raw_24h_15m_buckets_to_90d_and_minimum_50(tmp_path):
    now = 1_800_000_000
    sdir = os.path.join(str(tmp_path), "snapshots")

    # 1) Raw 24h window: 55 snapshots within the last 24h are all preserved
    raw_ts = [now - 60 * (i + 1) for i in range(55)]
    for ts in raw_ts:
        _write_snap(sdir, ts)

    # 2) 24h..90d archive window: multiple snapshots in the same 15m bucket
    b1 = ((now - 5 * 86400) // 900) * 900
    b2 = ((now - 60 * 86400) // 900) * 900
    archive_ts = [b1 + 30, b1 + 300, b1 + 600, b2 + 10, b2 + 500]
    for ts in archive_ts:
        _write_snap(sdir, ts)

    # 3) >90d expired snapshots (enough to test both pruning and KEEP_RECORDS=50 floor)
    old_ts = [now - (95 * 86400) + i * 100 for i in range(60)]
    for ts in old_ts:
        _write_snap(sdir, ts)

    # First prune: >90d snapshots can be pruned while keeping >=50 total records
    delta_data.prune(now=now, tmp_path=str(tmp_path))
    kept_1 = sorted(int(n[:-len(".jsonl.gz")]) for n in os.listdir(sdir) if n.endswith(".jsonl.gz"))
    assert len(kept_1) >= delta_data.KEEP_RECORDS
    # All raw 24h timestamps remain
    for ts in raw_ts:
        assert ts in kept_1
    # Exactly 1 deterministic (oldest) snapshot per 15m bucket in the 24h..90d tier
    assert [ts for ts in archive_ts if ts in kept_1] == [b1 + 30, b2 + 10]
    # Repeated prune is idempotent
    delta_data.prune(now=now, tmp_path=str(tmp_path))
    kept_2 = sorted(int(n[:-len(".jsonl.gz")]) for n in os.listdir(sdir) if n.endswith(".jsonl.gz"))
    assert kept_2 == kept_1


def test_tiered_prune_removes_beyond_90d_when_above_keep_records(tmp_path):
    now = 1_800_000_000
    sdir = os.path.join(str(tmp_path), "snapshots")
    # 55 snapshots in the 24h..90d window in distinct 15m buckets
    recent_archive = [now - 2 * 86400 - i * 900 for i in range(55)]
    for ts in recent_archive:
        _write_snap(sdir, ts)
    # 5 snapshots older than 90d
    very_old = [now - 91 * 86400 - i * 900 for i in range(5)]
    for ts in very_old:
        _write_snap(sdir, ts)

    delta_data.prune(now=now, tmp_path=str(tmp_path))
    kept = sorted(int(n[:-len(".jsonl.gz")]) for n in os.listdir(sdir) if n.endswith(".jsonl.gz"))
    assert kept == sorted(recent_archive)


def test_read_snapshots_since_filters_chronologically_and_downsamples(tmp_path):
    sdir = os.path.join(str(tmp_path), "snapshots")
    base = 1_800_000_000 - (1_800_000_000 % 900)
    all_ts = [base - 1800, base, base + 60, base + 300, base + 900, base + 960, base + 1800]
    for ts in all_ts:
        _write_snap(sdir, ts)

    full = delta_data.read_snapshots_since(since_ts=base, tmp_path=str(tmp_path))
    assert [r["ts"] for r in full] == [base, base + 60, base + 300, base + 900, base + 960, base + 1800]

    downsampled = delta_data.read_snapshots_since(since_ts=base, step_s=900, tmp_path=str(tmp_path))
    assert [r["ts"] for r in downsampled] == [base, base + 900, base + 1800]
