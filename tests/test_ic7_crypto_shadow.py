#!/usr/bin/env python3
"""Deterministic unit tests for frozen Crypto Weekly IC7 shadow engine & scorer."""
from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ic7_crypto_shadow as shadow  # noqa: E402
import ic7_crypto_strategy as strat  # noqa: E402


def _make_causal_series(n: int = 1600, dvol_level: float = 0.65, rv_level: float = 0.35):
    rng = np.random.default_rng(11)
    t0 = int(dt.datetime(2026, 10, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    ts_arr = np.arange(t0, t0 + n * 3600, 3600, dtype=np.int64)
    rets = rng.normal(0.0, rv_level / math.sqrt(365.0 * 24.0), size=n)
    closes = 50000.0 * np.exp(np.cumsum(rets))
    dvol = np.full(n, dvol_level) + rng.normal(0.0, 0.01, size=n)
    return ts_arr, closes, dvol


def test_causal_vol_regime_zero_lookahead_and_filters() -> None:
    ts_arr, closes, dvol = _make_causal_series(1600, dvol_level=0.65, rv_level=0.35)
    target_ts = int(ts_arr[-5])
    # Mutate future bars wildly — causal regime must NOT change
    closes_mut = closes.copy()
    dvol_mut = dvol.copy()
    closes_mut[-4:] = 10000.0
    dvol_mut[-4:] = 2.50

    r1 = strat.compute_causal_vol_regime("BTC", target_ts, ts_arr, closes, dvol, atm_iv_live=0.66)
    r2 = strat.compute_causal_vol_regime("BTC", target_ts, ts_arr, closes_mut, dvol_mut, atm_iv_live=0.66)
    assert r1 is not None and r2 is not None
    assert r1 == r2
    assert r1.as_of_ts == target_ts
    assert r1.vrp_gate_passed is True and r1.reason == "PASS"

    # High DVOL spike (z60 >= +1.25) -> VOL_SPIKE_Z60
    dvol_spike = dvol.copy()
    dvol_spike[-5] = 0.90
    rs = strat.compute_causal_vol_regime("BTC", target_ts, ts_arr, closes, dvol_spike, atm_iv_live=0.90)
    assert rs is not None and rs.vrp_gate_passed is False and rs.reason == "VOL_SPIKE_Z60"

    # Low VRP (ATM IV < 1.25 * HAR-RV) -> LOW_VRP
    rl = strat.compute_causal_vol_regime("BTC", target_ts, ts_arr, closes, dvol, atm_iv_live=0.30)
    assert rl is not None and rl.vrp_gate_passed is False and rl.reason == "LOW_VRP"


def test_weekly_ic_selection_dte_friday_and_liquidity_guardrails() -> None:
    # Thursday 2026-12-10 12:00 UTC -> Friday 181226 is 8.0 DTE (eligible); Saturday 191226 is NOT Friday
    t_now = int(dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    snap_non_fri = shadow.build_synthetic_snapshot(t_now, "191226", iv=0.65)
    e0, r0 = strat.select_weekly_ic("IC7_UNCOND", snap_non_fri, "BTC")
    assert e0 is None and r0 == "NO_ELIGIBLE_FRIDAY_5_12D_EXPIRY"

    # 2-DTE Friday (111226 = 1 DTE) must be rejected (outside [5.0, 12.5])
    snap_short = shadow.build_synthetic_snapshot(t_now, "111226", iv=0.65)
    e1, r1 = strat.select_weekly_ic("IC7_UNCOND", snap_short, "BTC")
    assert e1 is None and r1 == "NO_ELIGIBLE_FRIDAY_5_12D_EXPIRY"

    # Wide half-spread (8% > 3.5% limit) must be rejected
    snap_wide = shadow.build_synthetic_snapshot(t_now, "181226", iv=0.65, half_spread_pct=0.08)
    e2, r2 = strat.select_weekly_ic("IC7_UNCOND", snap_wide, "BTC")
    assert e2 is None and r2 == "MISSING_LIQUID_22D_SHORTS"

    # Valid Friday 181226 (8 DTE) with clean spreads -> selects 4-leg 22d/8d IC cleanly
    snap_ok = shadow.build_synthetic_snapshot(t_now, "181226", btc_spot=50000.0, iv=0.65, half_spread_pct=0.006)
    e3, r3 = strat.select_weekly_ic("IC7_UNCOND", snap_ok, "BTC")
    assert r3 == "OK" and e3 is not None
    assert len(e3.legs) == 4
    by_role = {l.role: l for l in e3.legs}
    assert by_role["long_put"].strike < by_role["short_put"].strike < by_role["short_call"].strike < by_role["long_call"].strike
    assert e3.net_credit_usd > 0.0 and e3.max_loss_usd > 0.0 and e3.credit_width_ratio >= 0.04


def test_european_settlement_otm_and_itm_wing_cap() -> None:
    t_now = int(dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    t_exp = int(dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    snap_ok = shadow.build_synthetic_snapshot(t_now, "181226", btc_spot=50000.0, iv=0.65, half_spread_pct=0.006)
    entry, reason = strat.select_weekly_ic("IC7_UNCOND", snap_ok, "BTC")
    assert reason == "OK" and entry is not None

    # 1. OTM settlement at 50000 -> keeps 100% of net credit with $0 settlement fee
    st_otm = strat.settle_iron_condor_at_expiry(entry, t_exp, 50000.0)
    assert st_otm.intrinsic_cost_usd == 0.0
    assert st_otm.settle_fees_usd == 0.0
    assert abs(st_otm.realized_pnl_usd - entry.net_credit_usd) < 1e-4
    assert st_otm.ret_on_risk > 0.0

    # 2. Extreme crash to 30000 (deep past long put wing) -> loss strictly capped by put wing width
    by_role = {l.role: l for l in entry.legs}
    put_wing_usd = (by_role["short_put"].strike - by_role["long_put"].strike) * entry.contract_value
    st_itm = strat.settle_iron_condor_at_expiry(entry, t_exp, 30000.0)
    assert abs(st_itm.intrinsic_cost_usd - put_wing_usd) < 1e-4
    assert st_itm.settle_fees_usd > 0.0
    assert st_itm.realized_pnl_usd < 0.0
    assert -1.0 <= st_itm.ret_on_risk <= -0.5


def test_shadow_safety_invariants_and_selftest() -> None:
    assert strat.classify_slippage_regime(0.0, 1.0, 2.0) == "BELOW_LIVE_DELTA"
    assert strat.classify_slippage_regime(0.8, 1.0, 2.0) == "BELOW_LIVE_DELTA"
    assert strat.classify_slippage_regime(1.5, 1.0, 2.0) == "LIVE_TO_HARSH2X"
    assert strat.classify_slippage_regime(2.5, 1.0, 2.0) == "ABOVE_HARSH2X"
    assert strat.classify_slippage_regime(1.0, 0.0, 0.0) == "NO_DATA"

    for fname in ("ic7_crypto_strategy.py", "ic7_crypto_shadow.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        assert "DeltaClient" not in src or "Never imports `DeltaClient`" in src
        assert "place_order" not in src
        assert "SHADOW_ONLY" in src
    assert shadow.run_selftest() == 0
