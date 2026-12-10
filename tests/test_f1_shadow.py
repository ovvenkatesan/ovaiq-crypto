"""Tests for Rung 3 F1 Paper/Shadow module (Contrarian-Funding + SuperTrend + Live VRP Credit Spreads)."""

from __future__ import annotations

import copy
import datetime as dt
import math
import os
import random

import pytest

import delta_data
import f1_shadow
import harness
import pricing


BAR_S = 3600
# Tuesday 2026-12-08 09:00 UTC -> Friday 2026-12-11 is 3.125d (<5d), Friday 2026-12-18 is 10.125d (valid!)
BASE_NOW = int(dt.datetime(2026, 12, 8, 9, 0, 30, tzinfo=dt.timezone.utc).timestamp())
LAST_BAR_END = int(dt.datetime(2026, 12, 8, 9, 0, 0, tzinfo=dt.timezone.utc).timestamp())


def _base_cfg() -> dict:
    return {
        "capital_usd": 588.24,
        "risk_per_trade_pct": 0.02,
        "daily_loss_pct": 0.05,
        "max_drawdown_pct": 0.20,
        "max_data_age_s": 180,
        "bar_minutes": 60,
        "warmup_bars": 720,
        "max_signal_age_min": 15,
        "pass_observations": 100,
        "underlyings": {"BTC": "BTCUSD", "ETH": "ETHUSD"},
        "f1_shadow": {
            "enabled": True,
            "capital_usd": 588.24,
            "risk_per_trade_pct": 0.02,
            "daily_loss_pct": 0.05,
            "max_drawdown_pct": 0.20,
            "max_data_age_s": 180,
            "max_signal_age_min": 15,
            "max_open_per_underlying": 1,
            "supertrend_period": 10,
            "supertrend_mult": 3.0,
            "funding_mean_hours": 8,
            "funding_z_window_hours": 168,
            "funding_z_thresh": 1.0,
            "atm_iv_min_dte": 4.0,
            "atm_iv_max_dte": 12.5,
            "iv_floor": 0.25,
            "vrp_min": 1.10,
            "expiry_weekday": 4,
            "min_dte_days": 5.0,
            "max_dte_days": 12.5,
            "short_delta_target": 0.22,
            "short_delta_min": 0.14,
            "short_delta_max": 0.30,
            "wing_delta_target": 0.08,
            "wing_delta_min": 0.03,
            "wing_delta_max": 0.14,
            "max_leg_half_spread": 0.15,
            "min_credit_width_ratio": 0.04,
            "gst_rate": 0.18,
            "default_fee_rate": 0.0001,
        },
    }


def _make_perp_bars(
    n: int = 725,
    end_ts: int = LAST_BAR_END,
    start_price: float = 50000.0,
    trend: str = "down",
) -> list[dict]:
    """Generate 1h OHLC bars with low realized vol (~35% ann) and deterministic final SuperTrend direction."""
    rng = random.Random(42)
    closes = [start_price]
    for i in range(1, n):
        # Small oscillatory noise (~35% annualized vol -> hourly std ~ 0.0037)
        step = rng.gauss(0.0, 0.0032)
        if i >= n - 25:
            # Crisp final trend over last 25 bars so SuperTrend(10, 3.0) direction is unambiguous
            step = -0.0055 if trend == "down" else 0.0055
        closes.append(closes[-1] * math.exp(step))
    start = end_ts - n * BAR_S
    bars = []
    for i, c in enumerate(closes):
        bars.append({
            "time": start + i * BAR_S,
            "open": c,
            "high": c * 1.002,
            "low": c * 0.998,
            "close": c,
        })
    return bars


def _make_funding_bars(
    perp_bars: list[dict],
    spike: float = 0.025,
    base: float = 0.005,
    tail_hours: int = 12,
) -> list[dict]:
    """Generate 1h funding bars aligned to perp_bars with controllable tail z-score."""
    out = []
    n = len(perp_bars)
    for i, b in enumerate(perp_bars):
        # Slight oscillation in baseline so std > 0
        val = base + (0.001 if (i % 16) < 8 else -0.001)
        if i >= n - tail_hours:
            val = spike
        out.append({"time": b["time"], "close": val})
    return out


def _make_option_chain(
    und: str,
    spot: float,
    iv: float,
    now_ts: int,
    expiry_codes: tuple[str, ...] = ("101226", "111226", "181226"),
    cv: float = 0.001,
    half_spread: float = 0.01,
    size: int = 5000,
    quote_ts: int | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Build Black-76 priced option tickers + product metadata across multiple expiries."""
    qts = now_ts if quote_ts is None else quote_ts
    step = 1000.0 if und == "BTC" else 50.0
    center = round(spot / step) * step
    strikes = [center + k * step for k in range(-12, 13) if center + k * step > 0]
    tickers: list[dict] = []
    products: dict[str, dict] = {}
    for code in expiry_codes:
        for side in ("C", "P"):
            for k in strikes:
                sym = f"{side}-{und}-{int(k)}-{code}"
                is_call, _, strike, exp_dt = pricing.parse_symbol(sym)
                tt = pricing.year_fraction(exp_dt, now_ts)
                if tt <= 0:
                    continue
                mid = pricing.price(spot, strike, tt, iv, is_call)
                if mid < 0.05:
                    continue
                bid = mid * (1.0 - half_spread)
                ask = mid * (1.0 + half_spread)
                tickers.append({
                    "symbol": sym,
                    "underlying_asset_symbol": und,
                    "spot_price": str(spot),
                    "mark_price": str(mid),
                    "timestamp": qts * 1_000_000,
                    "quotes": {
                        "best_bid": f"{bid:.4f}",
                        "best_ask": f"{ask:.4f}",
                        "bid_size": str(size),
                        "ask_size": str(size),
                    },
                })
                products[sym] = {
                    "symbol": sym,
                    "state": "live",
                    "trading_status": "operational",
                    "contract_value": str(cv),
                    "taker_commission_rate": "0.0001",
                }
    return tickers, products


@pytest.fixture(autouse=True)
def _sandbox_f1(tmp_path, monkeypatch):
    monkeypatch.setattr(f1_shadow, "HALT_FILE", str(tmp_path / "HALT"))
    monkeypatch.setattr(delta_data, "DATA", str(tmp_path))
    monkeypatch.delenv("DELTA_LIVE_TRADING", raising=False)
    f1_shadow._funding_bars_cache.clear()
    f1_shadow._unsettled_logged.clear()
    f1_shadow._last_logged_state.clear()


def test_fee_usd_gst_capped_and_uncapped():
    # Uncapped: 100 contracts * 0.001 cv * 50000 = $5000 notional -> 1bp = $0.50 -> *1.18 = $0.59
    fee = f1_shadow.fee_usd_gst(50000.0, 100, 0.001, 500.0, rate=0.0001, gst_rate=0.18)
    assert fee == pytest.approx(0.50 * 1.18)
    # Capped at 3.5% of premium: premium = 100 * 0.001 * 5.0 = $0.50 -> 3.5% = $0.0175 -> *1.18
    fee_cap = f1_shadow.fee_usd_gst(50000.0, 100, 0.001, 5.0, rate=0.0001, gst_rate=0.18)
    assert fee_cap == pytest.approx(0.035 * 0.50 * 1.18)
    # Zero price / zero contracts -> 0
    assert f1_shadow.fee_usd_gst(50000.0, 0, 0.001, 500.0) == 0.0
    assert f1_shadow.fee_usd_gst(50000.0, 100, 0.001, 0.0) == 0.0


def test_har_rv_and_funding_z_math_exact_parity():
    bars = _make_perp_bars(n=725, trend="down")
    closes = [b["close"] for b in bars]
    res = f1_shadow.compute_har_rv(closes)
    assert res is not None
    rv1, rv7, rv30, har = res
    assert 0.15 < har < 0.70
    assert har == pytest.approx(math.sqrt(0.35 * rv1**2 + 0.40 * rv7**2 + 0.25 * rv30**2))
    # Too few bars fails closed
    assert f1_shadow.compute_har_rv(closes[:300]) is None

    # Exact funding Z-score formula match against raw 8h mean / 168h population std (ddof=0)
    fbars = _make_funding_bars(bars, spike=0.025, base=0.005, tail_hours=8)
    fres = f1_shadow.compute_funding_z(bars, fbars, mean_hours=8, z_window_hours=168)
    assert fres is not None
    f8, fz = fres
    raw = [b["close"] for b in fbars[-168:]]
    expected_f8 = sum(raw[-8:]) / 8.0
    mu = sum(raw) / len(raw)
    sd = math.sqrt(sum((x - mu) ** 2 for x in raw) / len(raw))
    expected_fz = (expected_f8 - mu) / sd
    assert f8 == pytest.approx(expected_f8, rel=1e-12)
    assert fz == pytest.approx(expected_fz, rel=1e-12)
    assert fz > 1.5

    # Stale funding feed (> 2h lag) fails closed
    stale_fbars = fbars[:-5]
    assert f1_shadow.compute_funding_z(bars, stale_fbars) is None


def test_signal_direction_crowded_longs_and_crowded_shorts_and_filters():
    cfg = _base_cfg()["f1_shadow"]
    # 1. Downtrend + crowded longs (+z) + high IV -> CALL_SPREAD
    down_bars = _make_perp_bars(n=725, trend="down")
    spot_down = down_bars[-1]["close"]
    fbars_pos = _make_funding_bars(down_bars, spike=0.030, base=0.004, tail_hours=10)
    tickers_hi, products_hi = _make_option_chain("BTC", spot_down, iv=0.70, now_ts=BASE_NOW)
    sig = f1_shadow.evaluate_signal("BTC", down_bars, fbars_pos, tickers_hi, products_hi, BASE_NOW, cfg)
    assert sig is not None
    assert sig.st_dir == -1
    assert sig.fz >= 1.0
    assert sig.atm_iv == pytest.approx(0.70, abs=0.01)
    assert sig.vrp is not None and sig.vrp >= 1.10
    assert sig.signal == "CALL_SPREAD"

    # 2. Uptrend + crowded shorts (-z) + high IV -> PUT_SPREAD
    up_bars = _make_perp_bars(n=725, trend="up")
    spot_up = up_bars[-1]["close"]
    fbars_neg = _make_funding_bars(up_bars, spike=-0.030, base=0.004, tail_hours=10)
    tickers_up, products_up = _make_option_chain("BTC", spot_up, iv=0.70, now_ts=BASE_NOW)
    sig_put = f1_shadow.evaluate_signal("BTC", up_bars, fbars_neg, tickers_up, products_up, BASE_NOW, cfg)
    assert sig_put is not None
    assert sig_put.st_dir == 1
    assert sig_put.fz <= -1.0
    assert sig_put.signal == "PUT_SPREAD"

    # 3. Uptrend + crowded LONGS (+z) -> FLAT (never fade trend without opposing funding)
    fbars_same = _make_funding_bars(up_bars, spike=0.030, base=0.004, tail_hours=10)
    sig_same = f1_shadow.evaluate_signal("BTC", up_bars, fbars_same, tickers_up, products_up, BASE_NOW, cfg)
    assert sig_same is not None and sig_same.signal == "FLAT" and sig_same.reason == "no_trigger"

    # 4. Low VRP (IV <= HAR-RV) -> FLAT (low_vrp)
    tickers_low, products_low = _make_option_chain("BTC", spot_down, iv=0.26, now_ts=BASE_NOW)
    sig_low = f1_shadow.evaluate_signal("BTC", down_bars, fbars_pos, tickers_low, products_low, BASE_NOW, cfg)
    assert sig_low is not None and sig_low.signal == "FLAT" and sig_low.reason == "low_vrp"


def test_select_friday_spread_picks_exact_friday_gte_5d_and_skips_daily_and_near_friday():
    cfg = _base_cfg()["f1_shadow"]
    spot = 50000.0
    # 101226 = Thu (2.1d), 111226 = Fri (3.1d < 5d), 181226 = Fri (10.1d valid!), 251226 = Fri (17.1d > 12.5d)
    tickers, products = _make_option_chain(
        "BTC", spot, iv=0.65, now_ts=BASE_NOW, expiry_codes=("101226", "111226", "181226", "251226")
    )
    q_call = f1_shadow.select_friday_spread(
        tickers, products, "BTC", "CALL_SPREAD", BASE_NOW, min_quote_ts=LAST_BAR_END, f1_cfg=cfg
    )
    assert q_call is not None
    assert q_call.short_symbol.endswith("-181226")
    assert q_call.long_symbol.endswith("-181226")
    assert q_call.long_strike > q_call.short_strike > spot
    assert 0.14 <= q_call.short_delta <= 0.30
    assert 0.03 <= q_call.long_delta <= 0.14
    assert q_call.net_credit_1c > 0
    assert q_call.max_loss_1c == pytest.approx(q_call.width_1c - q_call.net_credit_1c)

    q_put = f1_shadow.select_friday_spread(
        tickers, products, "BTC", "PUT_SPREAD", BASE_NOW, min_quote_ts=LAST_BAR_END, f1_cfg=cfg
    )
    assert q_put is not None
    assert q_put.short_symbol.endswith("-181226")
    assert q_put.long_strike < q_put.short_strike < spot

    # Stale quote timestamps are rejected
    stale_tickers, stale_products = _make_option_chain(
        "BTC", spot, iv=0.65, now_ts=BASE_NOW, expiry_codes=("181226",), quote_ts=LAST_BAR_END - 60
    )
    assert f1_shadow.select_friday_spread(
        stale_tickers, stale_products, "BTC", "CALL_SPREAD", BASE_NOW, min_quote_ts=LAST_BAR_END, f1_cfg=cfg
    ) is None


def test_full_paper_cycle_open_hold_and_otm_plus_itm_settlement(tmp_path):
    cfg = _base_cfg()
    ledger = f1_shadow.F1PaperLedger(str(tmp_path / "ledger_f1_shadow.sqlite"))

    btc_bars = _make_perp_bars(n=725, trend="down", start_price=50000.0)
    eth_bars = _make_perp_bars(n=725, trend="up", start_price=1500.0)
    btc_fbars = _make_funding_bars(btc_bars, spike=0.030, base=0.004, tail_hours=10)
    eth_fbars = _make_funding_bars(eth_bars, spike=-0.030, base=0.004, tail_hours=10)

    t_btc, p_btc = _make_option_chain("BTC", btc_bars[-1]["close"], iv=0.72, now_ts=BASE_NOW, cv=0.001)
    t_eth, p_eth = _make_option_chain("ETH", eth_bars[-1]["close"], iv=0.75, now_ts=BASE_NOW, cv=0.01)
    snap = {"ts": BASE_NOW, "tickers": t_btc + t_eth}
    products = {**p_btc, **p_eth}

    events = f1_shadow.cycle(
        cfg,
        snap,
        products,
        {"BTC": btc_bars, "ETH": eth_bars},
        ledger,
        BASE_NOW,
        entries=True,
        funding_bars_by_und={"BTC": btc_fbars, "ETH": eth_fbars},
    )
    assert len(events) == 2
    by_und = {e["underlying"]: e for e in events}
    assert by_und["BTC"]["spread_type"] == "CALL_SPREAD"
    assert by_und["ETH"]["spread_type"] == "PUT_SPREAD"

    # Risk sizing: each spread max_loss_usd <= 2% of $588.24 ($11.7648)
    risk_cap = 588.24 * 0.02
    for sp in ledger.open_spreads():
        assert sp.contracts >= 1
        assert sp.max_loss_usd <= risk_cap + 1e-6

    # Second cycle on same hour: must HOLD (no duplicate entry), telemetry preserves action='OPENED'
    events2 = f1_shadow.cycle(
        cfg,
        {"ts": BASE_NOW + 30, "tickers": t_btc + t_eth},
        products,
        {"BTC": btc_bars, "ETH": eth_bars},
        ledger,
        BASE_NOW + 30,
        entries=True,
        funding_bars_by_und={"BTC": btc_fbars, "ETH": eth_fbars},
    )
    assert events2 == []
    assert len(ledger.open_spreads()) == 2
    telem = {r["underlying"]: r for r in ledger.latest_telemetry()}
    assert telem["BTC"]["action"] == "OPENED"
    assert telem["ETH"]["action"] == "OPENED"

    # Settlement at Friday 2026-12-18 12:00 UTC:
    # - BTC CALL_SPREAD settles completely OTM (both payoffs = 0.0) -> full net credit kept, $0 settlement fee
    # - ETH PUT_SPREAD settles partially ITM (short_payoff = 40.0, long_payoff = 0.0) -> exact debit + ITM fee
    btc_sp = [sp for sp in ledger.open_spreads() if sp.underlying == "BTC"][0]
    eth_sp = [sp for sp in ledger.open_spreads() if sp.underlying == "ETH"][0]
    settle_ts = btc_sp.expiry_ts + 60

    # Pending settlement (returns None) leaves spreads open
    assert f1_shadow.settle_expired_spreads(
        ledger, settle_ts, cfg["f1_shadow"], settlement_fetcher=lambda sym: None
    ) == 0
    assert len(ledger.open_spreads()) == 2

    payoffs = {
        btc_sp.short_symbol: 0.0,
        btc_sp.long_symbol: 0.0,
        eth_sp.short_symbol: 40.0,
        eth_sp.long_symbol: 0.0,
    }
    settled_n = f1_shadow.settle_expired_spreads(
        ledger, settle_ts, cfg["f1_shadow"], settlement_fetcher=lambda sym: payoffs[sym]
    )
    assert settled_n == 2
    assert ledger.open_spreads() == []

    all_sp = {r["underlying"]: r for r in ledger.all_spreads()}
    # BTC: 100% OTM win
    assert all_sp["BTC"]["status"] == "SETTLED"
    assert all_sp["BTC"]["settlement_debit_usd"] == pytest.approx(0.0)
    assert all_sp["BTC"]["settlement_fees_usd"] == pytest.approx(0.0)
    assert all_sp["BTC"]["realized_pnl_usd"] == pytest.approx(btc_sp.net_credit_usd)

    # ETH: short leg ITM by 40.0 -> implied settle_spot = short_strike - 40.0
    eth_spot = eth_sp.short_strike - 40.0
    expected_debit = 40.0 * eth_sp.contracts * eth_sp.contract_value
    expected_fee = f1_shadow.fee_usd_gst(
        eth_spot, eth_sp.contracts, eth_sp.contract_value, 40.0, rate=eth_sp.short_fee_rate, gst_rate=0.18
    )
    expected_pnl = eth_sp.net_credit_usd - expected_debit - expected_fee
    assert all_sp["ETH"]["status"] == "SETTLED"
    assert all_sp["ETH"]["settle_spot"] == pytest.approx(eth_spot)
    assert all_sp["ETH"]["settlement_debit_usd"] == pytest.approx(expected_debit)
    assert all_sp["ETH"]["settlement_fees_usd"] == pytest.approx(expected_fee)
    assert all_sp["ETH"]["realized_pnl_usd"] == pytest.approx(expected_pnl)


def test_halt_stale_signal_and_live_trading_refusal(tmp_path, monkeypatch):
    cfg = _base_cfg()
    ledger = f1_shadow.F1PaperLedger(str(tmp_path / "ledger_f1_shadow.sqlite"))
    btc_bars = _make_perp_bars(n=725, trend="down", start_price=50000.0)
    btc_fbars = _make_funding_bars(btc_bars, spike=0.030, base=0.004, tail_hours=10)
    t_btc, p_btc = _make_option_chain("BTC", btc_bars[-1]["close"], iv=0.72, now_ts=BASE_NOW)

    # 1. Hard refusal if DELTA_LIVE_TRADING=YES is set
    monkeypatch.setenv("DELTA_LIVE_TRADING", "YES")
    with pytest.raises(RuntimeError, match="strictly paper/shadow-only"):
        f1_shadow.cycle(
            cfg, {"ts": BASE_NOW, "tickers": t_btc}, p_btc, {"BTC": btc_bars}, ledger, BASE_NOW,
            funding_bars_by_und={"BTC": btc_fbars},
        )
    monkeypatch.delenv("DELTA_LIVE_TRADING")

    # 2. HALT_paper blocks entries cleanly
    (tmp_path / "HALT_paper").write_text("stop")
    ev = f1_shadow.cycle(
        cfg, {"ts": BASE_NOW, "tickers": t_btc}, p_btc, {"BTC": btc_bars}, ledger, BASE_NOW,
        funding_bars_by_und={"BTC": btc_fbars},
    )
    assert ev == []
    assert ledger.open_spreads() == []
    assert ledger.latest_telemetry()[0]["action"].startswith("BLOCKED:HALT")
    (tmp_path / "HALT_paper").unlink()

    # 3. Stale signal (> 15 min after bar close) does not chase
    late_now = LAST_BAR_END + 20 * 60
    t_late, p_late = _make_option_chain("BTC", btc_bars[-1]["close"], iv=0.72, now_ts=late_now)
    ev_late = f1_shadow.cycle(
        cfg, {"ts": late_now, "tickers": t_late}, p_late, {"BTC": btc_bars}, ledger, late_now,
        funding_bars_by_und={"BTC": btc_fbars},
    )
    assert ev_late == []
    assert ledger.latest_telemetry()[0]["action"] == "STALE_SIGNAL"


def test_harness_live_never_creates_f1_shadow_ledger(tmp_path, monkeypatch):
    """Hard paper/live isolation check: --live mode never touches F1 shadow."""
    cfg = copy.deepcopy(_base_cfg())
    cfg["strategies"] = {"supertrend": {"kind": "supertrend"}, "null": {"kind": "coin", "seed": "ovaiq-null-1"}}
    cfg["live_strategy"] = "supertrend"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(__import__("json").dumps(cfg))
    monkeypatch.setenv("DELTA_ENV", "demo")
    monkeypatch.setattr("sys.argv", ["harness.py", "--live", "--report", "--config", str(cfg_path)])
    harness.main()
    assert not (tmp_path / "ledger_f1_shadow.sqlite").exists()


def test_closed_funding_bars_does_not_cache_incomplete_hour(monkeypatch):
    """If Delta's latest 1h funding bar lags top-of-hour, do not lock stale data into cache."""
    calls = {"n": 0}
    asof = LAST_BAR_END + 10  # end == LAST_BAR_END; latest closed bar should be LAST_BAR_END - 3600

    def fake_fetch(_path: str, tries: int = 2):
        calls["n"] += 1
        if calls["n"] == 1:
            # Latest bar missing (only up to end - 2h)
            return [{"time": LAST_BAR_END - 2 * BAR_S, "close": 0.005}]
        # Second call returns the newly published bar at end - 1h
        return [
            {"time": LAST_BAR_END - 2 * BAR_S, "close": 0.005},
            {"time": LAST_BAR_END - BAR_S, "close": 0.006},
        ]

    monkeypatch.setattr(delta_data, "fetch", fake_fetch)
    f1_cfg = _base_cfg()["f1_shadow"]
    r1 = f1_shadow.closed_funding_bars("BTCUSD", asof, f1_cfg)
    assert len(r1) == 1
    assert calls["n"] == 1
    # Because latest bar wasn't present yet, cache was NOT set -> next call fetches again
    r2 = f1_shadow.closed_funding_bars("BTCUSD", asof + 15, f1_cfg)
    assert len(r2) == 2
    assert calls["n"] == 2
    # Now latest bar IS present -> cached for rest of the hour
    r3 = f1_shadow.closed_funding_bars("BTCUSD", asof + 30, f1_cfg)
    assert len(r3) == 2
    assert calls["n"] == 2


def test_telemetry_summary_and_readiness_checker_offline(tmp_path):
    """30-day progress telemetry summary and offline check_f1_readiness gate evaluation."""
    import check_f1_readiness

    cfg = _base_cfg()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(__import__("json").dumps(cfg))
    (tmp_path / "HALT_live").write_text("active halt test\n")

    ledger = f1_shadow.F1PaperLedger(str(tmp_path / "ledger_f1_shadow.sqlite"))
    t0 = LAST_BAR_END - 31 * 86400
    sig0 = f1_shadow.F1Signal(
        underlying="BTC", bar_ts=t0, spot=50000.0, st_dir=1, f8=0.001, fz=0.1,
        rv1=0.4, rv7=0.5, rv30=0.5, har_rv=0.5, atm_iv=0.45, atm_iv_n=8, vrp=0.9,
        signal="FLAT", reason="low_vrp",
    )
    sig1 = f1_shadow.F1Signal(
        underlying="BTC", bar_ts=LAST_BAR_END, spot=51000.0, st_dir=-1, f8=0.02, fz=1.5,
        rv1=0.4, rv7=0.5, rv30=0.5, har_rv=0.5, atm_iv=0.65, atm_iv_n=8, vrp=1.3,
        signal="CALL_SPREAD", reason="crowded_longs_downtrend",
    )
    ledger.record_telemetry(sig0, action="LOW_VRP", equity_usd=588.24, open_count=0, now_ts=t0 + 60)
    ledger.record_telemetry(sig1, action="OPENED", equity_usd=588.24, open_count=1, now_ts=LAST_BAR_END + 60)
    tsum = ledger.telemetry_summary()
    assert tsum["bars"] == 2
    assert tsum["span_days"] == pytest.approx(31.0)
    assert tsum["signals"] == 1
    assert tsum["opens"] == 1
    assert tsum["low_vrp"] == 1

    rep = check_f1_readiness.build_report(tmp_path, cfg_path, offline=True)
    assert rep["halt_live"]["active"] is True
    assert rep["f1_paper"]["days_gate_passed"] is True
    assert rep["f1_paper"]["span_days"] == pytest.approx(31.0)
    assert rep["rung4_gates"]["rung3_30d_paper_complete"] is True
    assert rep["rung4_gates"]["halt_live_active"] is True
    assert (tmp_path / "HALT_live").exists()

