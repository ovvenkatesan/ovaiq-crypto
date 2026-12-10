"""Pricing engine checks: internal consistency first, then agreement with Delta's own numbers.

Unit part only: pytest tests/test_pricing.py -m "not integration"
"""
import logging
import math
import statistics
from datetime import datetime, timezone

import pytest

import delta_data
import pricing

log = logging.getLogger(__name__)

# (forward, strike, years, vol). Strikes sit -3..+3 standard deviations from the forward so
# every case keeps time value a double can resolve: 6 hours to 6 months, 20% to 250% vol.
CASES = [
    (f, f * math.exp(z * s * math.sqrt(t)), t, s)
    for f in (1400.0, 45000.0)
    for t in (6 / 8760, 1 / 365, 7 / 365, 30 / 365, 180 / 365)
    for s in (0.2, 0.6, 1.2, 2.5)
    for z in (-3.0, -1.0, 0.0, 1.0, 3.0)
]


@pytest.mark.parametrize("is_call", [True, False])
def test_implied_vol_recovers_sigma(is_call: bool) -> None:
    for f, k, t, s in CASES:
        px = pricing.price(f, k, t, s, is_call)
        assert pricing.implied_vol(px, f, k, t, is_call) == pytest.approx(s, abs=1e-8), (f, k, t, s)


def test_put_call_parity() -> None:
    for f, k, t, s in CASES:
        c, p = pricing.price(f, k, t, s, True), pricing.price(f, k, t, s, False)
        assert c - p == pytest.approx(f - k, abs=1e-9 * f), (f, k, t, s)


def test_implied_vol_outside_bounds_is_none() -> None:
    f, k, t = 45000.0, 44000.0, 7 / 365
    assert pricing.implied_vol(1000.0, f, k, t, True) is None  # exactly intrinsic: no time value
    assert pricing.implied_vol(990.0, f, k, t, True) is None  # below intrinsic
    assert pricing.implied_vol(f, f, k, t, True) is None  # a call cannot be worth the forward
    assert pricing.implied_vol(k, f, k, t, False) is None  # a put cannot be worth the strike
    assert pricing.implied_vol(-1.0, f, k, t, False) is None
    assert pricing.implied_vol(500.0, f, k, 0.0, False) is None  # expired
    assert pricing.implied_vol(500.0, f, k, -0.01, False) is None
    s = pricing.implied_vol(0.9 * f, f, k, t, True)  # extreme but arbitrage-free
    assert s is not None and pricing.price(f, k, t, s, True) == pytest.approx(0.9 * f)


def test_expired_option_is_worth_intrinsic() -> None:
    assert pricing.price(45000.0, 44000.0, 0.0, 0.8, True) == 1000.0
    assert pricing.price(45000.0, 44000.0, 0.0, 0.8, False) == 0.0
    flat = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    assert pricing.greeks(45000.0, 44000.0, 0.0, 0.8, False) == flat
    assert pricing.greeks(45000.0, 44000.0, -1.0, 0.8, True) == {**flat, "delta": 1.0}


@pytest.mark.parametrize("is_call", [True, False])
def test_greek_units_match_finite_differences(is_call: bool) -> None:
    f, k, t, s = 45000.0, 47000.0, 10 / 365, 0.7

    def px(df: float = 0.0, dt: float = 0.0, ds: float = 0.0) -> float:
        return pricing.price(f + df, k, t + dt, s + ds, is_call)

    g = pricing.greeks(f, k, t, s, is_call)
    day = 1 / 365
    assert g["delta"] == pytest.approx((px(df=1.0) - px(df=-1.0)) / 2.0, rel=1e-6)  # per 1 USD
    assert g["gamma"] == pytest.approx((px(df=10.0) - 2 * px() + px(df=-10.0)) / 100.0, rel=1e-4)
    assert g["vega"] == pytest.approx((px(ds=1e-4) - px(ds=-1e-4)) / 2e-4 / 100.0, rel=1e-6)  # per vol point
    assert g["theta"] == pytest.approx((px(dt=-1e-3 * day) - px(dt=1e-3 * day)) / 2e-3, rel=1e-5)  # per day


def test_parse_symbol() -> None:
    expiry = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)
    assert pricing.parse_symbol("C-BTC-71000-111226") == (True, "BTC", 71000.0, expiry)
    assert pricing.parse_symbol("C-BTC-71000-111226")[3].tzinfo == timezone.utc
    assert pricing.parse_symbol("P-ETH-900-290127") == (
        False, "ETH", 900.0, datetime(2027, 1, 29, 12, tzinfo=timezone.utc))
    for bad in ("BTCUSD", "X-BTC-71000-111226", "C-BTC-71000-321226", "C-BTC-abc-111226"):
        with pytest.raises(ValueError):
            pricing.parse_symbol(bad)


def test_year_fraction() -> None:
    expiry = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)
    ts = expiry.timestamp()
    assert pricing.year_fraction(expiry, ts - 86400) == pytest.approx(1 / 365)
    assert pricing.year_fraction(expiry, ts - 6 * 3600) == pytest.approx(0.25 / 365)
    assert pricing.year_fraction(expiry, ts) == 0.0
    assert pricing.year_fraction(expiry, ts + 1) == 0.0


def test_realized_vol() -> None:
    assert pricing.realized_vol([], 365) == 0.0
    assert pricing.realized_vol([100.0, 101.0], 365) == 0.0
    assert pricing.realized_vol([100.0 * 1.01**i for i in range(10)], 365) == pytest.approx(0.0, abs=1e-12)
    r = math.log(1.1)  # returns +r, -r, +r, -r: sample stdev r * sqrt(4/3)
    assert pricing.realized_vol([100.0, 110.0, 100.0, 110.0, 100.0], 365) == pytest.approx(
        r * math.sqrt(4 / 3) * math.sqrt(365))


@pytest.mark.integration
def test_expiry_is_delta_settlement_time() -> None:
    for symbol, product in delta_data.read_products().items():
        assert pricing.parse_symbol(symbol)[3] == datetime.fromisoformat(product["settlement_time"]), symbol


@pytest.mark.integration
def test_agrees_with_exchange_on_liquid_contracts() -> None:
    snap = delta_data.read_snapshots(1)[-1]
    rows = []
    for tk in snap["tickers"]:
        q, g = tk.get("quotes") or {}, tk.get("greeks") or {}
        is_call, und, k, expiry = pricing.parse_symbol(tk["symbol"])
        t = pricing.year_fraction(expiry, tk["timestamp"] / 1e6)  # the ticker's own clock (microseconds)
        two_sided = float(q.get("best_bid") or 0) > 0 and float(q.get("best_ask") or 0) > 0
        if und in ("BTC", "ETH") and t >= 6 / 8760 and two_sided and q.get("mark_iv") and g:
            usd_volume = float(tk["volume"] or 0) * float(tk["spot_price"])  # volume is in coins
            rows.append((usd_volume, tk["symbol"], is_call, k, t, tk))
    rows = sorted(rows, reverse=True)[:20]  # symbols are unique, so ties never compare the dicts
    assert len(rows) == 20

    errors: dict[str, list[tuple[float, str]]] = {n: [] for n in ("iv", "delta", "gamma", "vega", "theta")}
    for _, symbol, is_call, k, t, tk in rows:
        q, g = tk["quotes"], tk["greeks"]
        mark_iv = float(q["mark_iv"])
        # Delta marks off the spot index with no carry: the forward is spot_price for every expiry.
        iv = pricing.implied_vol(float(tk["mark_price"]), float(tk["spot_price"]), k, t, is_call)
        errors["iv"].append((math.inf if iv is None else abs(iv - mark_iv), symbol))
        # Delta's greeks block was computed at greeks.spot with mark_iv: compare like for like.
        mine = pricing.greeks(float(g["spot"]), k, t, mark_iv, is_call)
        errors["delta"].append((abs(mine["delta"] - float(g["delta"])), symbol))
        for name in ("gamma", "vega", "theta"):
            errors[name].append((abs(mine[name] / float(g[name]) - 1), symbol))  # relative

    median, summary = {}, {}
    for name, errs in errors.items():
        values = [e for e, _ in errs]
        median[name] = statistics.median(values)
        summary[name] = "median %.6f p90 %.6f worst %.6f (%s)" % (
            median[name], statistics.quantiles(values, n=10)[-1], *max(errs))
        log.info("%s error vs Delta over %d contracts: %s", name, len(errs), summary[name])
    assert median["iv"] <= 0.005, summary["iv"]  # target: half a vol point
    assert median["delta"] <= 0.001, summary["delta"]
    for name in ("gamma", "vega", "theta"):
        assert median[name] <= 0.01, summary[name]  # 1% relative: far below any unit slip (x100, x365)
