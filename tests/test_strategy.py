"""SuperTrend on the 5-minute candle: a hand-computed example, the indicator's invariants, and
start-independence on real candles.

btc_5m_candles.json holds 2000 closed BTCUSD 5-minute bars from the venue's public
/v2/history/candles (2026-11-16 to 2026-11-23), as rows of [time, high, low, close].
"""
import json
import os
import random

import pytest

import strategy

BAR = 300
WARM = 150  # bars after which any start agrees with any other; measured worst case 138 (config uses 600)
HAND = [(11, 9, 10), (12, 10, 11), (13, 11, 12), (12, 8, 8.5), (9, 7, 8), (13, 8, 12.5)]  # high, low, close


def bars(rows: list[tuple[float, float, float]]) -> list[dict]:
    return [{"time": BAR * i, "high": h, "low": lo, "close": c} for i, (h, lo, c) in enumerate(rows)]


def walk(seed: int, n: int = 500) -> list[dict]:
    """A random walk with gaps and wide bars, so both bands get crossed many times."""
    r, px, rows = random.Random(seed), 100.0, []
    for _ in range(n):
        opened = px * (1 + r.gauss(0, 0.002))  # gap from the previous close
        px = opened * (1 + r.gauss(0, 0.006))
        rows.append((max(opened, px) * (1 + abs(r.gauss(0, 0.002))), min(opened, px) * (1 - abs(r.gauss(0, 0.002))), px))
    return bars(rows)


@pytest.fixture(scope="module")
def btc() -> list[dict]:
    with open(os.path.join(os.path.dirname(__file__), "btc_5m_candles.json")) as f:
        return [dict(zip(("time", "high", "low", "close"), row)) for row in json.load(f)]


@pytest.fixture(scope="module", params=["btc", 1, 2, 3])
def series(request: pytest.FixtureRequest, btc: list[dict]) -> list[dict]:
    return btc if request.param == "btc" else walk(request.param)


def test_supertrend_hand_computed_example():
    # true range 2, 2, 2, 4, 2, 5, so Wilder's ATR(2) from bar 1 on is 2, 2, 3, 2.5, 3.75
    # bar 1: hl2 11, bands 13 and 9; the trend starts long
    # bar 2: hl2 12, raw bands 14 and 10: the upper may only fall, so it stays 13; the lower rises to 10
    # bar 3: hl2 10, raw bands 13 and 7: the lower holds at 10; the close 8.5 is under it: flip short
    # bar 4: hl2 8, raw bands 10.5 and 5.5: the upper falls to 10.5; the lower resets (last close was under it)
    # bar 5: hl2 10.5, raw bands 14.25 and 6.75: the upper holds at 10.5; the close 12.5 is over it: flip long
    assert strategy.supertrend_bands(bars(HAND), 2, 1.0) == [
        None, (1, 13.0, 9.0), (1, 13.0, 10.0), (-1, 13.0, 10.0), (-1, 10.5, 5.5), (1, 10.5, 6.75)]
    assert strategy.supertrend(bars(HAND), 2, 1.0) == [None, 1, 1, -1, -1, 1]


def test_none_only_during_warm_up(series):
    trend = strategy.supertrend(series)  # the defaults: period 10, multiplier 3.0
    assert trend[:9] == [None] * 9 and all(t in (1, -1) for t in trend[9:])
    assert strategy.supertrend(series[:9]) == [None] * 9 and strategy.supertrend([]) == []
    assert strategy.supertrend(series[:10])[9] == 1


def test_bands_only_ratchet_towards_price(series):
    bands = strategy.supertrend_bands(series)
    for i in range(10, len(series)):
        (_, upper0, lower0), (_, upper, lower), last_close = bands[i - 1], bands[i], series[i - 1]["close"]
        if last_close <= upper0:
            assert upper <= upper0  # the upper band never rises while price is below it
        if last_close >= lower0:
            assert lower >= lower0  # the lower band never falls while price is above it


def test_trend_flips_exactly_when_a_close_crosses_the_opposite_band(series):
    bands = strategy.supertrend_bands(series)
    flips = 0
    for i in range(10, len(series)):
        (before, _, _), (now, upper, lower), close = bands[i - 1], bands[i], series[i]["close"]
        crossed = close < lower if before == 1 else close > upper
        assert (now != before) == crossed
        flips += now != before
    assert flips >= 10  # the property was exercised in both directions, not vacuously


def test_start_independence_on_real_candles(btc):
    full = strategy.supertrend(btc)
    for start in sorted({300, 898, *range(25, 1500, 25)}):  # 300 as specified; 898 is the worst start measured
        assert strategy.supertrend(btc[start:])[WARM:] == full[start + WARM:], start
    # and the flip the harness would act on is the same wherever the window began
    assert strategy.last_flip(btc[1390:], BAR, 10, 3.0) == strategy.last_flip(btc, BAR, 10, 3.0)


def test_last_flip_is_the_newest_bar_whose_trend_differs_from_the_bar_before():
    hand = bars(HAND)
    assert strategy.last_flip(hand, BAR, 2, 1.0) == (5 * BAR + BAR, 1)       # bar 5 flipped long; it closes at 1800
    assert strategy.last_flip(hand[:5], BAR, 2, 1.0) == (3 * BAR + BAR, -1)  # before that: bar 3 flipped short
    assert strategy.last_flip(hand[:3], BAR, 2, 1.0) is None                 # no flip yet
    assert strategy.last_flip(hand[:1], BAR, 2, 1.0) is None                 # all warm-up
    # a known flip in a flat tape: bar 12 drops 20 points; later quiet bars do not move the signal
    flat_then_drop = bars([(101.0, 99.0, 100.0)] * 12 + [(81.0, 79.0, 80.0)] * 6)
    assert strategy.supertrend(flat_then_drop) == [None] * 9 + [1] * 3 + [-1] * 6
    for seen in (13, 14, 18):
        assert strategy.last_flip(flat_then_drop[:seen], BAR, 10, 3.0) == (12 * BAR + BAR, -1)
    assert strategy.last_flip(flat_then_drop[:12], BAR, 10, 3.0) is None


def test_bid_and_tradable_fail_closed():
    assert strategy.bid({"quotes": {"best_bid": "10.5", "best_ask": None}}) == 10.5  # no ask needed
    for quotes in (None, {}, {"best_bid": None}, {"best_bid": "0"}, {"best_bid": "-1"}, {"best_bid": "nan"},
                   {"best_bid": "inf"}, {"best_bid": "abc"}):
        assert strategy.bid({"quotes": quotes}) is None
    assert strategy.tradable({"state": "live", "trading_status": "operational"})
    for product in (None, {}, {"state": "live"}, {"trading_status": "operational"},
                    {"state": "live", "trading_status": "disrupted_post_only"},
                    {"state": "live", "trading_status": "disrupted_cancel_only"},
                    {"state": "expired", "trading_status": "operational"},
                    {"state": "upcoming", "trading_status": "operational"}):
        assert not strategy.tradable(product)


def test_active_band_and_coil_step_signal_detects_compressed_step_in_active_leg():
    bar_s = 3600
    c_rows = [
        (100.0 * (1.03 if i % 2 == 0 else 0.97) + 1.0,
         100.0 * (1.03 if i % 2 == 0 else 0.97) - 1.0,
         100.0 * (1.03 if i % 2 == 0 else 0.97))
        for i in range(150)
    ]
    c_rows.append((86.0, 84.5, 85.0))
    for i in range(24):
        c = 85.0 - 0.08 * i
        c_rows.append((c + 0.2, c - 0.2, c))
    c_rows.extend([(86.7, 86.0, 86.5), (87.2, 86.8, 87.0)])
    cs = [{"time": bar_s * i, "high": h, "low": lo, "close": c} for i, (h, lo, c) in enumerate(c_rows)]
    bands = strategy.supertrend_bands(cs, 10, 3.0)
    # active_band returns lower band (b[2]) for +1 and upper band (b[1]) for -1
    for b in bands:
        if b is None:
            assert strategy.active_band(b) is None
        elif b[0] == 1:
            assert strategy.active_band(b) == b[2]
        else:
            assert strategy.active_band(b) == b[1]

    # Flip bar coils then flips +1 and steps upward; signal resolves to (bar_close, +1, leg_start_ts)
    sig = strategy.coil_step_signal(cs, bar_s, 10, 3.0, rv_short_bars=24, rv_long_bars=168, rv_ratio_max=1.05)
    assert sig == (cs[-1]["time"] + bar_s, 1, cs[-2]["time"] + bar_s)

    # If rv_ratio_max is tiny (e.g. 0.01), high RV ratio refuses the signal.
    refused = strategy.coil_step_signal(cs, bar_s, 10, 3.0, rv_short_bars=24, rv_long_bars=168, rv_ratio_max=0.01)
    assert refused is None


def test_is_flat_band_triggers_only_after_strictly_post_entry_flat_bars_and_resets_on_step():
    bar_s = 3600
    # 20 bars rising then flat at the end
    rows = [(100 + i + 0.5, 100 + i - 0.5, 100 + i) for i in range(15)]
    # 5 flat bars whose closes stay inside the same band without pushing a new step
    rows.extend([(113.5, 112.5, 113.0)] * 5)
    cs = [{"time": bar_s * i, "high": h, "low": lo, "close": c} for i, (h, lo, c) in enumerate(rows)]
    # Entry at bar 14 (closes at 15 * bar_s): bars 15..19 are 5 consecutive flat bars strictly after entry_ts
    entry_ts = cs[14]["time"] + bar_s
    assert not strategy.is_flat_band(cs, bar_s, entry_ts, period=10, mult=3.0, flat_bars=6)
    assert strategy.is_flat_band(cs, bar_s, entry_ts, period=10, mult=3.0, flat_bars=5)
    # If entry happened at bar 16 (closes at 17 * bar_s), only 3 bars closed strictly after entry_ts
    later_entry_ts = cs[16]["time"] + bar_s
    assert not strategy.is_flat_band(cs, bar_s, later_entry_ts, period=10, mult=3.0, flat_bars=5)
    # A new upward step resets the flat-band streak
    stepped = cs + [{"time": bar_s * len(cs), "high": 116.5, "low": 115.5, "close": 116.0}]
    assert not strategy.is_flat_band(stepped, bar_s, entry_ts, period=10, mult=3.0, flat_bars=5)


def test_select_contract_iv_rv_gate_and_floor_exempt():
    import datetime
    import pricing

    now_ts = datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.timezone.utc).timestamp()
    expiry = "111226"  # 10 days out
    fwd = 50000.0
    strike = 51500.0
    # Ask priced at 0.90 IV
    symbol = f"C-BTC-{int(strike)}-{expiry}"
    tt = pricing.year_fraction(pricing.parse_symbol(symbol)[3], now_ts)
    ask = pricing.price(fwd, strike, tt, 0.90, True)
    bid = ask * 0.96
    tickers = [{
        "symbol": symbol,
        "underlying_asset_symbol": "BTC",
        "timestamp": int(now_ts * 1_000_000),
        "spot_price": str(fwd),
        "quotes": {"best_bid": str(bid), "best_ask": str(ask)},
    }]
    products = {symbol: {"symbol": symbol, "state": "live", "trading_status": "operational", "contract_value": "0.001"}}
    cfg = {
        "dte_min": 7.0,
        "dte_max": 16.0,
        "delta_min": 0.15,
        "delta_max": 0.65,
        "delta_target": 0.38,
        "max_spread": 0.10,
        "max_iv_rv_ratio": 1.25,
        "iv_floor_exempt": 0.45,
    }
    # rv_7d = 0.68 -> 0.90 > 1.25 * 0.68 (0.85) -> rejected
    assert strategy.select_contract(tickers, "BTC", 1, now_ts, cfg, products, now_ts - 60, rv_7d=0.68) is None
    # Ask priced at 0.42 IV with rv_7d = 0.30 -> 1.25 * 0.30 = 0.375, but iv_floor_exempt = 0.45 allows it
    ask_low = pricing.price(fwd, strike, tt, 0.42, True)
    tickers_low = [{**tickers[0], "quotes": {"best_bid": str(ask_low * 0.96), "best_ask": str(ask_low)}}]
    sel = strategy.select_contract(tickers_low, "BTC", 1, now_ts, cfg, products, now_ts - 60, rv_7d=0.30)
    assert sel is not None and sel[1] == pytest.approx(0.42, abs=1e-4)
    # Without rv_7d, behaves identically to no IV/RV gate
    assert strategy.select_contract(tickers, "BTC", 1, now_ts, cfg, products, now_ts - 60, rv_7d=None) is not None

