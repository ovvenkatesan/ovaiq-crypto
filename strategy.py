"""Signals and contract selection for the long-options harness.

Pure functions: no I/O and no clock, so every decision can be replayed in a test.
"""
import math
import random

import pricing


def breakout(closes: list[float], lookback: int) -> int:
    """+1 if the last close is above all of the prior `lookback` closes, -1 if below all, else 0."""
    if len(closes) < lookback + 1:
        return 0
    last, window = closes[-1], closes[-lookback - 1:-1]
    return 1 if last > max(window) else -1 if last < min(window) else 0


def coin(seed: str, prob: float) -> int:
    """Control arm: fires with probability `prob`, direction by fair coin, deterministic in `seed`."""
    r = random.Random(seed)
    if r.random() >= prob:
        return 0
    return 1 if r.random() < 0.5 else -1


def supertrend_bands(
    candles: list[dict], period: int = 10, mult: float = 3.0
) -> list[tuple[int, float, float] | None]:
    """SuperTrend per closed candle, oldest first: (trend, final upper band, final lower band),
    None during the first period - 1 candles.

    The chart indicator's rules: Wilder-smoothed ATR of the true range, bands at hl2 +/- mult x ATR
    that only ratchet towards price, and a flip when a close crosses the opposite final band.
    Trend +1 is long (green), -1 short. The first bars depend on where the series starts; see
    `warmup_bars` in config.json for how much history makes the result start-independent.
    """
    out: list[tuple[int, float, float] | None] = [None] * len(candles)
    if len(candles) < period:
        return out
    tr = [candles[0]["high"] - candles[0]["low"]]
    for prev, c in zip(candles, candles[1:]):
        tr.append(max(c["high"] - c["low"], abs(c["high"] - prev["close"]), abs(c["low"] - prev["close"])))
    atr = sum(tr[:period]) / period
    upper = lower = 0.0
    trend = 1
    for i in range(period - 1, len(candles)):
        c = candles[i]
        if i >= period:
            atr = (atr * (period - 1) + tr[i]) / period
        mid = (c["high"] + c["low"]) / 2
        raw_upper, raw_lower = mid + mult * atr, mid - mult * atr
        if i == period - 1:
            upper, lower = raw_upper, raw_lower
        else:
            prev_close = candles[i - 1]["close"]
            upper = raw_upper if raw_upper < upper or prev_close > upper else upper
            lower = raw_lower if raw_lower > lower or prev_close < lower else lower
        if trend == 1 and c["close"] < lower:
            trend = -1
        elif trend == -1 and c["close"] > upper:
            trend = 1
        out[i] = (trend, upper, lower)
    return out


def supertrend(candles: list[dict], period: int = 10, mult: float = 3.0) -> list[int | None]:
    """SuperTrend direction per closed candle, oldest first: +1 or -1, None during warm-up."""
    return [b and b[0] for b in supertrend_bands(candles, period, mult)]


def active_band(band: tuple[int, float, float] | None) -> float | None:
    """Active trailing SuperTrend band: lower support on +1, upper resistance on -1."""
    if band is None:
        return None
    return band[2] if band[0] == 1 else band[1]


def is_coil_step_at(
    closes: list[float],
    bands: list[tuple[int, float, float] | None],
    idx: int,
    leg_start: int,
    bar_s: int,
    rv_short_bars: int = 24,
    rv_long_bars: int = 168,
    rv_ratio_max: float = 1.05,
) -> bool:
    """True when `idx` is a stepping SuperTrend bar during compressed short-term realized vol."""
    if idx < max(leg_start, rv_long_bars, rv_short_bars) or bands[idx] is None:
        return False
    prev_band = bands[idx - 1]
    cur_level = active_band(bands[idx])
    prev_level = active_band(prev_band)
    step_now = (idx == leg_start) or (
        prev_band is not None and cur_level is not None and prev_level is not None and abs(cur_level - prev_level) > 1e-9
    )
    if not step_now:
        return False
    periods_per_year = (365.0 * 86400.0) / bar_s
    rv_short = pricing.realized_vol(closes[idx - rv_short_bars : idx + 1], periods_per_year)
    rv_long = pricing.realized_vol(closes[idx - rv_long_bars : idx + 1], periods_per_year)
    return rv_long > 0.0 and rv_short <= rv_ratio_max * rv_long


def coil_step_signal(
    candles: list[dict],
    bar_s: int,
    period: int = 10,
    mult: float = 3.0,
    rv_short_bars: int = 24,
    rv_long_bars: int = 168,
    rv_ratio_max: float = 1.05,
) -> tuple[int, int, int] | None:
    """Newest coil+step bar `(signal_end_ts, direction, leg_start_ts)` in the active leg, or None."""
    bands = supertrend_bands(candles, period, mult)
    if not bands or bands[-1] is None:
        return None
    direction = bands[-1][0]
    leg_start = len(bands) - 1
    while leg_start > 0 and bands[leg_start - 1] is not None and bands[leg_start - 1][0] == direction:
        leg_start -= 1
    if leg_start == 0 or bands[leg_start - 1] is None:
        return None
    closes = [c["close"] for c in candles]
    leg_start_ts = candles[leg_start]["time"] + bar_s
    for idx in range(len(bands) - 1, leg_start - 1, -1):
        if is_coil_step_at(closes, bands, idx, leg_start, bar_s, rv_short_bars, rv_long_bars, rv_ratio_max):
            return candles[idx]["time"] + bar_s, direction, leg_start_ts
    return None


def is_flat_band_at(bands: list[tuple[int, float, float] | None], end_idx: int, flat_bars: int) -> bool:
    """True if the active SuperTrend band stayed unchanged for `flat_bars` consecutive closed bars ending at `end_idx`."""
    if flat_bars <= 0 or end_idx < flat_bars or end_idx >= len(bands):
        return False
    for m in range(end_idx - flat_bars + 1, end_idx + 1):
        cur, prev = bands[m], bands[m - 1]
        if cur is None or prev is None or cur[0] != prev[0]:
            return False
        cur_level, prev_level = active_band(cur), active_band(prev)
        if cur_level is None or prev_level is None or abs(cur_level - prev_level) > 1e-9:
            return False
    return True


def is_flat_band(
    candles: list[dict],
    bar_s: int,
    entry_ts: int,
    period: int = 10,
    mult: float = 3.0,
    flat_bars: int = 24,
) -> bool:
    """True when `flat_bars` consecutive bars all closed strictly after `entry_ts` with an unchanged SuperTrend band."""
    if flat_bars <= 0 or len(candles) <= flat_bars:
        return False
    if candles[-flat_bars]["time"] + bar_s <= entry_ts or candles[-1]["time"] + bar_s <= entry_ts:
        return False
    bands = supertrend_bands(candles, period, mult)
    return is_flat_band_at(bands, len(candles) - 1, flat_bars)


def last_flip(candles: list[dict], bar_s: int, period: int, mult: float) -> tuple[int, int] | None:
    """The newest closed bar on which the trend changed: (its close time, the new trend), or None.

    That bar is the signal. `candles` must hold closed bars only; `time` is each bar's start.
    """
    bands = supertrend_bands(candles, period, mult)
    for i in range(len(bands) - 1, 0, -1):
        now, before = bands[i], bands[i - 1]
        if now and before and now[0] != before[0]:
            return candles[i]["time"] + bar_s, now[0]
    return None


def _num(value: object) -> float | None:
    """A finite number above zero, else None. Quote fields arrive as strings and may be null."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if 0 < number < math.inf else None


def quote(ticker: dict) -> tuple[float, float] | None:
    """(best_bid, best_ask) when both sides are quoted and sane, else None."""
    q = ticker.get("quotes") or {}
    try:
        bid, ask = float(q["best_bid"]), float(q["best_ask"])
    except (KeyError, TypeError, ValueError):
        return None
    return (bid, ask) if 0 < bid <= ask else None


def bid(ticker: dict) -> float | None:
    """The best bid alone, which is all a sell or a mark-to-market needs; None when there is none."""
    return _num((ticker.get("quotes") or {}).get("best_bid"))


def tradable(product: dict | None) -> bool:
    """True only when the venue takes a taker order on it: live and fully operational.

    Every new listing starts in a post-only auction (trading_status disrupted_post_only), where an
    immediate-or-cancel order is refused. A missing product or missing field means not tradable.
    """
    return bool(product) and product.get("state") == "live" and product.get("trading_status") == "operational"


def select_contract(
    tickers: list[dict], underlying: str, direction: int, now_ts: float, cfg: dict,
    products: dict[str, dict], min_quote_ts: float, rv_7d: float | None = None,
) -> tuple[dict, float, float] | None:
    """Contract to buy for a view: (ticker, implied vol at the ask, |delta|), or None.

    Calls for direction > 0, puts for < 0; expiry inside the DTE band, spread under the
    cap, and the delta closest to target. Vol and delta come from our own pricer at the
    ask, the price we would actually pay. Only contracts a taker can trade (`products` is
    the venue's catalogue) whose own quote timestamp is at or after `min_quote_ts` (unix
    seconds) are considered, so a stale or pre-signal quote is never bought.
    """
    best: tuple[dict, float, float] | None = None
    for t in tickers:
        if t.get("underlying_asset_symbol") != underlying:
            continue
        if not tradable(products.get(t["symbol"])) or (t.get("timestamp") or 0) < min_quote_ts * 1_000_000:
            continue
        is_call, _, strike, expiry = pricing.parse_symbol(t["symbol"])
        if is_call != (direction > 0):
            continue
        tt = pricing.year_fraction(expiry, now_ts)
        if not cfg["dte_min"] <= tt * 365 <= cfg["dte_max"]:
            continue
        bq = quote(t)
        if bq is None or (bq[1] - bq[0]) / bq[1] > cfg["max_spread"]:
            continue
        fwd = _num(t.get("spot_price"))  # nullable in the feed
        if fwd is None:
            continue
        iv = pricing.implied_vol(bq[1], fwd, strike, tt, is_call)
        if iv is None:
            continue
        max_iv_rv = cfg.get("max_iv_rv_ratio")
        if max_iv_rv is not None and rv_7d is not None and rv_7d > 0:
            iv_floor = cfg.get("iv_floor_exempt", 0.0)
            if iv > max(max_iv_rv * rv_7d, iv_floor):
                continue
        delta = abs(pricing.greeks(fwd, strike, tt, iv, is_call)["delta"])
        if not cfg["delta_min"] <= delta <= cfg["delta_max"]:
            continue
        if best is None or abs(delta - cfg["delta_target"]) < abs(best[2] - cfg["delta_target"]):
            best = (t, iv, delta)
    return best
