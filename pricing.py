"""Black-76 pricing for Delta Exchange India BTC/ETH options (European, cash-settled).

Conventions measured against Delta's own published numbers (tests/test_pricing.py):
- forward: the spot index, the same for every expiry (r = 0, no carry). Pass the
  ticker's ``spot_price`` with ``mark_price``; Delta's ``greeks`` block was computed
  at ``greeks.spot``.
- time: calendar seconds to 12:00 UTC on the expiry date over a 365-day year,
  measured from the ticker's own ``timestamp`` (microseconds) when reproducing Delta.
- units: delta and gamma per 1 USD of underlying, vega per vol point (0.01),
  theta per calendar day.
"""
import math
import statistics
from datetime import datetime, timezone

SECONDS_PER_YEAR = 365 * 86400


def parse_symbol(symbol: str) -> tuple[bool, str, float, datetime]:
    """(is_call, underlying, strike, expiry as timezone-aware UTC datetime)."""
    kind, underlying, strike, day = symbol.split("-")
    if kind not in ("C", "P"):
        raise ValueError(f"not an option symbol: {symbol}")
    expiry = datetime.strptime(day, "%d%m%y").replace(hour=12, tzinfo=timezone.utc)
    return kind == "C", underlying, float(strike), expiry


def year_fraction(expiry: datetime, now_ts: float) -> float:
    """Time to expiry in years from a unix timestamp; 0.0 if already expired."""
    return max(expiry.timestamp() - now_ts, 0.0) / SECONDS_PER_YEAR


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))  # erfc keeps precision in the far tails


def _d1(f: float, k: float, t: float, sigma: float) -> tuple[float, float]:
    v = sigma * math.sqrt(t)
    return math.log(f / k) / v + 0.5 * v, v


def price(f: float, k: float, t: float, sigma: float, is_call: bool) -> float:
    """Black-76 undiscounted option price, USD per 1 unit of underlying."""
    if t <= 0 or sigma <= 0:
        return max(f - k, 0.0) if is_call else max(k - f, 0.0)
    d1, v = _d1(f, k, t, sigma)
    if is_call:
        return f * _ncdf(d1) - k * _ncdf(d1 - v)
    return k * _ncdf(v - d1) - f * _ncdf(-d1)


def implied_vol(px: float, f: float, k: float, t: float, is_call: bool) -> float | None:
    """Volatility that reproduces px; None when px is outside no-arbitrage bounds or t <= 0.

    The bounds are open: a price at intrinsic (no time value) has no defined vol.
    """
    intrinsic = max(f - k, 0.0) if is_call else max(k - f, 0.0)
    if t <= 0 or not intrinsic < px < (f if is_call else k):
        return None
    lo, hi = 0.0, 1.0
    while price(f, k, t, hi, is_call) < px:  # ends: price -> upper bound > px as vol grows
        hi *= 2.0
    for _ in range(100):  # bisection: price is monotone in vol, so this cannot diverge
        mid = 0.5 * (lo + hi)
        if price(f, k, t, mid, is_call) < px:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def greeks(f: float, k: float, t: float, sigma: float, is_call: bool) -> dict[str, float]:
    """delta, gamma, vega, theta in the SAME units the exchange reports them."""
    if t <= 0 or sigma <= 0:
        itm = f > k if is_call else f < k
        return {"delta": (1.0 if is_call else -1.0) if itm else 0.0,
                "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    d1, v = _d1(f, k, t, sigma)
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return {
        "delta": _ncdf(d1) if is_call else -_ncdf(-d1),
        "gamma": pdf / (f * v),
        "vega": f * pdf * math.sqrt(t) / 100.0,  # per vol point
        "theta": -f * pdf * sigma / (2.0 * math.sqrt(t)) / 365.0,  # per calendar day
    }


def realized_vol(closes: list[float], periods_per_year: float) -> float:
    """Annualised close-to-close volatility of log returns; 0.0 with fewer than 3 closes."""
    if len(closes) < 3:
        return 0.0
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    return statistics.stdev(rets) * math.sqrt(periods_per_year)
