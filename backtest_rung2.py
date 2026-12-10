"""395.8-day walk-forward verification of Rung 2 (BTCUSD + ETHUSD 1h Volatility-Coil SuperTrend)."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import statistics
import sys
import time

import broker as brk
import delta_data
import harness
import pricing
import strategy

ROOT = os.path.dirname(os.path.abspath(__file__))


def fetch_1h(sym: str, chunks: int = 5) -> list[dict]:
    end = int(time.time()) - (int(time.time()) % 3600)
    jobs = [(sym, end - (k + 1) * 1900 * 3600, end - k * 1900 * 3600) for k in range(chunks)]

    def _job(args: tuple[str, int, int]) -> list[dict]:
        s, a, b = args
        rows = delta_data.fetch(f"/v2/history/candles?resolution=1h&symbol={s}&start={a}&end={b}")
        return [r for r in rows if a <= r["time"] < b]

    by_t: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=chunks) as ex:
        for batch in ex.map(_job, jobs):
            for r in batch:
                by_t[r["time"]] = r
    return [by_t[t] for t in sorted(by_t)]


def bisect_strike(fwd: float, tt: float, iv: float, target_abs_delta: float, is_call: bool) -> float:
    lo, hi = fwd * 0.25, fwd * 4.0
    want = target_abs_delta if is_call else -target_abs_delta
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        d = pricing.greeks(fwd, mid, tt, iv, is_call)["delta"]
        # Black-76 delta is monotonically decreasing in K for both calls (+1->0) and puts (0->-1).
        if d > want:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def surface_iv(rv1: float, rv7: float, rv30: float, floor: float, is_call: bool) -> float:
    """Delta Exchange India calibrated IV surface (2026-12-08 live snapshot audit: Call IV < Put IV,
    +7.0 to +7.6 vol-pt put skew). Fixed accidental `1.12 * base * 1.12` (1.2544 > 1.25) Call-killer typo."""
    base = max(rv7, 0.55 * rv7 + 0.45 * rv30)
    if is_call:
        return max(floor, 1.12 * base, 0.95 * rv1)
    return max(floor, 1.05 * 1.176 * base, 0.99 * rv1)


def half_spread(sym: str, iv: float, pessimistic: bool = False) -> float:
    """Half-spread calibrated to 1,881 live Delta India 7-16 DTE 0.28-0.48d snapshots
    (live medians: 0.38% BTC / 0.47% ETH; conservative default: 0.45% BTC / 0.55% ETH).
    Set pessimistic=True for the legacy 2.1% / 3.5% stress test."""
    if pessimistic:
        base = 0.021 if sym == "BTCUSD" else 0.035
    else:
        base = 0.0045 if sym == "BTCUSD" else 0.0055
    return base * (1.20 if iv > 0.95 else 1.0)


def sim_symbol(
    sym: str,
    cs: list[dict],
    cfg: dict,
    fee_rate: float,
    use_coil_and_gates: bool,
    dte_days: float,
    target_delta: float,
    flat_bars: int,
    stop_loss: float | None,
    max_hold_h: int,
    warmup: int,
    mid_ts: int,
    pessimistic_spread: bool = False,
) -> tuple[list[float], list[float], list[float], list[float], list[float], list[int], int, int]:
    closes = [c["close"] for c in cs]
    n = len(cs)
    st_cfg = cfg["supertrend"]
    coil_cfg = cfg["coil"]
    period, mult = int(st_cfg["period"]), float(st_cfg["multiplier"])
    rv_short = int(coil_cfg["rv_short_bars"])
    rv_long = int(coil_cfg["rv_long_bars"])
    rv_ratio_max = float(coil_cfg["rv_ratio_max"])
    max_iv_rv = float(cfg["contract"]["max_iv_rv_ratio"])
    iv_floor = float(cfg["contract"]["iv_floor_exempt"])

    bands = strategy.supertrend_bands(cs, period, mult)
    floor = 0.32 if sym == "BTCUSD" else 0.36
    bar_s = int(cfg["bar_minutes"]) * 60
    bars_per_year = 365 * 86400 / bar_s

    rv1_arr = [
        pricing.realized_vol(closes[max(0, i - 24) : i + 1], bars_per_year) if i >= 24 else 0.5
        for i in range(n)
    ]
    rv7_arr = [
        pricing.realized_vol(closes[max(0, i - rv_long) : i + 1], bars_per_year) if i >= rv_long else 0.5
        for i in range(n)
    ]
    rv30_arr = [
        pricing.realized_vol(closes[max(0, i - 720) : i + 1], bars_per_year) if i >= 720 else rv7_arr[i]
        for i in range(n)
    ]

    legs: list[tuple[int, int, int]] = []
    cur_s, cur_d = None, None
    for i in range(warmup, n):
        b = bands[i]
        if b is None:
            continue
        d = b[0]
        if cur_d is None:
            cur_s, cur_d = i, d
        elif d != cur_d:
            legs.append((cur_s, i, cur_d))
            cur_s, cur_d = i, d

    all_r, trn_r, oos_r, null_r, hold_h, ent_ts = [], [], [], [], [], []
    n_calls, n_puts = 0, 0
    tt0 = dte_days / 365.0

    for leg_start, leg_end, d in legs:
        ent_i: int | None = None
        for i in range(leg_start, leg_end):
            if use_coil_and_gates:
                if not strategy.is_coil_step_at(closes, bands, i, leg_start, bar_s, rv_short, rv_long, rv_ratio_max):
                    continue
                is_call = d > 0
                iv_now = surface_iv(rv1_arr[i], rv7_arr[i], rv30_arr[i], floor, is_call)
                if iv_now > max(max_iv_rv * rv7_arr[i], iv_floor):
                    # Mirror harness/strategy: continue scanning later coil-step bars in the same leg.
                    continue
                ent_i = i
                break
            else:
                if i == leg_start:
                    ent_i = i
                    break

        if ent_i is None:
            continue

        s0 = closes[ent_i]
        is_call = d > 0
        iv0 = surface_iv(rv1_arr[ent_i], rv7_arr[ent_i], rv30_arr[ent_i], floor, is_call)
        k_st = bisect_strike(s0, tt0, iv0, target_delta, is_call)
        p0 = pricing.price(s0, k_st, tt0, iv0, is_call)
        hsp0 = half_spread(sym, iv0, pessimistic=pessimistic_spread)
        ask0 = p0 * (1.0 + hsp0)
        if ask0 <= 0:
            continue
        fee0 = brk.fee_usd(s0, ask0, rate=fee_rate)

        # Paired coin-flip control at identical entry/gates/exits.
        rng = random.Random(f"{cfg['strategies']['null']['seed']}:{sym}:{cs[ent_i]['time']}")
        c_isc = rng.random() > 0.5
        civ0 = surface_iv(rv1_arr[ent_i], rv7_arr[ent_i], rv30_arr[ent_i], floor, c_isc)
        ck_st = bisect_strike(s0, tt0, civ0, target_delta, c_isc)
        cp0 = pricing.price(s0, ck_st, tt0, civ0, c_isc)
        chsp0 = half_spread(sym, civ0, pessimistic=pessimistic_spread)
        cask0 = cp0 * (1.0 + chsp0)
        cfee0 = brk.fee_usd(s0, cask0, rate=fee_rate)

        max_i = min(n - 1, ent_i + max_hold_h)
        ex_i = max_i
        c_ex_i = max_i
        st_done = False
        c_done = cask0 <= 0.0
        for k in range(ent_i + 1, max_i + 1):
            structural_exit = (
                (bands[k] is not None and bands[k][0] != d)
                or (flat_bars > 0 and k >= ent_i + flat_bars and strategy.is_flat_band_at(bands, k, flat_bars))
            )
            if structural_exit:
                if not st_done:
                    ex_i = k
                    st_done = True
                if not c_done:
                    c_ex_i = k
                    c_done = True
                break
            if stop_loss is not None and k < max_i:
                dt_k = (cs[k]["time"] - cs[ent_i]["time"]) / 86400.0 / 365.0
                ttk = max(tt0 - dt_k, 1e-4)
                if not st_done:
                    ivk = surface_iv(rv1_arr[k], rv7_arr[k], rv30_arr[k], floor, is_call)
                    hspk = half_spread(sym, ivk, pessimistic=pessimistic_spread)
                    bidk = max(0.0, pricing.price(closes[k], k_st, ttk, ivk, is_call) * (1.0 - hspk))
                    if (bidk - ask0) / ask0 <= -stop_loss:
                        ex_i = k
                        st_done = True
                if not c_done:
                    civk = surface_iv(rv1_arr[k], rv7_arr[k], rv30_arr[k], floor, c_isc)
                    chspk = half_spread(sym, civk, pessimistic=pessimistic_spread)
                    cbidk = max(0.0, pricing.price(closes[k], ck_st, ttk, civk, c_isc) * (1.0 - chspk))
                    if (cbidk - cask0) / cask0 <= -stop_loss:
                        c_ex_i = k
                        c_done = True
                if st_done and c_done:
                    break

        dt_y = (cs[ex_i]["time"] - cs[ent_i]["time"]) / 86400.0 / 365.0
        tt1 = max(tt0 - dt_y, 1e-4)
        s1 = closes[ex_i]
        iv1 = surface_iv(rv1_arr[ex_i], rv7_arr[ex_i], rv30_arr[ex_i], floor, is_call)
        hsp1 = half_spread(sym, iv1, pessimistic=pessimistic_spread)
        bid1 = max(0.0, pricing.price(s1, k_st, tt1, iv1, is_call) * (1.0 - hsp1))
        fee1 = brk.fee_usd(s1, bid1, rate=fee_rate)
        ret = (bid1 - fee1 - ask0 - fee0) / (ask0 + fee0)

        c_dt_y = (cs[c_ex_i]["time"] - cs[ent_i]["time"]) / 86400.0 / 365.0
        c_tt1 = max(tt0 - c_dt_y, 1e-4)
        cs1 = closes[c_ex_i]
        civ1 = surface_iv(rv1_arr[c_ex_i], rv7_arr[c_ex_i], rv30_arr[c_ex_i], floor, c_isc)
        chsp1 = half_spread(sym, civ1, pessimistic=pessimistic_spread)
        cbid1 = max(0.0, pricing.price(cs1, ck_st, c_tt1, civ1, c_isc) * (1.0 - chsp1))
        cfee1 = brk.fee_usd(cs1, cbid1, rate=fee_rate)
        nret = (cbid1 - cfee1 - cask0 - cfee0) / (cask0 + cfee0) if cask0 > 0 else 0.0

        all_r.append(ret)
        null_r.append(nret)
        ent_ts.append(cs[ent_i]["time"] + bar_s)
        hold_h.append((cs[ex_i]["time"] - cs[ent_i]["time"]) / 3600.0)
        if is_call:
            n_calls += 1
        else:
            n_puts += 1
        if cs[ent_i]["time"] < mid_ts:
            trn_r.append(ret)
        else:
            oos_r.append(ret)

    return all_r, trn_r, oos_r, null_r, hold_h, ent_ts, n_calls, n_puts


def group_by_signal_bar(returns: list[float], timestamps: list[int]) -> list[float]:
    """Average same-bar BTC+ETH returns into one observation, matching harness.observations()."""
    groups: dict[int, list[float]] = {}
    for ret, ts in sorted(zip(returns, timestamps), key=lambda x: x[1]):
        groups.setdefault(ts, []).append(ret)
    return [statistics.mean(vals) for vals in groups.values()]


def run_suite(
    label: str,
    candles: dict[str, list[dict]],
    cfg: dict,
    fee_rates: dict[str, float],
    use_coil_and_gates: bool,
    dte_days: float,
    target_delta: float,
    flat_bars: int,
    stop_loss: float | None,
    max_hold_h: int,
    warmup: int,
    mid_ts: int,
    pessimistic_spread: bool = False,
) -> tuple[float, float, float, float]:
    comb_r, comb_trn, comb_oos, comb_nr, comb_h, comb_ts = [], [], [], [], [], []
    tot_calls, tot_puts = 0, 0
    by_u = {}
    for sym, cs in candles.items():
        r, trn, oos, nr, hh, ets, nc, np_ = sim_symbol(
            sym,
            cs,
            cfg,
            fee_rates[sym],
            use_coil_and_gates,
            dte_days,
            target_delta,
            flat_bars,
            stop_loss,
            max_hold_h,
            warmup,
            mid_ts,
            pessimistic_spread=pessimistic_spread,
        )
        comb_r.extend(r)
        comb_trn.extend(trn)
        comb_oos.extend(oos)
        comb_nr.extend(nr)
        comb_h.extend(hh)
        comb_ts.extend(ets)
        tot_calls += nc
        tot_puts += np_
        by_u[sym] = (statistics.mean(r) * 100, statistics.mean(trn) * 100, statistics.mean(oos) * 100, len(r), nc, np_)

    obs_r = group_by_signal_bar(comb_r, comb_ts)
    obs_nr = group_by_signal_bar(comb_nr, comb_ts)
    win = 100.0 * sum(1 for x in comb_r if x > 0) / len(comb_r)
    mean = statistics.mean(comb_r) * 100
    trn_m = statistics.mean(comb_trn) * 100
    oos_m = statistics.mean(comb_oos) * 100
    diff, low = harness.welch_lower(obs_r, obs_nr)
    vs_null = diff * 100
    low975 = low * 100
    med_h = statistics.median(comb_h)
    btc_m, btc_t, btc_o, btc_n, btc_c, btc_p = by_u["BTCUSD"]
    eth_m, eth_t, eth_o, eth_n, eth_c, eth_p = by_u["ETHUSD"]
    print(
        f"{label:44s} | n={len(comb_r):3d} (C:{tot_calls:3d}/P:{tot_puts:3d}) obs={len(obs_r):3d} "
        f"(BTC={btc_n}[{btc_c}C/{btc_p}P],ETH={eth_n}[{eth_c}C/{eth_p}P]) "
        f"win={win:4.1f}% hold={med_h:4.1f}h mean={mean:+6.2f}% TRN={trn_m:+6.2f}% OOS={oos_m:+6.2f}% "
        f"| vsNull={vs_null:+6.2f}% low97.5={low975:+6.2f}% "
        f"| BTC={btc_m:+5.2f}%({btc_t:+5.2f}/{btc_o:+5.2f}) ETH={eth_m:+5.2f}%({eth_t:+5.2f}/{eth_o:+5.2f})"
    )
    return trn_m, oos_m, vs_null, low975


def main() -> int:
    with open(os.path.join(ROOT, "config.json"), "r") as f:
        cfg = json.load(f)

    prods = delta_data.read_products()
    btc_rates = {brk.product_fee_rate(p) for p in prods.values() if p.get("underlying_asset_symbol") == "BTC"}
    eth_rates = {brk.product_fee_rate(p) for p in prods.values() if p.get("underlying_asset_symbol") == "ETH"}
    live_rates = {
        "BTCUSD": max(btc_rates) if btc_rates else 0.0001,
        "ETHUSD": max(eth_rates) if eth_rates else 0.0001,
    }
    std_rates = {"BTCUSD": 0.0003, "ETHUSD": 0.0003}

    candles = {sym: fetch_1h(sym, chunks=5) for sym in ("BTCUSD", "ETHUSD")}
    warmup = int(cfg["warmup_bars"])
    n_min = min(len(v) for v in candles.values())
    mid_ts = candles["BTCUSD"][warmup + (n_min - warmup) // 2]["time"]
    days = (candles["BTCUSD"][-1]["time"] - candles["BTCUSD"][warmup]["time"]) / 86400.0
    print(
        f"Walk-forward window after {warmup}h warmup: {days:.1f} days "
        f"(BTC bars={len(candles['BTCUSD'])}, ETH bars={len(candles['ETHUSD'])}, "
        f"live_rates={live_rates}, std_rates={std_rates})"
    )

    # 1. Literal 3-Step Baseline (5d DTE, 0.40 delta, flip-to-flip exit, no coil/IV gate)
    run_suite(
        "1. Literal 3-Step Baseline (live fee)",
        candles,
        cfg,
        live_rates,
        use_coil_and_gates=False,
        dte_days=5.0,
        target_delta=0.40,
        flat_bars=0,
        stop_loss=None,
        max_hold_h=10000,
        warmup=warmup,
        mid_ts=mid_ts,
    )

    # 2. Shipped Rung 2 Config at live venue taker fee rate & real Delta India spreads (0.45%/0.55%)
    dte_mid = 0.5 * (float(cfg["contract"]["dte_min"]) + float(cfg["contract"]["dte_max"]))
    trn_live, oos_live, vs_null_live, low_live = run_suite(
        "2. Shipped Rung 2 (1bp, real 0.45/0.55% spr)",
        candles,
        cfg,
        live_rates,
        use_coil_and_gates=True,
        dte_days=dte_mid,
        target_delta=float(cfg["contract"]["delta_target"]),
        flat_bars=int(cfg["exits"]["flat_bars"]),
        stop_loss=float(cfg["exits"]["stop_loss"]),
        max_hold_h=int(cfg["exits"]["max_hold_h"]),
        warmup=warmup,
        mid_ts=mid_ts,
        pessimistic_spread=False,
    )

    # 3. Shipped Rung 2 Config at conservative 3 bps fee & real spreads
    trn_std, oos_std, vs_null_std, low_std = run_suite(
        "3. Shipped Rung 2 (3bp, real 0.45/0.55% spr)",
        candles,
        cfg,
        std_rates,
        use_coil_and_gates=True,
        dte_days=dte_mid,
        target_delta=float(cfg["contract"]["delta_target"]),
        flat_bars=int(cfg["exits"]["flat_bars"]),
        stop_loss=float(cfg["exits"]["stop_loss"]),
        max_hold_h=int(cfg["exits"]["max_hold_h"]),
        warmup=warmup,
        mid_ts=mid_ts,
        pessimistic_spread=False,
    )

    # 4. Legacy pessimistic spread stress test (2.1% BTC / 3.5% ETH)
    run_suite(
        "4. Shipped Rung 2 (1bp, pess 2.1/3.5% spr)",
        candles,
        cfg,
        live_rates,
        use_coil_and_gates=True,
        dte_days=dte_mid,
        target_delta=float(cfg["contract"]["delta_target"]),
        flat_bars=int(cfg["exits"]["flat_bars"]),
        stop_loss=float(cfg["exits"]["stop_loss"]),
        max_hold_h=int(cfg["exits"]["max_hold_h"]),
        warmup=warmup,
        mid_ts=mid_ts,
        pessimistic_spread=True,
    )

    passed = (
        trn_live > 0
        and oos_live > 0
        and vs_null_live > 0
        and low_live > 0
        and trn_std > 0
        and oos_std > 0
        and vs_null_std > 0
    )
    print(
        f"VERDICT: {'PASS' if passed else 'FAIL'} "
        f"(live TRN={trn_live:+.2f}%, OOS={oos_live:+.2f}%, vsNull={vs_null_live:+.2f}%, low97.5={low_live:+.2f}%; "
        f"3bp TRN={trn_std:+.2f}%, OOS={oos_std:+.2f}%, vsNull={vs_null_std:+.2f}%)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
