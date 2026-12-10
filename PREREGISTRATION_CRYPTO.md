# Pre-Registration: Delta Exchange India Crypto 5.7-Year Multi-Regime Volatility & Funding Shootout (Phase 2)

**Locked Before Evaluation:** `2026-12-10`
**Scope:** Strictly zero-touch 5.7-year evaluation (`2021-04-01` to `2026-12-09`, `~2,079` days, `~49,900` hourly bars per asset across **BTC** and **ETH**) of 4 pre-registered defined-risk option structures on Delta Exchange India (`BTC` + `ETH`), plus 2 unfiltered/anti null controls.
**Live Code Impact:** ZERO. No live order path is touched (`ovaiq-crypto-harness-prod-live.service` remains stopped/disabled with `HALT_live` present).

---

## 1. Chronological Split & Zero-Lookahead Discipline
- **Warmup Window:** `2021-03-24 .. 2021-03-31` (`720h` / `168h` causal warmup for Corsi HAR-RV, 168h funding z-score, 10-bar SuperTrend, and 60d DVOL z-score).
- **STRICT ZERO-TOUCH PRE-HOLDOUT (3.5 Years):** `2021-04-01 .. 2024-09-30` (`1,279` days — completely unseen during `ovaiq-crypto`'s Rung 2 discovery! Covers 2021 China crash & bull blowoff, 2022 Terra/Luna/3AC/FTX `-77%` collapse, 2023 low-vol bear grind & SVB, and 2024 ETF launch + Yen carry crash).
- **DISCOVERY / RECENT WINDOW (2.2 Years):** `2024-10-01 .. 2026-12-09` (`799` days — the original Rung 2 discovery window covering 2024-2025 bull/chop and 2025-2026 VRP compression & drawdown).
- **No Parameter Tuning:** Zero grid search, zero post-hoc threshold edits. Every candidate counts toward `K = 4` in Holm-Bonferroni and Deflated Sharpe Ratio (`DSR(4)`).
- **Anti-Lookahead Funding Alignment:** Binance 8h perpetual funding is strictly causal — at hour `t`, only funding settlements with `ts <= t` are visible (forward-filled across the 8h window), matching `f1_shadow.py`'s exact `8h` rolling mean and `168h` causal z-score (`f_z`).

## 2. Exact Pricing, Volatility Surface & Delta India Microstructure Model
Calibrated strictly from Phase 1 (`phase1_crypto_vol_diagnostic.py`, `2,950` recorded live Delta Exchange India option snapshots, Dec 7-10 2026):
- **Underlying:** `BTCUSDT` and `ETHUSDT` 1h perpetual OHLCV (`Binance Futures` 5.7y archive, verified `corr > 0.999` spot parity and `corr = 0.62..0.64` / `85..87%` funding sign parity vs Delta India).
- **ATM IV Baseline:** Hourly real Deribit 30d `DVOL` (`deribit_btc_dvol_1h.npz`, `deribit_eth_dvol_1h.npz`).
- **Surface A (Calibrated Delta India Smile):** Empirically calibrated from 2,950 live Delta India snapshots:
  - Calls: mildly inverted/flat (`-0.07 * max(0, 0.50 - |delta|) / 0.35` multiplier -> ~`-3%` at 22d, `-5%` at 08d).
  - Puts: steep downside skew (`+0.35 * dist + 1.45 * dist^2` where `dist = max(0, 0.50 - |delta|)` -> ~`+16%` at 22d, `+38%` at 08d, matching live `84%/102%` BTC and `89%/113%` ETH puts).
- **Surface B (Flat Smile Control):** Zero skew/smile (`IV(K) = IV_atm`).
- **Delta Exchange India Exact Fees & Settlement:**
  - European cash-settled at Friday `12:00 UTC` (`OTM` expires at `$0` with `$0` fee; `ITM` settles at intrinsic with settlement fee `min(0.0001 * spot, 0.035 * intrinsic) * 1.18`).
  - Entry fee per leg: `min(0.0001 * spot, 0.035 * premium) * 1.18` (18% GST included).
  - Live half-spreads from Phase 1: BTC `22d = 0.65%`, `08d = 1.15%`; ETH `22d = 1.07%`, `08d = 1.95%`.
- **6 Stress Lenses:**
  - `L1_LiveDelta_095x`: Calibrated Smile + `1.0x` Live Spreads + `18%` GST + conservative `0.95x` term-structure factor (7d IV vs 30d DVOL).
  - `L2_Harsh2x_088x`: Calibrated Smile + `2.0x` Spreads + `18%` GST + harsh `0.88x` contango discount.
  - `L3_FlatSmile_095x`: Zero skew/smile + `1.0x` spreads + `0.95x` term structure.
  - `L4_Delay4h_095x`: Signal at hour `t`, execution at `t + 4h` (checks against funding/candle boundary lookahead).
  - `L5_ZeroVRP_Adversarial`: Sets `IV = RV7` (zero Volatility Risk Premium — isolates pure directional funding/trend alpha).
  - `L6_LiveParity_103x`: Uses `1.03x` term-structure factor matching actual Dec 2026 live Delta India 4-11d ATM IV / DVOL (`1.034x` BTC, `1.033x` ETH).
- **Risk Sizing & Non-Overlapping Accounting:** Max `1` active position per asset (`BTC`, `ETH`) at any time (no overlapping trades on the same asset). Equal risk allocation `2.0%` of equity per trade on defined Max-Loss (`width - net_credit`). Minimum net-credit/width ratio `>= 4.0%` (matches `f1_shadow.py`).

## 3. Pre-Registered Structural Hypotheses (`K = 4`) + 2 Null Controls

1. **`X1_F1_Exact_Live`** *(Exact Deployed `f1_shadow.py` Zero-Touch Audit — ZERO parameter changes)*
   - **Entry:** `VRP = (IV_atm / max(HAR_RV, 0.10)) >= 1.10`, `IV_atm >= 25%`, `1h SuperTrend(10, 3.0)` direction `st_dir`, `168h` causal z-score of `8h` funding mean `f_z`:
     - `f_z >= +1.0` AND `st_dir == +1` -> Sell `22d` Call / Buy `08d` Call (`CALL_SPREAD`).
     - `f_z <= -1.0` AND `st_dir == -1` -> Sell `22d` Put / Buy `08d` Put (`PUT_SPREAD`).
   - **Expiry:** Earliest real Friday `12:00 UTC` within `[5.0, 12.5]` DTE. Held to Friday settlement.

2. **`X2_F1_RichVRP_NoST`** *(Pure Contrarian Funding + Rich VRP — Drops SuperTrend)*
   - **Entry:** `VRP >= 1.20`, `IV_atm >= 25%`, `DVOL z60 < +1.5`:
     - `f_z >= +1.0` -> Sell `22d` Call / Buy `08d` Call.
     - `f_z <= -1.0` -> Sell `22d` Put / Buy `08d` Put.
   - **Expiry:** Earliest real Friday `12:00 UTC` within `[5.0, 12.5]` DTE. Held to Friday settlement.

3. **`X3_VRP_IronCondor_7d`** *(Pure Weekly Delta-Neutral Crypto VRP Iron Condor)*
   - **Entry:** `VRP >= 1.25`, `IV_atm >= 25%`, `DVOL z60 < +1.25`.
   - **Structure:** Sell `22d` Call + Sell `22d` Put, Buy `08d` Call + Buy `08d` Put (`IRON_CONDOR`).
   - **Expiry:** Earliest real Friday `12:00 UTC` within `[5.0, 12.5]` DTE. Held to Friday settlement.

4. **`X4_VRP_IronCondor_14d`** *(Bi-Weekly 14d Wide Crypto VRP Iron Condor)*
   - **Entry:** `VRP >= 1.20`, `IV_atm >= 25%`, `DVOL z60 < +1.25`.
   - **Structure:** Sell `20d` Call + Sell `20d` Put, Buy `08d` Call + Buy `08d` Put (`IRON_CONDOR`).
   - **Expiry:** Real Friday `12:00 UTC` within `[10.0, 18.0]` DTE. Held to Friday settlement.

- **Diagnostic Null Controls (Not Candidate Strategies):**
  - `NULL_Uncond_IC_7d`: Always-on weekly `22d/8d` Iron Condor (zero VRP/funding filter).
  - `NULL_F1_AntiFund`: Exact `X1_F1_Exact_Live` trigger with OPPOSITE spread direction (tests whether contrarian funding adds true directional edge over generic short-vol VRP).

## 4. Formal Pass / Kill Gates (ALL 5 MUST PASS FOR SHADOW PROMOTION)
1. **Gate 1 (Zero-Touch Pre-Holdout Survival `2021-04..2024-09`):** Under `L1_LiveDelta_095x`, Pre-Holdout `PF >= 1.30`, `Mean RoR > +2.0%`, AND under `L2_Harsh2x_088x`, Pre-Holdout `PF >= 1.15`.
2. **Gate 2 (Statistical Significance & Multiple Testing):** Full 5.7y `N >= 100` trades, `t-stat >= 2.0`, Holm-Bonferroni (`K = 4`) `p_Holm < 0.05`, AND Deflated Sharpe Ratio `DSR(4) >= 0.95`.
3. **Gate 3 (Multi-Regime & Dual-Asset Robustness):** Positive net PnL in BOTH Pre-Holdout (`2021-2024`) AND Discovery (`2024-2026`), positive on BOTH `BTC` and `ETH`, positive in `>= 4/6` calendar years (`2021..2026`), and portfolio MaxDD `< 15%` at `2%` risk/trade.
4. **Gate 4 (Stress Lens Survival):** Full 5.7y `PF >= 1.25` under `L3_FlatSmile_095x` AND `L4_Delay4h_095x`.
5. **Gate 5 (Beat Unfiltered & Anti Controls):** Candidate must deliver strictly higher risk-adjusted Sharpe OR meaningfully lower MaxDD than `NULL_Uncond_IC_7d`, and any funding-directional candidate (`X1`, `X2`) must beat `NULL_F1_AntiFund` on the untouched 3.5y Pre-Holdout.
