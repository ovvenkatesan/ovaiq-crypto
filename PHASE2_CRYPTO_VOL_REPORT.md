# Phase 2 Report: Delta Exchange India Crypto 5.7-Year Volatility & Funding Shootout (2026-12-10)

**Verdict:**
- **Old `supertrend` Long-Options (`harness.py`):** **DEAD / FROZEN** (live already halted via `data/HALT_live`; paper harness stopped & disabled).
- **Existing `f1_shadow.py` (`X1_F1_Exact_Live`: Contrarian Funding + SuperTrend):** **FALSIFIED / KILLED** on 3.5-year untouched Pre-Holdout (`2021-04 .. 2024-09`: `PF = 0.88`, `-5.8%`; Full 5.7y: `PF = 0.86`, `-10.8%`, `DSR(4) = 0.022`, **beaten by its own Anti-Control `NULL_F1_AntiFund` `+12.5%`**!).
- **Structural Winners (Weekly 22d/8d Delta-Neutral Crypto VRP Iron Condors — `SHADOW_ONLY`):**
  - **`NULL_Uncond_IC_7d` (Zero-Parameter Weekly 22d/8d Iron Condor):** **6/6 calendar years positive (2021-2026)**, Full 5.7y `L1_LiveDelta_095x` **`PF = 1.29`, `TotEq = +58.7%`, `SR = +1.11`, `t = +2.64`, `DSR(4) = 0.967`** (`L6_LiveParity_103x`: **`PF = 1.56`, `TotEq = +118.0%`, `MaxDD = 9.0%`, `SR = +1.94`, `t = +4.62`, `DSR(4) = 0.999`**).
  - **`X3_VRP_IronCondor_7d` (`VRP >= 1.25, DVOL z60 < +1.25`):** **6/6 calendar years positive (2021-2026)**, cuts MaxDD nearly in half (`6.4%` vs `11.9%` on `L1`), `L1_095x` `PF = 1.30`, `SR = +0.83`, `t = +1.97`; `L6_103x` **`PF = 1.43`, `TotEq = +54.4%`, `SR = +1.27`, `t = +3.04`, `DSR(4) = 0.961`**.
- **Live Code Status:** **STRICTLY `SHADOW_ONLY` (`zero_broker_orders=True`)** — `ovaiq-crypto-harness-prod-live.service` AND `ovaiq-crypto-harness-paper.service` are stopped & disabled (`data/HALT_live` + `data/HALT_paper` locked). Only passive `ovaiq-crypto-collector-prod.service` remains active to collect live Delta India option snapshots.

---

## 1. Pre-Registration & Zero-Touch Protocol
- **Pre-registration locked prior to execution:** `PREREGISTRATION_CRYPTO.md`
- **Audit script:** `phase2_crypto_vol_shootout.py`
- **Data archive (`data_backfill/`, isolated from live):** 5.7 years (`2021-03-24 .. 2026-12-10`) of hourly real Deribit 30d DVOL (`50,100` rows each for BTC & ETH) + Binance 1h perpetual OHLCV (`50,640` rows each) + Binance 8h perpetual funding (`6,303` settlements each, verified `corr = 0.62..0.64`, `85%..87%` sign agreement vs Delta 2y hourly funding).
- **Splits:**
  - **STRICT ZERO-TOUCH PRE-HOLDOUT (3.5 Years):** `2021-04-01 .. 2024-09-30` (completely unseen during Rung 2 / 2C discovery; covers 2021 China crash, 2022 Terra/Luna/3AC/FTX `-77%` crash, 2023 bear grind, 2024 ETF bull & Yen carry crash).
  - **DISCOVERY / RECENT WINDOW (2.2 Years):** `2024-10-01 .. 2026-12-09` (original Rung 2 window; covers 2025-2026 post-ETF VRP compression).
- **Microstructure Calibration (`phase1_crypto_vol_diagnostic.py`, `2,950` live Delta India snapshots, Dec 7-10 2026):**
  - Live Delta India 4-11d ATM IV / Deribit 30d DVOL = **`1.034x` (BTC)** and **`1.033x` (ETH)**.
  - Live half-spreads: BTC 22d `0.63%-0.73%`, 8d `1.02%-1.56%`; ETH 22d `1.09%-1.20%`, 8d `1.45%-1.86%`.
  - Exact Delta India fees + 18% GST consume only **`4.0%-4.6%`** of weekly credit. 1-contract max-loss = **`$4.49` (BTC)** / **`$1.57` (ETH)**.
  - **6 Stress Lenses:** `L1_LiveDelta_095x` (conservative 0.95x DVOL + 1x spreads + 18% GST), `L2_Harsh2x_088x` (2x spreads + 0.88x IV), `L3_FlatSmile_095x` (zero smile), `L4_Delay4h_095x` (+4h lag), `L5_ZeroVRP_Adversarial` (`IV = RV7`), `L6_LiveParity_103x` (actual live Dec 2026 `1.03x` IV/DVOL ratio).

---

## 2. Full 5.7-Year Shootout Results (2% Risk/Trade, Simultaneous BTC + ETH)

| Strategy | Full N (`L1`) | Pre-3.5y PF (`L1`) | Dis-2.2y PF (`L1`) | Full PF (`L1_095x`) | Full TotEq (`L1`) | MaxDD (`L1`) | SR (`L1`) | t-stat / p_Holm / DSR4 (`L1`) | Full PF / TotEq / SR (`L6_103x`) | ZeroVRP PF (`L5`) | Pos Yrs | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`X1_F1_Exact_Live`** *(deployed `f1_shadow.py`)* | 287 | **0.88** (-5.8%) | **0.82** (-5.3%) | **0.86** | **-10.8%** | 19.5% | -0.36 | -0.86 / 1.000 / 0.022 | 1.18 / +12.2% / +0.43 | 0.80 | 3/6 | **KILLED (Failed Pre-Holdout & beaten by Anti-Control)** |
| **`X2_F1_RichVRP_NoST`** *(Funding only, no ST)* | 261 | **1.83** (+20.6%) | **0.81** (-5.4%) | 1.29 | +14.0% | 9.4% | +0.58 | +1.38 / 0.252 / 0.614 | 1.58 / +32.5% / +1.19 | 0.86 | 4/6 | **KILLED (Collapsed in 2025-26, beaten by Uncond IC)** |
| **`X3_VRP_IronCondor_7d`** *(VRP>=1.25, z60<1.25)* | 311 | **1.26** (+16.4%) | **1.40** (+10.0%) | **1.30** | **+27.9%** | **6.4%** | +0.83 | +1.97 / 0.097 / 0.800 | **1.43 / +54.4% / +1.27** | 0.76 | **6/6** | **NEAR-PASS (`SHADOW_ONLY` — cuts MaxDD in half)** |
| **`X4_VRP_IronCondor_14d`** *(Bi-weekly 14d IC)* | 206 | 0.96 (-2.6%) | 0.87 (-3.5%) | 0.93 | -6.0% | 11.5% | -0.19 | -0.45 / 1.000 / 0.063 | 1.24 / +18.2% / +0.60 | 0.63 | 1/6 | **KILLED (14d tail risk overwhelms VRP)** |
| **`NULL_Uncond_IC_7d`** *(Zero-Param Weekly IC)* | **586** | **1.39** (+43.5%) | **1.15** (+10.6%) | **1.29** | **+58.7%** | 11.9% | **+1.11** | **+2.64 / — / 0.967** | **1.56 / +118.0% / +1.94** | **1.02** | **6/6** | **STRUCTURAL WINNER (`SHADOW_ONLY` Benchmark)** |
| **`NULL_F1_AntiFund`** *(Opposite funding of X1)* | 287 | **1.11** (+11.1%) | **1.22** (+5.6%) | **1.15** | **+12.5%** | 11.5% | +0.31 | +0.74 / — / — | 1.26 / +17.2% / +0.60 | 0.82 | 5/6 | *Anti-Control (Beat X1 by +23.3%!)* |

---

## 3. Forensic Root-Cause Findings (Why This Audit Saved Real Capital)

### A. Why `f1_shadow.py` (`X1_F1_Exact_Live`) Was an Overfit Trap
1. **Failed its own 3.5-year Pre-Holdout (`2021-04 .. 2024-09`):** Lost `-5.8%` (`PF = 0.88`) on Pre-Holdout and `-10.8%` (`PF = 0.86`) over 5.7 years (`BTC = -1.6%, ETH = -9.0%`). Lost money in 2021 (`-0.4%`), 2022 (`-11.1%`), and 2024 (`-9.4%`).
2. **Beaten by its own Anti-Control (`NULL_F1_AntiFund`):** Taking the *exact opposite* funding direction on the exact same trigger produced **`+12.5%` (`PF = 1.15`)** vs `X1`'s **`-10.8%` (`PF = 0.86`)**.
3. **Why Rung 2C Looked Good Previously:** Rung 2C only tested `2024-10 .. 2026-12` (2.2 years) and tested `4.0..8.5` DTE whereas live `f1_shadow.py` actually deploys `5.0..12.5` DTE (entering 10-12 DTE spreads that suffered `-100%` blowups on `2025-02-16`, `2025-11-11`, and `2026-09-14`).
4. **SuperTrend Actively Damaged the Trade:** Side decomposition showed selling Call Spreads into SuperTrend uptrends (`CALL_SPD PF = 0.86`) and Put Spreads into downtrends (`PUT_SPD PF = 0.73`) destroyed edge. Dropping SuperTrend (`X2`) lifted Pre-Holdout from `PF 0.88` to `PF 1.83`, yet still collapsed in Discovery (`PF 0.81`) and lost to the zero-parameter Iron Condor.

### B. Why Weekly 22d/8d Delta-Neutral Crypto VRP Iron Condors (`NULL_Uncond_IC_7d` & `X3`) Work Structurally
1. **Pure, Verified Economic Mechanism:** Over 5.7 years (`2021-2026`), Deribit 30d DVOL averaged **`+10.3` vol pts above forward 7d RV on BTC (`77.8%` win rate)** and **`+7.6` vol pts on ETH (`73.0%` win rate)**. When `L5_ZeroVRP_Adversarial` sets `IV = RV7`, `NULL_Uncond_IC_7d` drops from `PF 1.29..1.56` straight to `PF 1.02` (`t = +0.47`, pure noise) — proving 100% of the alpha is real Volatility Risk Premium, not luck or smile artifacts.
2. **Survives Every Crypto Regime & Stress Control:**
   - **6/6 positive calendar years (2021-2026)** for BOTH `NULL_Uncond_IC_7d` (`+10.0%, +23.3%, +2.4%, +6.5%, +2.4%, +4.4%` under `L1_095x`) and `X3_VRP_IronCondor_7d` (`+6.8%, +9.9%, +2.2%, +0.5%, +0.4%, +5.8%`).
   - Survived the 2022 `-77%` Terra/Luna/3AC/FTX crash with **`+23.3% (PF 1.96)`** (`NULL_Uncond_IC_7d`) and **`+9.9% (PF 1.64)`** (`X3`).
   - Survives Zero Smile (`L3`: `PF 1.29`, `t = +2.70`), `+4h` Delay (`L4`: `PF 1.37`, `t = +3.20`), Ex-Top5 Best Removed (`ExTop5_PF = 1.28..1.54`), and even `2x` harsh spreads + `0.88x` IV (`L2`: `PF 1.04`, Pre-Holdout `1.11`).
3. **The Honest Caveat (2025-2026 Post-ETF VRP Compression — Why `SHADOW_ONLY`):**
   - Phase 1 showed 7d Crypto VRP compressed sharply after BTC/ETH ETF institutionalization: BTC 7d VRP fell from **`+11.8` vol pts (`2021-2024`)** to **`+2.9` vol pts (`2025-2026`, `-0.1` pts in 2026 YTD)**; ETH fell from **`+12.4` pts** to **`+1.5` pts**.
   - Consequently, under conservative `0.95x` DVOL (`L1`), `NULL_Uncond_IC_7d` compressed from `PF 1.39` to `PF 1.15`, while under live Delta India `1.03x` parity (`L6`), it remained strong at `PF 1.40` (`SR +1.41`).
   - **Only live Delta India shadow fills** can prove whether real executable 4-leg fills sustain `L6` (`PF ~1.40+`) or compress toward `L1` (`PF ~1.15`).

---

## 4. Disciplined Next Step (Implemented Now)
1. **Freeze & Stop Dead Harnesses:** Keep `ovaiq-crypto-harness-prod-live.service` stopped/disabled (`data/HALT_live`), AND stop/disable `ovaiq-crypto-harness-paper.service` (`data/HALT_paper`) so neither dead `supertrend` nor falsified `f1_shadow.py` runs.
2. **Keep Passive Data Collector Active:** `ovaiq-crypto-collector-prod.service` continues recording real Delta India BTC/ETH option snapshots every 30s (zero broker orders, zero rate-limit impact on NSE/MCX).
3. **Deploy Frozen Read-Only Shadow Scorer (`ic7_crypto_strategy.py`, `ic7_crypto_shadow.py`, `tests/test_ic7_crypto_shadow.py`):**
   - Evaluates **`IC7_UNCOND`** (zero-parameter weekly 22d/8d IC) and **`IC7_VRP_GATE`** (`X3`: `VRP >= 1.25, DVOL z60 < +1.25`) side-by-side on recorded live Delta India snapshots in strict `SHADOW_ONLY` mode (`zero_broker_orders=True`).
   - Tracks real executable 4-leg bid-ask credit, 18% GST fees, live `ATM IV / DVOL` ratio, and `real_to_model_slip_ratio` across `>= 12` non-overlapping weekly Friday settlements (`~3` months) before any live `$` is ever considered.
