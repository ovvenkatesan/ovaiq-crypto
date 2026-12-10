# ovaiq-crypto

**STATUS: OLD HARNESSES FROZEN (2026-12-10, 0.0001% Audit) — Weekly Delta-Neutral IC7 in `SHADOW_ONLY`**

- **Frozen / Dead**:
  - Old `supertrend` long-options live & paper harnesses (`harness.py`): **STOPPED & DISABLED** (`ovaiq-crypto-harness-prod-live.service` and `ovaiq-crypto-harness-paper.service` are both `inactive` / `disabled`; `data/HALT_live` and `data/HALT_paper` locked).
  - Old `f1_shadow.py` (`X1_F1_Exact_Live`: 7d Contrarian-Funding + SuperTrend): **FALSIFIED** across 3.5 years of untouched Pre-Holdout (`2021-04..2024-09`, `PF = 0.88`, `-5.8%`, beaten by its own Anti-Control `+12.5%`!). See [`PHASE2_CRYPTO_VOL_REPORT.md`](PHASE2_CRYPTO_VOL_REPORT.md).
- **Active Passive Collector**:
  - `ovaiq-crypto-collector-prod.service` remains `active` strictly read-only, recording live Delta Exchange India BTC & ETH option chain snapshots (`data/snapshots/*.jsonl.gz`) with zero broker orders and zero impact on NSE/MCX rate limits.
- **Validated Structural Winner (`SHADOW_ONLY`, `zero_broker_orders=True`)**:
  - 5.7-year zero-touch audit (`2021-03-24..2026-12-09`, real hourly Deribit DVOL + Binance 1h spot/funding + 2,950 live Delta India snapshots) proved **Weekly Friday 22d/8d Delta-Neutral Crypto VRP Iron Condors** (`IC7_UNCOND` and VRP-gated `IC7_VRP_GATE`) pass **6/6 calendar years (`2021..2026`)**, survive the 2022 Terra/Luna/3AC/FTX crash (`+23.3%`), survive flat-smile, +4h delay, `Ex-Top5`, and `2x` harsh spreads, while collapsing to pure noise (`t = +0.47`) when VRP is removed (`L5_ZeroVRP`), proving 100% of the alpha is genuine Volatility Risk Premium.
  - Because post-ETF 2025–2026 BTC/ETH VRP compressed sharply, **zero live capital** is risked until `ic7_crypto_shadow.py` validates `>= 12` non-overlapping live Delta Exchange India weekly settlements (`real_to_model_slip_ratio <= 1.5x` and live `ATM IV / DVOL` parity).

## Research & Shadow Files

- `backfill_crypto_5y.py` — 5.7-year zero-touch archive builder (Binance `BTCUSDT`/`ETHUSDT` 1h klines & 8h funding + Deribit hourly `DVOL`) into gitignored `data_backfill/`.
- `phase1_crypto_vol_diagnostic.py` — Phase 1 5.7-year Crypto VRP, Funding, and Delta Exchange India microstructure audit.
- `PREREGISTRATION_CRYPTO.md` — Locked Phase 2 pre-registration protocol (`K = 4` hypotheses + 2 null controls).
- `phase2_crypto_vol_shootout.py` — Phase 2 5.7-year zero-touch 6-lens shootout (`PHASE2_CRYPTO_VOL_REPORT.md`).
- `ic7_crypto_strategy.py` — Pure, zero-I/O, zero-broker Weekly Friday 22d/8d Iron Condor engine (`IC7_UNCOND` & `IC7_VRP_GATE`).
- `ic7_crypto_shadow.py` — Read-only live Delta India snapshot shadow scorer (`reports/ic7_shadow/`).
- `tests/test_ic7_crypto_shadow.py` — Deterministic unit test suite.

## Usage & Verification

```bash
# Run deterministic IC7 shadow unit tests & selftest
/home/ubuntu/.venvs/obq/bin/pytest -q tests/test_ic7_crypto_shadow.py
/home/ubuntu/.venvs/obq/bin/python ic7_crypto_shadow.py --selftest

# Replay live recorded Delta India snapshots in read-only SHADOW_ONLY mode
/home/ubuntu/.venvs/obq/bin/python ic7_crypto_shadow.py --score-snapshots
/home/ubuntu/.venvs/obq/bin/python ic7_crypto_shadow.py --report --brief
```
