# EDA02 — Systematic feature screen for FX direction (protocol)

Written 21 Dec 2026 before any EDA02 feature was computed. Exploratory (rulebook parked), but the method is fixed here.
Question (Anil): "we are missing something — some feature that helps; do a thorough EDA on the data."

## Unit and targets
- 6 currencies USD, EUR, GBP, JPY, CHF, AUD. Log value in USD from Dukascopy H1 mid closes (EURUSD, GBPUSD, USDJPY⁻¹,
  USDCHF⁻¹, AUD = EURUSD/EURAUD, USD = 0). **Strength** S_c = value − mean of the six (cross-sectionally demeaned).
- Hours where all five source pairs have a bar; bar close = Dukascopy open time + 1h.
- Direction targets: y_h = S_c(t+h) − S_c(t), h ∈ {1, 4, 24, 120} bars. Size target: |y_h|.

## Features (point-in-time at bar close t; only data ≤ t)
| Family | Content |
|---|---|
| P momentum/reversal | ΔS over k ∈ {1,2,4,…,512} bars, raw and vol-scaled |
| X cross-section | rank among the 6 of ΔS over 4/24/120/512; 24h change of the 24h rank |
| V volatility/shape | realised vol 8/32/128/512, vol ratio, vol-of-vol, range position 24/120/512, distance to EMA 24/120/512, skew 128, lag-1 autocorr 128, largest hourly move in 24h |
| T time | hour and weekday dummies, month-end / month-start, Friday late, Monday open |
| M microstructure | spread z and tick-volume z (pairs containing the currency), gap over a market break |
| D drivers | 1/4/24/120-bar log change of 15 Dukascopy drivers (bond futures, equity indices, VIX, gold, oil, copper, DXY) |
| R mispricing (new) | Cumulative residual of the currency vs a rolling regression on its drivers (betas from the prior 1,000 hours, refit daily), over 4/24/120 bars |
| F macro (daily) | own 2Y yield vs the six (level, 5/20-day change; 2-business-day lag), v10-R factors CB/2Y/INF/RSK/POS (known from 07:00 UTC) |
| L calendar/positioning | only if Anil re-supplies the Forex Factory CSV and CFTC files |

## Statistics (direction)
- Samples every h bars (non-overlapping). Spearman correlation feature vs y_h **per currency per year**.
- Year-level mean IC (over currencies) → t-test over the DEV years (n = 8, conservative); also currency-year t.
- Sign stability: share of DEV years with the same sign as the mean.
- Quintile table (within currency-year buckets, descriptive): mean y_h for Q1…Q5 in bp, Q5−Q1, monotonicity.
- Benjamini–Hochberg FDR at q = 0.10 over all feature × horizon tests.
- Economic bar: |IC| ≥ break-even IC (EDA01: 0.12 / 0.06 / 0.024 / 0.011 at 1h/4h/24h/120h) **or** |Q5−Q1| above a
  2.5 bp round-trip cost per trade.
- **Survivor** = FDR q < 0.10 AND sign stable in ≥ 75% of DEV years AND meets the economic bar.
- Regime splits for the top features: own volatility above/below its trailing median; VIX 24h change up/down.

## Combined model
LightGBM regression of y_h (h = 4, 24, 120) on all features + currency dummies; walk-forward, retrained yearly on earlier
years with an h-bar purge, OOS 2014–2020; OOS IC per year; permutation importance by family; strongest-minus-weakest
predicted currency, bp per trade vs cost.

## Periods
DEV (screen and select) 2013–2020; confirmation 2021–2023 once, for survivors and the combined model only;
2024–2026 not loaded.

## Size (secondary)
Same IC screen with |y_h| as target (volatility forecasting for sizing / no-trade windows).
