# TD01 — top-down 4h/2h → 15-min strategy with SMC (frozen 2026-12-23, before any TD01 result)

Requested by Anil 2026-12-23: analyse on 4h/2h, enter on 15 min, stop on 15 min, target on 4h, check SMC at the same time,
use SMA, support/resistance, Fibonacci, candle patterns and sentiment. Exploratory track; results reported in pips and €.

## Data
- Dukascopy H1 (bias features) and M15 bid/ask (entry/stop/target path), 15 pairs of USD/EUR/JPY/GBP/CHF/AUD.
- Dev 2014–2023 (model predictions walk-forward, yearly retrain). Check 2024-01-01..2026-12-16 once afterwards
  (semi-clean: other models have been tested on it).

## Step 1 — bias, every 2 hours (at each even-hour H1 close, UTC)
- Model: 4h LightGBM direction model from EDA08.
  - Feature set: "BASE+ALL NEW" if its dev AUC ≥ BASE's, otherwise BASE. That is decided by the EDA08 table only, not by TD01 results.
- LONG bias if all hold (SHORT mirrored):
  1. ML: p(up in 4h) ≥ 0.55.
  2. SMC on 4h: `h4_smc_trend` = +1 (last 4h break of structure was up).
  3. SMC premium/discount on 2h: `h2_premdisc` < 0.5 (price in the lower half of the 2h dealing range = discount).
- The bias is valid for 2 hours.

## Step 2 — 15-min entry trigger (inside the 2-hour bias window)
- LONG: the first M15 bar that closes above the most recent confirmed M15 swing high (fractal k = 2; a swing is known 2 bars after it formed). That is an M15 break of structure in the bias direction.
- Entry at the next M15 open, at the Capital.com-like ask (mid + half cost).
- No trigger within the window → no trade.

## Step 3 — stop on 15 min
- LONG: most recent confirmed M15 swing low − 0.5 pip.
- Skip if the stop distance is < 0.3 × H1 ATR or > 1.5 × H1 ATR.

## Step 4 — target from the 4h chart
- **Primary (A):** the most recent confirmed 4h swing high above entry (from `h4_smc_dist_swh_atr`). Skip if the reward/risk is < 1.5. The target is capped at 4R.
- Variants, reported:
  - B: fixed 2R target.
  - C: no target, exit at market 4 hours after entry (stop still active).
- Max hold 24 hours, then exit at market.
- Path is checked on M15 bars. If stop and target fall in the same bar, the stop counts. A gap through the stop fills at the bar open.
- One open position per pair.

## Costs
- Spread: max(1.8 pips, 1.5 × Dukascopy spread) round trip.
- +0.5 pip slippage on stop exits.
- 1.5% p.a. financing per night held.

## Evaluation (primary = A)
- R per trade, net pips (EURUSD-equivalent), win rate, trades/yr, t-stat, years positive.
- With and without COVID (15 Feb – 30 Jun 2020), the 2015 franc unpeg and 2022.
- Random baseline: same entry times and stop/target construction, random direction, 100 draws.
- €10,000 account at 1% and 3% risk, compounded; max drawdown.
- **Pass (dev):**
  - mean net R > 0 with t > 2;
  - beats the random p95;
  - ≥ 6/10 years positive;
  - still > 0 without COVID.
- If it passes dev, run the 2024–26 check once. Pass there (mean > 0) → it becomes a forward paper test like F01.
- No change of any threshold after seeing TD01 results.

## RESULT (2026-12-23) — dev 2014–2023: FAIL, so the 2024–26 check is not run (per the rules above)
- Bias features = BASE (EDA08 corrected: BASE+ALL NEW AUC 0.5322 < BASE 0.5324).
- About 2,045 bias windows/yr; trades: A 360/yr, B and C 451/yr.

| Variant | Gross R | Costs R | Net R | t | Years + | Median stop | €10k at 1% / 3% |
|---|---|---|---|---|---|---|---|
| A (4h swing target) | −0.045 | 0.307 | −0.352 | −11.6 | 0/10 | 13.0 pips | €0 / €0 |
| B (2R) | −0.046 | 0.299 | −0.345 | −15.9 | 0/10 | 13.5 pips | €0 / €0 |
| C (4h time exit) | −0.037 | 0.285 | −0.323 | −18.0 | 0/10 | 13.5 pips | €0 / €0 |

- Random direction, same times: A −0.40R, B −0.38R, C −0.37R.
- Gross ≈ 0. The 15-minute stop (~13 pips) makes the 2.3-pip cost about 0.3R per trade.
- Losses grow over the years (C: 2014 −0.21R → 2023 −0.47R).
