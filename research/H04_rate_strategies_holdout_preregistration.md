# H04 — one-shot 2024–2026 holdout test of the rate-differential strategies v13 and v14 (frozen 2026-12-23)

Approved by Anil 2026-12-23 ("ok do that"). Written before any 2024–2026 yield data is downloaded or any result seen.
The 2024–2026 FX prices were used before (H01 technical rules, H02 4h ML), but **never with yields or for v13/v14**.

## What is tested (code unchanged)
- **v13 rate-differential swing** (`fxsignal/swing.py`, `research/v13_rate_swing_preregistration.md`):
  - Direction from the 20-day change in 2Y yields (±5/±15 bp bands, pair score ≥ ±2); timing from D1 close vs EMA20.
  - Stop 1.5 × ATR(D1); exit on signal loss or 20 trading days; max 3 open; 7 pairs.
  - Spread, slippage and overnight financing as frozen.
- **v14 diversified carry** (`fxsignal/carry.py`, `research/v14_carry_preregistration.md`):
  - 6 currencies ranked monthly by 2Y yield; long top 2, short bottom 2; hold one month; Capital.com fee 1.5% p.a. per leg.

## Data
- 2Y yields 2023-06-01 .. 2026-12-16 from the same official sources with the same code (`tools/yields_history.py`, US Treasury, ECB, BoE, MoF, SNB, RBA), new branch `data-macro-holdout`.
- Prices: Dukascopy M15 bid/ask (branch `data-m15`) in the engine's M5 column format.
  - The engine only needs bid/ask open/high/low per bar; the v13 data check showed H1 and M5 give identical trades.
  - 2023 data is used only as warm-up (20-day yield change, EMA20, ATR).
- Test window: signals/trades from 2024-01-01; last exit by 2026-12-16.

## Pass criteria (decided now)
- **v13 CONFIRMED** if:
  - expectancy after costs > 0;
  - above the 95th percentile of the matched random-direction baseline (500 draws, as in the v13 audit);
  - ≥ 2 of 3 years positive;
  - still > 0 without USD/JPY.
- **v14 CONFIRMED** if:
  - net Sharpe ≥ 0.5;
  - above the 95th percentile of the random-basket baseline (1,000 draws);
  - ≥ 2 of 3 years positive.
- Report both in R / % and in € for a €10k account (v13 at 1% and 3% risk).
- One run. No parameter, pair-list or cost changes after seeing results.

## Addendum (2026-12-23, after the yield download, BEFORE any H04 run)
Yield coverage from the official sources:
- USD, EUR, AUD: to 2026-12-16.
- GBP, JPY: to 2026-11-30.
- **CHF (SNB): to 2025-07-31 only.**
- (The branch was named `data-macro-holdout-holdout` by a typo in the workflow.)

The engines use the last available observation without an age check, so stale CHF data would be reused for 16 months.
**Fixed rule:** a currency whose latest yield (as of the engine's D−2 cutoff) is more than 10 business days old counts as unavailable.
- v13: pairs with an unavailable currency get no signal (open positions are managed as usual).
- v14: as coded, a month is skipped unless all 6 yields are available. The **primary v14 test therefore covers Jan 2024 – Jul 2025.**
  - Secondary (reported, not decisive): last CHF level carried forward to 2026-12.
