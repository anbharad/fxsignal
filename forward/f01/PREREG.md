# F01 — forward paper test of the 4h expected-bp rule (frozen 2026-12-21, before any bar it will be judged on)

Approved by Anil 2026-12-21 ("let's test in unseen data"). **Paper only: no orders, no broker connection, €1,500 stays parked.**

## Frozen rule
- Data: Dukascopy H1 bid/ask, 15 pairs of USD/EUR/JPY/GBP/CHF/AUD. Features from `forward/f01/lib/eda02_panel.py` + `eda03_pairs.py`
  (leak-tested in EDA02/EDA03), list = EDA03 pruned list minus `cs_F_*` macro inputs (`static/features_dropped.csv`).
- Model: LightGBM binary (params in `f01.py`), label = sign of the 4h forward mid return, trained on every 4th bar per pair.
  - `model_2026-12`: all labels known by 2026-12-16 23:00 UTC (trained and committed 2026-12-21).
  - Then one model per month M, trained on labels known by M-start − 5h, created by the daily job on its first run in M.
    The job refuses to use a model whose training data overlaps its use period.
- Expected move: `exp_bp = (2p − 1) × c × ATR14_bp`, c = median(|4h return| / ATR) over the model's training rows (0.702).
- Cost (Capital.com-like): `max(1.8 pips, 1.5 × Dukascopy spread)` at the signal bar, plus 1.5% p.a. financing per 22:00 UTC crossed.
- **Enter if |exp_bp| > cost + 2 bp**, direction = sign(exp_bp); market at the bar close; exit at the close 4 bars later.
  One open position per pair; signals while a position is open are ignored.
- P&L per trade in bp of notional = side × 4h mid return − cost − financing. € shown at €10k notional per trade (illustration).
- Forward period starts **2026-12-22 00:00 UTC**. Bars before that are never scored.

## Variants (reported, not decisive)
- S1: cost + 1 bp margin.
- S2: ECN cost = spread + 0.7 bp commission, margin 2.
- S3: primary with bias-centred p (p − median p of the previous 30 days + 0.5).

## Dev reference (2014–2023, yearly retrain, same features)
- Primary: about 186 trades/yr, +2.57 bp/trade, sd 59 bp, t 1.88, 9/10 years positive.
- Firing depends on volatility: 2017–19 and 2021 had 8–75 trades/yr; 2024–26 is estimated at 50–110/yr.

## Decision rules (primary variant, closed trades)
- **Kill:** at ≥ 100 trades, t < −1.65 → stop the test, rule rejected.
- **Pass:** at ≥ 250 trades, mean > 0 and t > 1.65 → eligible for a small real-money pilot (Anil decides; never automatic).
- Otherwise continue. Monthly status in branch `f01-journal` (`STATUS.md`).
- Honest power note: if the true edge equals dev (+2.6 bp, sd ~59 bp), the expected t at 250 trades is ≈ 0.7.
  Reaching t > 1.65 would typically need ~1,400 trades, i.e. several years at current firing rates.
  This test is much better at killing a bad rule than at proving a good one.

## H03 — semi-clean check on 2024-01-01..2026-12-16 (decided before computing)
- Use the H02 one-shot monthly predictions (same features and model family, monthly retrain) on the 4-bar grid.
- Apply the primary rule with the same cost model.
- Report trades, mean, t and years positive, and the same for S1/S2.
- Informative only, because the 4h classifier's poor 2024–26 performance is already known. No change to the frozen rule is allowed based on it.
