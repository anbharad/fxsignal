# H02 — one-shot holdout test of the EDA04 4h model (frozen 2026-12-21, before loading any 2024–2026 data)

Approved by Anil 2026-12-21 ("Yes" to running the 2024–2026 holdout for the 4h model).
Note: the 6-pair 2024–2026 data were used once before for H01 (a different, rule-based strategy). The EDA03/EDA04
model, features and parameters were designed on 2010–2023 only.

## Data
- Dukascopy H1 bid/ask, 15 pairs of USD/EUR/JPY/GBP/CHF/AUD, 2024-01-01 to 2026-12-16 (bar close < 2026-12-17).
- 6 pairs from branch data-h1-holdout; 9 pairs downloaded by workflow h1_x_holdout_download.yml (same tool, same settings).
- Fund drivers 2024–2026 from data-fund-h1 (only used for currency-strength residual features).

## Model (frozen)
- Features: the EDA03 pruned list (research/results/eda03/features_dropped.csv) **minus cs_F_y2rel, cs_F_v10_POS,
  cs_F_v10_CB**, plus pair_id. The excluded macro inputs (2Y yields, v10-R factors) are not available point-in-time
  after 2023. Dev check 2014–2023 (yearly retrain, 4h): AUC 0.5324 without vs 0.5325 with.
- LightGBM binary, params identical to eda03_model.py / eda04_lgbm_monthly.py.
- Target: sign of the 4h forward mid log return; grid = every 4th bar per pair.
- Retraining: monthly, expanding window from 2010-03-01, training rows with bar time < month start − 5h.
  Predictions run 2023-01 to 2026-12; 2023 is used only for the 2024 confidence threshold.

## Trading rule (frozen)
- Signal = sign(p − 0.5). Confidence = |p − 0.5|.
- Trade only if confidence ≥ the (1 − top) quantile of the previous calendar year's predictions (2024 ← 2023, 2025 ← 2024, 2026 ← 2025).
- Market entry at bar close t (long pays ask, short sells bid), exit at bar close t+4 (long sells bid, short buys ask).

## Hypotheses and pass criteria (decided now)
- **Primary:** top 2%, ECN raw spread + 0.7 bp round-trip commission.
  PASS if mean net bp/trade > 0 with one-sided t > 1.65 (p < 0.05) AND ≥ 2 of 3 years with positive mean.
- Secondary (reported, no pass/fail): top 1% same costs; top 1%/2% raw ECN without commission; Capital.com-like
  cost (max(1.8 pips, 1.5× spread), plus 1.5% p.a. financing per night over 22:00 UTC); AUC and hit rate.
- Dev reference 2015–2023, top 2%:
  - monthly full model: +1.22 bp raw ECN (t 2.49), +0.52 after commission (t 1.06);
  - yearly no-macro model: +0.75 raw (t 1.67), +0.05 after commission (t 0.12).
  The dev evidence is already weak and unstable across retrain schedules.

## Rules
- Run once. No feature, parameter, threshold or cost change after seeing holdout results.
- If FAIL: the 4h-model line is closed; no re-tuning on the holdout.

## RESULT (run once, 2026-12-21) — PRIMARY: FAIL
- AUC 2024–2026: 0.5248 (dev 0.5324), hit (all bars) 51.9%.
- Primary, top 2%, ECN + 0.7 bp commission: 1,344 trades, hit 44.0%, −1.95 bp/trade, t −2.92, 0/3 years positive.
- Top 2% raw ECN: −1.25 bp (t −1.87). Capital.com-like: −3.83 bp (t −5.61).
- Top 1%: raw ECN −0.20 bp (t −0.17); 2025 positive, 2024 and 2026 negative.
- Execution note: the trade-simulation subprocess's 2015–2023 summary table crashed on empty years (no effect on
  holdout numbers). The runner was patched to skip it and re-evaluate from the saved one-shot predictions; no model or
  rule was changed.
- Per the pre-registration the 4h-model line is closed.
