# ML02 pre-registration — ML on v10 currency-strength factors, pair direction (17 Dec 2026)

Frozen before any ML02 code was run on data. Anil's request (17 Dec): drop the v10/v11 gates; keep only the
currency-strength part (macro factors per currency → compare two currencies, e.g. USD vs EUR) and let ML models learn
the weighting instead of fixed weights. v10-R (5 Dec) tested the fixed-weight versions: no predictive value. ML02 asks
whether learned, non-linear weighting changes that.

## Data and timing

| Item | Rule |
|---|---|
| Currencies | USD, EUR, GBP, JPY, CHF, AUD → 15 pairs |
| Factors | `reports/v10r/factors.parquet`: CB, 2Y, INF, RSK, POS (−2…+2), live scoring code on v15 point-in-time inputs, daily 2013-11 … 2023-12 |
| Price strength | v10-R definition: s1, s5, s20 from Dukascopy D1 closes of d−1, cross-sectionally demeaned, ÷ trailing 252-day pooled RMS, clipped ±2 (kept as three separate features) |
| Prediction time | 07:00 UTC on day d (all inputs dated before) |
| Prices | Dukascopy H1 (`data-h1`): currency value vs USD at 07:00 UTC from the H1 bar open (AUD = EURUSD / EURAUD) |
| Label | 1 if the pair's log return 07:00 d → 07:00 d+5 trading days > 0, else 0 |
| Holdout | 2024–2026 not downloaded |

## Features (pair base b vs quote q; all are b − q differences unless stated)

dCB, d2Y, dINF, dRSK, dPOS, dS1, dS5, dS20, plus VIX regime one-hot (RISK-ON, RISK-OFF; NEUTRAL = base). No
currency or pair identity features. Training uses both orientations (b,q) and (q,b) with negated features and flipped
label; prediction p = [p(b,q) + 1 − p(q,b)] / 2.

## Models (fixed in advance, no tuning)

| Model | Spec |
|---|---|
| L0 fixed-weight baseline | v10-R M02 hybrid score difference; signal = sign(score_b − score_q) when ≠ 0 |
| ML-A logistic | StandardScaler + LogisticRegression(C = 1.0) |
| ML-B LightGBM | 200 trees, learning rate 0.05, max_depth 3, num_leaves 7, min_child_samples 200, subsample 0.8 (freq 1), colsample 0.8, seed 42 |

## Walk-forward

Expanding window; retrain every January on all data from 2013-11 up to the end of the previous year, minus the last
10 trading days (purge for the 5-day label). Out-of-sample test years: **development 2016–2020** (sub-periods 2016–17,
2018–19, 2020); comparison 2021–2023 (also walk-forward, reported after the verdict).

## Trading rule and portfolio

- Signal per pair-day: +1 if p ≥ 0.55, −1 if p ≤ 0.45, else 0 (L0: sign of score difference).
- Hold 5 trading days; five overlapping daily cohorts, each 1/5 of capital; within a cohort each pair gets 1/15.
- Daily P&L 07:00 → 07:00.

## Cost layers

| Layer | Rule |
|---|---|
| Gross | none |
| Futures (info) | 1.5 bp per side per USD leg (crosses = 2 legs) |
| CFD (decision) | half spread at 07:00 from H1 bid/ask (direct pair if in `data-h1`, else sum of the two USD legs) + 0.2 bp slippage per side + 1.5% p.a. financing on open notional per calendar day |

## Pass criteria (per ML model, development OOS 2016–2020, CFD layer) — all needed

1. Net Sharpe ≥ 0.40
2. Positive in ≥ 2 of 3 sub-periods
3. Sharpe above the 95th percentile of 1,000 circular shifts of each pair's signal series (≥ 60 days)
4. Leave-one-currency-out (drop all pairs with that currency) Sharpe never < 0
5. Max drawdown ≤ 3 × annual volatility
6. Holm-adjusted (2 ML models) block-bootstrap p (20-day blocks) < 0.05
7. Net Sharpe above L0 (ML must beat fixed weights)

Diagnostics (not criteria): OOS accuracy and AUC on all pair-days; LightGBM feature importance; volatility control —
same pipeline with label "|5-day pair return| above its trailing-year median" (should give AUC > 0.5 if the pipeline
learns at all).

## Decision

Pass → stop; Anil approves before any paper trading / IBridgePy work / holdout. Fail → no variants. €1,500 untouched.
