# Final controlled programme — pre-registration of R01b, R02, R06

Frozen 5 Dec 2026, before any R01b/R02/R06 code was run on data. Approved scope (Anil, 5 Dec): only these three. No
tuning, no extra variants. Universe: USD home + EUR, GBP, JPY, CHF, AUD. Common data, returns, cost layers, periods
and pass rule are those of `R01_preregistration.md` v1.1 unless stated here.

## Common

| Item | Rule |
|---|---|
| Returns | R_c,t+1 = (S_t+1 − F_t)/F_t, F via CIP with OECD 3M interbank (labelled proxy) |
| Development | 2010-01 … 2020-12; sub-periods 2010–13, 2014–17, 2018–20 |
| Comparison | 2021–2023, reported after the verdict, not independent |
| Holdout | 2024–2026 not downloaded, not touched |
| Cost layers | gross / institutional (2.5 bp per unit traded) / retail (measured spread + 0.2 pip, 1.5% p.a. fee on gross) — reported separately |
| Data caveat | Revised (latest-vintage) macro data: results are not evidence of point-in-time performance |

## R01b — Dahlquist & Hasseltoft, JFE 2020 two-index model (published replication)

| Element | Rule |
|---|---|
| Activity index growth | mean of available monthly log growths of IP, retail sales, inverse unemployment (−Δlog unemployment) |
| Inflation index growth | mean of available monthly log growths of CPI and PPI |
| Quarterly series | Level repeated across the quarter's months (growth booked in the quarter's last month) |
| Index | cumulative sum of index growth |
| Signal (sub-strategy) | I_{t−3} − I_{t−3−h}, h = 1…60, both indices → 120 sub-strategies (3-month information lag) |
| Weights | rank weights, $1 long / $1 short over the 5 foreign currencies |
| Sub-strategy combination | inverse ex-ante vol; vol = EWMA (λ = 0.94) of the sub-strategy's daily spot log returns, annualised; first 36 months of each sub-strategy equal-weighted (burn-in); weights normalised to sum to 1 |
| Aggregate scaling | none (not confirmed in JFE). Sharpe and retail Sharpe are invariant to constant leverage |
| Primary | **combo (all 120)**. Activity-only and inflation-only = diagnostics |
| PPI sources | US, CH: IMF IFS; EA: Eurostat sts_inppd_m (domestic industry, EA20); GB: IMF IFS (ends 2022-12); AU: OECD MEI quarterly (ends 2023-Q1); JP: IMF IFS to 2018-12 + BOJ CGPI ex-tax from 2020-01. Missing months → inflation index uses CPI growth alone (mean of available) |
| Other inputs | identical series to R01 (`reports/r01/macro_catalog.json`) |

## R02 — Menkhoff, Sarno, Schmeling & Schrimpf (2012) currency momentum

| Element | Rule |
|---|---|
| Formation f | cumulative excess return over the past f months, f ∈ {1, 3, 6, 9, 12} |
| Holding h | h ∈ {1, 3, 6, 9, 12}; overlapping cohorts (Jegadeesh–Titman): weights = average of the last h formation portfolios |
| Portfolio | rank 5 currencies; long the top one, short the bottom one ($1 / $1) — the 5-currency analogue of Menkhoff's P_high − P_low |
| Configurations | all 25 (f, h) are evaluated and all 25 enter the multiple-testing family; none is "selected" |
| Scaling | none |

## R06 — Basic currency value (Asness, Moskowitz & Pedersen 2013 definition)

| Element | Rule |
|---|---|
| Signal | value_c,t = −[ log S_t − log mean(S over months t−66 … t−54) ] − [ (log P_c,t−3 − log P_c,t−63) − (log P_US,t−3 − log P_US,t−63) ] — the negative of the ~5-year real appreciation of the foreign currency (S = USD per foreign unit, P = CPI, 3-month lag) |
| Weights | rank weights, $1 long / $1 short (cheapest currencies long) |
| Rebalance | month-end |
| Variants | none |

## Baselines (preserve exposure and turnover)

- R01b, R06: each currency's signal series (all R01b sub-strategies together) is circularly shifted by an independent random
  offset (≥ 12 months); full pipeline rerun; 1,000 draws.
- R02: same circular-shift method applied to each currency's excess-return series before forming signals; 1,000 draws
  per configuration (200 if runtime requires — stated in results).

## Pass rule (retail layer, development 2010–2020) — unchanged from R00 §6

| # | Criterion |
|---|---|
| 1 | Net Sharpe ≥ 0.40 |
| 2 | Positive in ≥ 2 of 3 sub-periods |
| 3 | Sharpe above random-baseline 95th percentile |
| 4 | Leave-one-currency-out Sharpe never < 0 |
| 5 | Max drawdown ≤ 3 × annualised vol (absolute DD reported) |
| 6 | Holm-adjusted p < 0.05 over the **27-hypothesis family** {R01b combo, R06, R02 × 25}; p = 12-month block bootstrap of Sharpe > 0 |

## Decision gate (Anil, 5 Dec 2026)

- None passes → suspend Forex strategy development; no v16/v17 or optimised variants; consolidated report.
- One passes → stop and request approval before point-in-time validation or the holdout.
- €1,500 untouched in every case.
