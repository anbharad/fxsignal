# R01 + R04-F pre-registration — Economic momentum (Dahlquist & Hasseltoft) and fundamental model (De Zwart et al.)

Frozen 5 Dec 2026, before any R01/R04-F result was computed. Amendment 1.1 (same day, still before any result on real
data; triggered by the R00 review): labels aligned to the review (De Zwart = **R04-F**), R04-F reported first, items
marked [1.1] added. Universe approved by Anil: the project's six
currencies only — USD (home), EUR, GBP, JPY, CHF, AUD. No G10 expansion. No parameter is tuned after results.

## 0. Common data and returns

| Item | Rule |
|---|---|
| FX prices | Dukascopy d1 bid/ask 2004–2023 (branch `data-lab-fx`); mid = (bid+ask)/2; month-end = last trading day close |
| Quote | All as USD per foreign unit (USDJPY, USDCHF inverted) |
| Short rates | OECD MEI 3-month interbank (FRED mirror), monthly average — proxy for the paper's 1M CIP-implied rate |
| Forward | F_t = S_t · (1 + i_US/12) / (1 + i_c/12) (CIP, 1-month) |
| Excess return | R_c,t+1 = (S_t+1 − F_t) / F_t — long foreign currency vs USD, carry included |
| Macro | OECD MEI on FRED (`data-lab-macro`, catalog.json lists ids); latest vintage (revised) — limitation |
| Sample cut | Nothing after 2023-12 is stored or used; 2024–2026 holdout untouched |
| Development | 2010-01 … 2020-12 (sub-periods 2010–13, 2014–17, 2018–20) |
| Comparison | 2021-01 … 2023-12, reported once, no changes afterwards. [1.1] Not an independent holdout — this period already influenced earlier strategy selection |
| Pre-2010 | Warm-up only (lookbacks, vol windows); returns 2007–2009 shown as information, not judged |

## 1. R01 — Dahlquist & Hasseltoft (2015 working paper version, uploaded PDF)

| Element | Paper | R01 (6 currencies) |
|---|---|---|
| Cross-section | 20 currencies vs USD | 5 foreign currencies vs USD (EUR, GBP, JPY, CHF, AUD) |
| Variables | 8 | Same 8: short rate, yield spread (short − 10Y), 10Y rate, CPI, trade balance (X−M)/(X+M), IP, retail sales, inverse unemployment |
| Own-country trends | yes, ranked cross-sectionally | same; US macro not used (only US rate in CIP) |
| Measure 1 | changes over h = 1..60 months | same. Log changes: CPI, IP, retail, unemployment (sign flipped = inverse). Level changes: trade balance, spread, 10Y |
| Short-rate normalisation | Δr / EWMA(λ 0.94) vol of **daily** changes | Δr / rolling 36-month std of monthly changes (≥24 obs, floor 1 bp) — **deviation**: only monthly rates available |
| Measure 2 | NW t-stat of linear time trend; monthly vars h = 24..60; daily rates h = 1..60 | NW t-stat, h = 24..60 for **all 8** (rates monthly → deviation), NW lags = floor(h^(1/3)) |
| Lag | 3 months for non-rate variables; rates unlagged | same. Quarterly series: dated to last month of the quarter, then +3 months, forward-filled |
| Weights | w = κ·(rank − mean rank); $1 long / $1 short | same → with 5 currencies: ±2/3, ±1/3, 0 (ties averaged) |
| Sub-strategies | 799 | 8 × 97 = 776 (60 changes + 37 trends each) |
| Aggregation | inverse 3-year vol, sum to 1; then × 5% / past realised vol | same: 36-month windows, ≥24 obs required |
| Buckets | short 1–12, medium 13–36, long 37–60 | same (short bucket = changes only) |
| Primary strategy | combo | **R01 primary = combo** (all 776). Buckets and per-variable results are secondary/diagnostic |

## 2. R04-F — De Zwart, Markwat, Swinkels & van Dijk (2009) fundamental model (reported first)

| Element | Rule |
|---|---|
| Positions | Each of the 5 currencies vs USD, time-series signal, equal weight 1/5 |
| RID signal | sign[(i_c − π_c) − (i_US − π_US)], i = 3M rate of month t (= start of the investment month t+1, **not** lagged), π = CPI inflation over months t−18…t−6 (12-month change ending 6 months back) |
| GDP signal | sign[g_c − g_US], g = year-on-year real GDP growth of the latest quarter available 6 months back |
| Combined | (RID + GDP) / 2 ∈ {−1, 0, +1}; +1 = long foreign currency vs USD — **R04-F primary (equal weight)** |
| [1.1] Secondary | Same signal, each currency weighted by inverse 52-week daily spot vol (paper's original weighting), weights summing to 1 in absolute terms |
| [1.1] Components | RID-only and GDP-only reported as diagnostics |
| Rebalance | month-end |

## 3. Cost layers (both reported, never mixed)

| Layer | Spread cost | Financing |
|---|---|---|
| Gross | 0 | forward carry only |
| Institutional | 2.5 bp per unit traded (= 5 bp full spread, paper's lowest case) | none beyond forward |
| Retail (Capital.com CFD) | half of 2× median Dukascopy d1 close spread per pair + 0.2 pip slippage, per unit traded | 1.5% p.a. fee on gross exposure Σ|W| (admin fee over tom-next) |

Turnover = Σ_c |W_c,t − W_c,t−1| on final scaled weights.

## 4. Baselines and robustness

- Random-rank baseline (R01): every month, the currency labels of all signals are permuted together (same permutation
  for all 776 sub-strategies); full aggregation pipeline rerun; 1,000 draws.
- Random baseline (R04-F) [1.1]: each currency's signal series is circularly shifted by an independent random offset
  (≥ 12 months) — preserves exposure, sign mix and turnover exactly; 1,000 draws.
- Leave-one-currency-out (4 remaining) for both.
- Context benchmark: carry (rank on forward premium, same weighting) — not judged.

## 5. Pass rule (retail layer, development 2010–2020) — from R00 §6

| # | Criterion |
|---|---|
| 1 | Net Sharpe ≥ 0.40 |
| 2 | Positive in ≥ 2 of 3 sub-periods |
| 3 | Sharpe above the 95th percentile of the random baseline |
| 4 | Leave-one-currency-out Sharpe never < 0 |
| 5 | Max drawdown ≤ 3 × annualised vol |
| 6 | Holm-adjusted p < 0.05 across the frozen family {R04-F combined (equal weight), R01 combo}, p from a 12-month block bootstrap of Sharpe > 0. All other rows (buckets, variables, components, vol-weighted, carry) are diagnostics outside the family |

Institutional layer is reported for science (does the published effect survive in 6 currencies?), but only the retail
layer can pass. Comparison 2021–2023 is reported after the verdict; the holdout is only for one frozen candidate.

## 5b. Stress and reporting additions [1.1]

| Item | Rule |
|---|---|
| Cost stress | Retail layer rerun with fee 1.0% and 2.0% p.a., and spreads × 2 — reported, not judged |
| Rate proxy | 3M interbank ≠ 1M forward / tom-next; sensitivity: carry component removed (spot-only returns) reported |
| Drawdown | Absolute max drawdown at the 5% vol target reported alongside DD/vol |
| €1,500 feasibility | Only for a strategy that passes: minimum sizes, margin, EUR conversion, financing calendar — no extra leverage to rescue returns |

## 5c. Deferred, not part of this run [1.1]

- JFE/2019 version of D&H (2 indices: activity = IP, retail, inverse unemployment; inflation = CPI, PPI; 120
  sub-strategies; EWMA 0.94 on daily spot returns; 3-year equal-weight burn-in) — becomes R01b after I verify the 2019
  manuscript myself. Not run now, so it cannot be picked after seeing R01.
- Point-in-time macro vintages (OECD STES revisions, Eurostat PEEI, Dallas Fed, ALFRED): coverage matrix first; if
  coverage holds, R04-F/R01 rerun on vintages as a sensitivity, rules unchanged.
- Universe stays the six project currencies (Anil's decision) — no G10 expansion.

## 6. Known limitations (stated up front)

- 5 currencies is a very small cross-section (paper: 20). Rank portfolios have few distinct weights — expect weaker,
  noisier results even if the effect is real.
- Revised (not real-time) macro data; 3/6-month lags only partly cover revisions.
- Monthly 3M rates instead of daily 1M CIP-implied rates.
- 2010–2020 overlaps the paper's sample (to May 2014); 2015–2023 is post-publication.
