# B01 pre-registration — Carry + Value + Momentum blend, futures-cost layer (17 Dec 2026)

Frozen before any B01 code was run on data. Question: **does a diversified FX factor blend become viable once the
account is large enough to use futures instead of retail CFDs?** One primary hypothesis (the blend). Components are
diagnostics only. No tuning, no variants added after results.

Honesty note: carry (v14), value (R06) and momentum (R02) were each tested before, so their stand-alone results are
known. The blend is not a fresh look at the data. Mitigation: every component uses a textbook definition fixed here,
and weights are equal — nothing is chosen from earlier results.

## Data, returns, periods (as R_final_preregistration.md)

| Item | Rule |
|---|---|
| Universe | USD home + EUR, GBP, JPY, CHF, AUD (monthly research universe) |
| FX data | Dukascopy D1 bid/ask 2004–2023 (`data-lab-fx`) |
| Macro | OECD MEI catalog identical to `reports/r01/macro_catalog.json` (`data-lab-macro`, JPY CPI spliced with BIS) |
| Returns | Excess returns via CIP with OECD 3M interbank (proxy for forwards) |
| Rebalance | Month-end |
| Development (decision) | 2010-01 … 2020-12; sub-periods 2010–13, 2014–17, 2018–20 |
| Comparison | 2021–2023, reported after the verdict, not independent |
| Holdout | 2024–2026 not downloaded |

## Components (each: rank weights, $1 long / $1 short over the 5 currencies)

| Component | Signal at month-end t |
|---|---|
| Carry | 3M rate (foreign) − 3M rate (US), month t |
| Value | R06 definition exactly (negative ~5-year real appreciation, CPI 3-month lag) |
| Momentum | 12-1 momentum: sum of log excess returns over months t−11 … t−1 (latest month skipped) |

**Blend (primary):** W = mean of the available component weight vectors (equal weight, 1/3 each).

## Cost layers

| Layer | Rule |
|---|---|
| Gross | none |
| Futures (decision layer) | 1.5 bp per side per unit traded + quarterly roll: 2 × 1.5 bp × gross exposure, 4 times a year |
| Retail CFD (info) | measured Dukascopy half spread + 0.2 pip per unit traded + 1.5% p.a. on gross exposure |

## Baseline

Each currency's three signal series are circularly shifted by one independent random offset per currency (≥ 12
months; same offset for all three signals of that currency); full pipeline rerun; 1,000 draws. Statistic: dev Sharpe
on the futures layer.

## Pass rule (futures layer, development 2010–2020) — R00 §6 criteria

| # | Criterion |
|---|---|
| 1 | Sharpe ≥ 0.40 |
| 2 | Positive in ≥ 2 of 3 sub-periods |
| 3 | Sharpe above random-baseline 95th percentile |
| 4 | Leave-one-currency-out Sharpe never < 0 |
| 5 | Max drawdown ≤ 3 × annualised vol |
| 6 | 12-month block bootstrap p (Sharpe > 0) < 0.05. Holm over the 28-hypothesis FX family (27 earlier + B01) reported for information |

## Capital diagnostic (reported, not a criterion)

Blend scaled to 10% annual volatility (trailing 36-month realised vol of the gross blend, min 24 months); positions
converted to CME micro FX futures (EUR 12,500 · GBP 6,250 · JPY 1,250,000 · CHF 12,500 · AUD 10,000 notional),
rounded to whole contracts, for EUR account sizes €15k, €25k, €50k, €100k. Reported: Sharpe and return after rounding
(futures layer) and the average share of target exposure actually held.

## Decision

- Pass → stop; Anil approves before any further step (point-in-time data, paper trading, holdout). €1,500 untouched.
- Fail → FX strategy development stays suspended; no blend variants.
