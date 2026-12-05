# Currency Intelligence v10-R — prediction-evaluation pre-registration

Frozen 5 Dec 2026, before any v10-R score was computed. Scope approved by Anil (5 Dec): four predefined scoring models,
no weight optimisation, no automatic variants. This is a research module, not a trading strategy; nothing here
authorises trades. Frozen engines (v11.1–v15, R-series) are not modified.

## Data and timing

| Item | Rule |
|---|---|
| Days | Every trading day 2013-11-01 … 2023-12-29 (2024–2026 holdout untouched) |
| Development | 2013-11 … 2020-12 (sub-periods 2013-11–2015, 2016–2018, 2019–2020) |
| Comparison | 2021–2023 (not independent; reported after verdict) |
| Macro factors | Live scoring code `macro.score_currency(replay=True)` on the v15 point-in-time inputs (`MacroHistory`): CB, 2Y, INF, RSK, POS, each −2…+2 |
| Growth (GRO) | No PMI history → omitted from all models; remaining weights renormalised (declared limitation, not silent) |
| Blocking | A currency whose macro score is blocked on a day (missing factor) is excluded from **all** models that day — identical observations across models. Never replaced by a neutral score |
| Price strength | Currency value in USD from Dukascopy d1 closes (EUR, GBP, AUD direct; JPY, CHF inverted; USD = 0). RS_k = log change over k ∈ {1, 5, 20} days to close of d−1, cross-sectionally demeaned over the six; s_k = clip(RS_k / σ_k, −2, 2), σ_k = trailing 252-day pooled std of RS_k. Block = 0.15·s1 + 0.35·s5 + 0.50·s20 |
| Prediction time | 07:00 UTC on day d (after the 06:45 Berlin plan; all inputs dated before) |
| Forward returns | Currency log return vs USD from M5 mid at 07:00 UTC day d to: 11:00 UTC day d (4h), 07:00 UTC day d+1, d+5, d+20 trading days |

## Models (fixed weights; GRO weight then removed and the rest renormalised)

| Factor | M01 Original | M02 Hybrid | M03 Price-only | M04 Equal |
|---|---|---|---|---|
| CB | 25% | 10% | — | 1/7 |
| 2Y | 25% | 15% | — | 1/7 |
| INF | 15% | 10% | — | 1/7 |
| GRO | 15% | 15% | — | 1/7 |
| Price strength | — | 35% | 100% | 1/7 |
| RSK | 10% | 5% | — | 1/7 |
| POS (COT) | 10% | 10% | — | 1/7 |

## Metrics

- **Primary:** daily cross-sectional Spearman rank IC between combined score and forward 5-day currency return; mean IC
  over development days. Inference: one-sided block bootstrap (block = 20 days) of the mean daily IC (handles overlap).
- Secondary horizons 4h, 1d, 20d (block = max(10, 2×horizon)); reported, not judged.
- Strongest-minus-weakest: long strongest / short weakest currency (USD legs), non-overlapping 5-day rebalancing;
  directional accuracy; gross, institutional (2.5 bp per unit traded) and retail (measured spread + 0.2 pip, 1.5% p.a. fee
  on gross) annualised return and Sharpe.
- Diagnostics: IC by currency (time-series correlation of score with forward return), by VIX regime, coverage.

## Hypothesis family (Holm, 6 tests, development period, 5-day horizon)

| # | Hypothesis |
|---|---|
| H1–H4 | Mean IC > 0 for M01, M02, M03, M04 |
| H5 | IC(M02) − IC(M01) > 0 — does adding price strength improve the original macro score? |
| H6 | IC(M02) − IC(M03) > 0 — does macro add to price strength? |

## "Measurable predictive value" (per model)

1. Holm-adjusted p < 0.05 for its 5-day IC (H1–H4).
2. Mean IC > 0 in ≥ 2 of 3 development sub-periods.
3. Strongest-minus-weakest 5-day portfolio: retail net return > 0 over development.

"New weightage adds value" requires M02 to meet 1–3 **and** H5 Holm p < 0.05.

## Consequences

- If no model shows predictive value: the dashboard is still built as an information tool, but rankings carry an
  "unvalidated — not predictive in 2013–2020 tests" label; no trade suggestions.
- If one does: report and request approval before any paper-trading use. €1,500 stays parked. No variants.
