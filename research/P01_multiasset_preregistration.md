# P01 — Systematic multi-asset ETF portfolio for a EUR investor: pre-registration

Frozen 7 Dec 2026 before any price data for this track was downloaded or any strategy was run. Approved by Anil
(7 Dec 2026, "yeah please go ahead") as a new research track. Forex strategy work stays suspended; this is a different
question: **does a published systematic allocation rule beat simple buy-and-hold for a German long-horizon investor,
after costs and taxes?** If none does, the outcome is the plain buy-and-hold portfolio — that is a valid result.

## Investor and implementation assumptions

| Item | Assumption |
|---|---|
| Investor | German tax resident, EUR base, long horizon (10+ yrs), no church tax |
| Capital | €10,000 initial + €500/month (wealth scenario); strategy comparison uses time-weighted returns |
| Instruments | Accumulating UCITS ETFs/ETCs (backtest uses long-history US-listed proxies, see below) |
| Rebalancing | Month-end close; trades executed at that close |
| Leverage / shorting | None |

## Data (proxies, total return via dividend-adjusted closes)

| Sleeve | Proxy | Notes |
|---|---|---|
| US equity | SPY | |
| Developed ex-US equity | EFA | |
| Emerging equity | EEM | |
| Bonds (EUR-hedged) | IEF | Hedged return = IEF USD return − (i_USD − i_EUR)/12, 3M interbank (OECD MEI) |
| Gold | GLD | unhedged |
| Commodities | DBC | unhedged |
| Real estate | VNQ | unhedged |
| EUR cash | EA 3M interbank (OECD MEI) | monthly accrual |

- Unhedged sleeves converted to EUR with EURUSD month-end mid (Dukascopy).
- Source: Yahoo Finance adjusted close (fallback Stooq). Observations after 2023-12-31 are not stored (2024–2026 holdout).
- Proxy TERs are left as embedded (UCITS equivalents are mostly cheaper → slight conservative bias). Stated limitation.

## Portfolios

| ID | Rule | Source |
|---|---|---|
| B1 Global equity | 60% SPY, 30% EFA, 10% EEM, monthly rebalanced (≈ one ACWI ETF) | benchmark |
| B2 60/40 | 60% B1 mix + 40% hedged bonds, monthly rebalanced | benchmark (primary) |
| S1 GTAA-5 | SPY, EFA, IEF-hedged, VNQ, DBC at 20% each; a sleeve is held only if its USD total-return price > its 10-month SMA, else that 20% sits in EUR cash | Faber (2007) |
| S2 Dual momentum (GEM) | If 12-month USD total return of SPY > US cash: hold the better of SPY / EFA (12-month return); else hold hedged bonds | Antonacci (2014) |
| S3 Inverse-volatility | B1 mix, hedged bonds, gold: weights ∝ 1 / 12-month daily-return vol (in EUR), monthly | risk-parity style, no leverage |

Signals use data up to the month-end close only; trades at the same close (standard for monthly
research; one-day execution lag stated as a limitation).

## Costs and German tax (layered)

| Layer | Rule |
|---|---|
| Gross | no costs, no tax |
| Costs | 0.10% spread on every traded euro; €1 per order for rebalancing/switch orders; contributions via savings plan (no order fee, spread applies) |
| After tax | 26.375% (Abgeltungsteuer + Soli) on realised gains, average-cost basis per sleeve; Teilfreistellung 30% for equity and real-estate equity sleeves (SPY, EFA, EEM, VNQ), 0% for bonds, gold, commodities; Sparerpauschbetrag €1,000/yr; losses carried forward; tax settled each December from the portfolio. Vorabpauschale ignored (small, stated) |

## Periods

| Window | Months | Role |
|---|---|---|
| Development | 2007-03 … 2018-12 (first month all signals exist) | verdict |
| Sub-periods | 2007-03…2010-12, 2011…2014, 2015…2018 | consistency |
| Comparison | 2019 … 2023 | reported after verdict, not independent |
| Holdout | 2024 … 2026 | untouched |

## Metrics

CAGR, volatility, Sharpe (excess over EUR cash), max drawdown, worst 12 months, turnover, cost and tax drag; wealth
path for €10k + €500/mo; years to €100k in-sample (illustration, not a forecast).

## Decision rule (development period, after costs and tax, vs B2 60/40)

A candidate **adds value** if either:

- (A) Sharpe(S) − Sharpe(B2) > 0 with one-sided 12-month block-bootstrap p < 0.05, Holm-adjusted across S1–S3; or
- (B) max drawdown ≤ 0.60 × B2's max drawdown **and** CAGR shortfall vs B2 ≤ 1.0 pp **and** Sharpe(S) ≥ Sharpe(B2) in
  ≥ 2 of 3 sub-periods.

Otherwise the recommendation is the benchmark matching the investor's risk tolerance (B1 or B2). No parameter of
S1–S3 is changed after results; variants need a new pre-registration.

## Governance

PAPER first; no money is moved by this research. Any real-money step is Anil's own decision; this is research, not
financial advice.
