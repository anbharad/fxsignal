# Forex Research Programme — Consolidated Final Report

5 Dec 2026 · Repo `anbharad/fxsignal` · Universe USD, EUR, GBP, JPY, CHF, AUD · Account: Capital.com CFD, €1,500 (parked, PAPER)

## 1. Decision

**No tested strategy passed its pre-registered development criteria.** Per the decision gate agreed on 5 Dec 2026,
**active Forex strategy development is suspended.** No v16/v17 or optimised variants. The 2024–2026 holdout stays
untouched. The €1,500 stays parked. Infrastructure (signal app, data jobs, backtest engines) is retained.

## 2. Everything tested

| # | Hypothesis | Type | Data / period | Key result | Why rejected |
|---|---|---|---|---|---|
| 1 | v11.1 ICT/SMC (sweep → BOS → FVG) | Intraday technical | M5 2021–23 | 0 trades / 9,372 pair-days | Never fires (86% of sweeps never reach BOS) |
| 2 | v11.1 variants A–D | Intraday technical | M5 2021–23 | ≤ 6 trades in 3 years | Untestable |
| 3 | v12 C1 Asian breakout | Intraday technical | M5 2021–23 | −0.06R net, ~0 gross | No gross edge; costs 0.10–0.17R/trade |
| 4 | v12 C2 trend pullback | Intraday technical | M5 2021–23 | −0.08R net | Same |
| 5 | v12 C3 NY sweep | Intraday technical | M5 2021–23 | −0.16R net | Same |
| 6 | v13 2Y-rate-differential swing | Macro swing | H1 2013–23 | +0.08R (21–23), −0.10R (13–20) | Inside random distribution; USD/JPY = 144% of R |
| 7 | v14 diversified carry | Carry | 2013–23 | Sharpe 0.47 gross → 0.05 net | Fee eats the carry |
| 8 | v15 full macro plan (tier A) | Custom macro + entries | 2013–23 | 15 picks in 10 years | Untestable (~1.5 trades/yr) |
| 9 | v15.1 STRONG WATCH + swing E5 | Custom macro + swing | 2013–23 | +0.24R, PF 2.09, 75 trades | USD/JPY 83% of R; < 100 trades; threshold chosen post hoc |
| 10 | R04-F De Zwart (real rate + GDP) | Academic fundamental | Monthly 2010–23 | Sharpe 0.02 gross / −0.21 retail | 0/6 criteria; mostly a long-USD bet |
| 11 | R01 D&H 2015 WP (8 variables) | Academic economic momentum | Monthly 2010–23 | 0.05 gross / −0.29 retail | 0/6 criteria |
| 12 | R01b D&H JFE (2 indices, 120 subs) | Academic economic momentum | Monthly 2010–23 | **0.31 gross** / −0.11 retail | 1/6 criteria; below random p95; LOO negative |
| 13–37 | R02 Menkhoff momentum, 25 (f, h) configs | Academic price momentum | Monthly 2010–23 | Best retail −0.23; all 25 negative retail; gross −0.72…+0.08 | 0/6 criteria for every config |
| 38 | R06 currency value (5-yr real FX change) | Academic value | Monthly 2010–23 | **0.33 gross** / −0.03 retail | 1/6 criteria; not significant (Holm p 1.0) |

Final programme statistics: Holm family = 27 hypotheses (R01b, R06, R02 × 25); lowest raw p = 0.47 (R06). Nothing
close to significance even before correction.

## 3. The two "least bad" results — read carefully

| | R01b (JFE economic momentum) | R06 (value) |
|---|---|---|
| Gross Sharpe 2010–20 | 0.31 | 0.33 |
| Institutional (5 bp spread) | 0.29 | 0.32 |
| Retail (Capital.com) | −0.11 | −0.03 |
| Sub-periods positive (gross) | 2 of 3 | 3 of 3 |
| Random-baseline p95 (retail) | 0.04 | 0.03 |
| 2021–23 gross (not independent) | +0.54 | −0.69 |
| Retail at 1.0% fee | 0.03 | 0.09 |

- Gross ~0.3 is roughly what the literature implies for a 5-currency cross-section (the papers use 20+), but t ≈ 1.1 over
  11 years → indistinguishable from luck.
- Even at institutional cost both miss the 0.40 bar; at retail cost both are negative.
- R06 collapsed in 2021–23 (−0.69 gross): it went long the "cheap" yen (avg weight +0.65), which kept getting cheaper
  during Fed hikes vs BoJ yield control — JPY alone cost −7.2% p.a. (a classic value trap). In 2010–20 most of its
  gross return came from one currency (GBP, +2.1% p.a. of the ~2.8%).

## 4. Why nothing worked — the structural reasons

1. **Little predictive power even before costs.** 34 of 38 hypotheses had gross edge ≤ 0.1 Sharpe or ≈ 0R per trade.
2. **Retail cost structure.** Capital.com's 1.5% p.a. overnight fee on gross notional costs 0.3–0.4 Sharpe on any
   low-volatility, always-invested FX portfolio. Rank portfolios carry gross exposure 1–2× → 1.5–3% p.a. drag vs
   3–8% vol. Intraday: spread + slippage = 0.10–0.17R per trade versus ~0 gross.
3. **Thin universe.** 5 currencies vs USD gives rank strategies 3 distinct weight levels; single episodes (USD/JPY
   2018/2022, CHF 2021–23) dominate every result.
4. **Regime concentration.** Every positive pocket (v13, v15.1, R01 2021–23) is one monetary-divergence episode. Defining
   "trade only in divergence regimes" after seeing it would be hindsight; it was not tested and should not be.

## 5. Limitations (apply to all results)

- Macro inputs are latest-vintage (revised) OECD/IMF/BIS data with 3–6-month lags — not point-in-time.
- 3M interbank rates proxy the 1M forward / tom-next financing.
- JFE text of D&H not directly retrievable here; R01b built from the 2019 manuscript details supplied in review plus
  Zhang et al. (2024).
- Capital.com's financing calendar change (11 May 2026) and EUR-account conversion not modelled (would only add cost).
- PPI gaps: Japan 2019 (CPI-only inflation index), UK after 2022, Australia quarterly.

## 6. Controls that held throughout

Pre-registration before every test · no post-result tuning of failed specs · random baselines (direction / label /
circular-shift) · leave-one-currency-out · block-bootstrap p-values with Holm correction · gross / institutional / retail
layers kept separate · 2024–2026 holdout never downloaded · live app never modified for research, never places orders.

## 7. What is kept

- Signal app (Streamlit, Capital.com GET-only, data-quality engine) — PAPER only.
- Data jobs: Dukascopy M5/H1/D1 2004–2023, OECD MEI via DBnomics, PPI, policy rates, COT, VIX.
- Engines: `fxsignal/replay.py`, `candidates.py`, `swing.py`, `carry.py`, `macro_replay.py`,
  `research/lab/econmom.py`, `r01_run.py`, `rfinal_run.py` — reusable for other asset classes.

## 8. If the project is ever reopened (not authorised now)

Only with a structurally different input, decided before looking at Forex results again: a larger universe, a
funding-cheap instrument (exchange-traded FX futures instead of CFDs), or a different asset class where the existing
infrastructure applies. Any such step needs a new pre-registration and Anil's approval.

## Sources (pre-registrations and results in repo)

`research/R00_research_lab_feasibility.md`, `R01_preregistration.md` (v1.1), `R01_audit.md`,
`R_final_preregistration.md`; `reports/phase0a*`, `v12`, `v13`, `v14`, `v15`, `r01/r01_result.json`,
`rfinal/rfinal_result.json`.
