# Research Lab R00 — Literature review, data feasibility, R01 specification, missing-data assessment

5 Dec 2026. Status: **review only — no replication has been run.** Approval requested before R01.
Governance: v11.1 / v12 / v13 / v14 / v15 stay frozen as benchmarks; live app untouched; PAPER mode; €1,500 parked;
2024–2026 holdout untouched until a final candidate is frozen. Every claim below that is not verified against the
full paper is marked *(to verify)*.

---

## 1. Why a redesign

Five pre-registered tests (v11.1 ICT intraday, v12 intraday setups, v13 rate momentum, v14 carry, v15 full macro plan)
found no robust net edge for a retail CFD account. Recurring causes: (a) intraday chart patterns ≈ no edge before
costs; (b) real but small macro edges eaten by spread + overnight fees; (c) too few trades / one-pair concentration
(USD/JPY 2018 and 2022). The academic literature studies exactly the families that showed signs of life: **macro
fundamentals, momentum, carry and value, held for weeks to months across many currencies.**

---

## 2. Literature review (13 + contradictory evidence)

| # | Paper | Core finding | Data needed | Reproducibility | G10 / retail relevance |
|---|---|---|---|---|---|
| 1 | De Zwart et al. (2009) — fundamental + technical info, EM currencies | Combining fundamental and technical signals adds economic value in emerging currencies *(to verify details)* | EM spot/forward, macro | Adapted at best (EM data; not on Capital.com for many EM pairs) | Low: EM-focused |
| 2 | **Dahlquist & Hasseltoft (2020, JFE)** — Economic momentum | Long strong / short weak economic-trend currencies: Sharpe **0.70**, 1976–2017; alpha vs carry/momentum/value; subsumes carry alpha | IP, retail sales, unemployment, CPI, PPI (monthly), spot + forwards | **Approximately reproducible** (vintages missing) | **High** — monthly, G10, low turnover |
| 3 | **Menkhoff, Sarno, Schmeling, Schrimpf (2012, JFE)** — Currency momentum | Winner–loser spread up to ~10% p.a.; 48 currencies 1976–2010; partly explained by transaction costs; strong limits to arbitrage | Spot + forwards (excess returns) | **Approximately reproducible** (forwards → CIP from short rates) | Medium: weaker in developed currencies *(to verify magnitude)* |
| 4 | Out-of-sample EM predictability: fundamentals vs technical (2019) *(authors to verify)* | Compares fundamental vs technical forecasts in EM | EM macro + prices | Not reproducible until paper identified | Low |
| 5 | Burnside, Eichenbaum, Rebelo (2011) — Carry & momentum survey | Survey of carry and momentum payoffs and explanations (crash risk, peso problems) | Spot + forwards | Benchmark/background | Medium |
| 6 | Neely & Weller (2011) — Technical analysis in FX (survey) | Technical-rule profits were large in the 1970s–80s and **declined** afterwards *(to verify wording)* | — | Background | Explains our v11/v12 results |
| 7 | Hsu, Taylor, Wang (2016) — Is technical trading still beating FX? | Data-snooping-robust tests: technical profitability declined in developed currencies *(to verify)* | Daily spot | Background / contradictory | Explains our v11/v12 results |
| 8 | Molodtsova & Papell (2009) — Taylor-rule fundamentals | Out-of-sample 1-month predictability with Taylor-rule fundamentals, 1973–2006 *(to verify)* | Inflation, output gap, policy rates, real-time data | Approximately (real-time output gaps hard) | Medium; contested (see contradictory) |
| 9 | Evans & Lyons (2007) — Fundamentals and order flow | Customer order flow carries information about fundamentals | **Proprietary** bank order flow | **Not reproducible** | — |
| 10 | **Menkhoff et al. (2017, RFS)** — Currency value | RER predicts cross-section of excess returns; adjusting RER for productivity, export quality, net foreign assets, output gaps strengthens it; distinct from carry/momentum | CPI, RER, productivity, NFA, export quality, output gap | Adapted (export-quality data hard) | Medium–high (slow signal, low turnover) |
| 11 | **Filippou, Maurer, Pezzo, Taylor (2024, JFE)** — Transaction costs | Costs are **first-order**: bid–ask costs small, but price-impact costs make many popular strategies unprofitable at size; cost-aware optimisation helps | Costs, volumes | Method transferable | High — our main problem is costs |
| 12 | Della Corte & Riddiough (2026, Annual Review of Financial Economics) — Currency speculation | Survey: profitable strategies linked to prices, volumes and fundamentals, starting from carry | — | Map of the field | High as a guide |
| 13 | Panopoulou & Souropanis (2019) — Technical indicators in FX forecasting *(to verify findings)* | Technical indicators as predictors in forecast combinations | Prices | Approximately | Low–medium |
| C1 | Meese & Rogoff (1983) | Random walk hard to beat out of sample | — | Background | Sets the bar |
| C2 | Rogoff & Stavrakeva (2008) — critique of short-horizon forecasting evidence *(to verify)* | Taylor-rule/fundamental predictability fragile to sample and test choice | — | Contradictory | Caution for R05 |

Common thread: published edges are **cross-sectional portfolio** strategies (rank 10–48 currencies, rebalance monthly),
gross Sharpe ≈ 0.5–1.0 historically, **lower after 2008 and after costs.** None are intraday.

---

## 3. Feasibility matrix

| Item | R01 Economic momentum | R02 Price momentum | R03 Carry | R04 Fundamental + technical | R05 Taylor rule | R06 Value |
|---|---|---|---|---|---|---|
| Signal | Trends (1–60 m) in activity (IP, retail sales, −unemployment) and inflation (CPI, PPI) | Past 1–12 m excess (or spot) return | Short-rate differential (forward discount) | Fundamental score + moving-average rule, equal weight | Taylor-rule implied rate differential | RER (adjusted) |
| Universe (paper) | 21 developed + EM, 1976–2017 | 48 countries, 1976–2010 | G10 / broad | EM | OECD | 40+ |
| Ranking / weights | **Rank weights**, long positive / short negative trend | Quintile or rank | Rank / top-bottom | Equal-weight combo | Long/short by signal | Rank |
| Rebalance | Monthly | Monthly (1–12 m holding) | Monthly | Monthly | Monthly | Monthly |
| Return | Excess return via forwards | Excess vs spot variants | Excess incl. carry | Excess | Excess | Excess |
| Our data | OECD MEI (keyless SDMX) / FRED; **no vintages** except US (ALFRED, free key) | Dukascopy spot + OECD 3M rates (CIP proxy) | OECD 3M interbank / policy rates | as R01 + prices | CPI, output gap (HP filter, real-time issue), policy rates | CPI-based RER from OECD; adjustments partly unavailable |
| Publication lag | Must be imposed (no vintages) | none (prices) | short rates known | as R01 | as R01 | CPI lag |
| Class | **Approximately reproducible** | **Approximately** (no forward points) | **Approximately** | Adapted (EM → G10) | Approximately, contested | Adapted |
| G10 applicability | Yes | Yes (weaker) | Yes | Partial | Yes | Yes |
| Capital.com CFD | All G10 pairs available; financing ≈ tom-next ± 0.00411%/day (~1.5% p.a.) per position — **main drag** | same | same; positive carry credited | same | same | same |

**Retail break-even check (back-of-envelope, before any test):** a rank-weighted G10 book with gross notional = 1×
pays ~1.5% p.a. in broker fees plus spreads. At a gross Sharpe of 0.7 and ~6% volatility (≈ 4.2% p.a. gross), net
return ≈ 2.5% p.a. → net Sharpe ≈ 0.4 before spreads. Leverage scales the fee too. **So even a successful replication
will be a modest, slow strategy (single-digit % p.a.), not a route to €100K from €1,500.**

---

## 4. R01 implementation specification (Dahlquist & Hasseltoft, economic momentum)

Confirmed from the paper/abstract and secondary sources:
- Variables: industrial production, retail sales, unemployment (inverse), CPI, PPI. Activity index = IP, retail sales,
  inverse unemployment; inflation index = CPI, PPI.
- Trend measures: two families — **changes** and **time trends** (moving averages and quadratic time-trend
  regressions); horizons **1–60 months**.
- Portfolio: **rank-based weights** each month (long currencies with positive relative trend, short negative);
  "trend combo" diversified across measures and horizons; sub-strategies combined with volatility scaling using an
  **EWMA (decay 0.94)**.
- Sample 1976-01 – 2017-03, 21 developed + EM; headline Sharpe 0.70 (JFE), "close to one" (working paper).

Proposed implementation (items marked ▲ need the full paper before coding — please provide the JFE PDF if you have
access, otherwise I implement the documented secondary-source version and label it "adapted"):
1. Data: OECD MEI monthly for 10 countries (US, EA/DE, UK, JP, CH, AU, CA, NZ, NO, SE): IP, retail-trade volume,
   harmonised unemployment rate, CPI, PPI. Euro area: aggregate vs Germany ▲.
2. Transform: log levels (unemployment: negative level or inverse ▲); trend over h ∈ {1, 3, 6, 12, 24, 36, 48, 60} ▲.
3. Publication lag: no vintages → impose a fixed lag per variable (e.g. 2 months; NZ/AU quarterly series ▲), labelled
   "lagged revised data, not point-in-time".
4. Signal per variable/horizon → cross-sectional rank → weights w_c = (rank_c − mean rank) / Σ|·| ▲ (exact formula).
5. Combination: average across variables and horizons; sub-strategy vol-scaling with EWMA λ = 0.94 ▲.
6. Returns: monthly, excess returns using spot (Dukascopy) + short-rate differential (OECD 3M) as CIP proxy for
   forwards; institutional costs (spread only) vs retail (spread + 1.5% p.a. fee + slippage) reported separately.
7. Universes reported separately: our 6 currencies and G10.
8. Windows: warm-up from 2005 (needs 60 m history → data from 2000), development 2010–2020, comparison 2021–2023,
   holdout 2024–2026 untouched.

---

## 5. Missing-data assessment

| Need | Status | Consequence |
|---|---|---|
| Real-time vintages (all macro) | US only (ALFRED, free key); others missing | Results are "lagged revised data" — likely optimistic vs true point-in-time |
| FX forward points | Not free | CIP approximation with 3M interbank rates (documented error, small for G10) |
| G10 prices CAD, NZD, NOK, SEK | Dukascopy available (not yet downloaded) | GitHub job, ~1 h |
| PPI / retail sales for NZ, AU, CH | Some quarterly or with breaks *(to verify per series)* | Variable dropped for that country if missing (never imputed) |
| Order flow (Evans–Lyons) | Proprietary | R not possible |
| Export quality, productivity (Value adj.) | Partly unavailable | Value only as plain/partially adjusted RER |
| Capital.com live spreads for NOK/SEK | Can be measured via our API connector | Needed for the retail cost layer |

---

## 6. Proposed acceptance criteria (to be frozen before R01 runs)

Institutional layer and retail layer reported separately. Pass for further work (retail layer, development
2010–2020): net Sharpe ≥ 0.4; positive in ≥ 2 of 3 sub-periods; beats random-rank baseline 95th percentile;
leave-one-currency-out never turns negative; max drawdown ≤ 3 × annual vol; Holm-adjusted significance across the
R-family tests run. Then 2021–2023 comparison; holdout only for one frozen final candidate.

## 7. Plan and effort (after approval)

1. Data job (OECD MEI 10 countries, 3M rates, Dukascopy CAD/NZD/NOK/SEK): ~2 h.
2. R01 build + run + report: ~4 h. 3. R02/R03 benchmarks reuse the same engine: ~2 h. R04–R06 later.
