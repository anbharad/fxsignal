# B01 result — Carry + Value + Momentum blend, futures layer (17 Dec 2026)

Pre-registration: `research/B01_blend_preregistration.md` (committed before the run). Verdict: **FAIL (2/6)**.

| Futures-layer Sharpe | 2007–09 | 2010–13 | 2014–17 | 2018–20 | **Dev 2010–20** | 2021–23 |
|---|---|---|---|---|---|---|
| Carry | −0.27 | −0.09 | 0.02 | −0.28 | −0.10 | 0.37 |
| Value (R06) | n/a | 0.23 | 0.36 | 0.31 | 0.30 | −0.75 |
| Momentum 12-1 | 0.02 | 0.29 | −0.26 | −0.57 | −0.11 | 0.30 |
| **Blend** | −0.36 | 0.40 | 0.07 | −0.25 | **0.09** | 0.10 |

Blend dev: gross 0.13, futures 0.09, institutional 0.11, retail CFD −0.25; +0.4% p.a. at 4.4% vol; max DD −8.5%.
Random baseline p95 0.39 (30% of shifted runs ≥ actual); LOO: drop JPY → −0.06; bootstrap p 0.27; Holm-28 p 1.0.
Criteria: Sharpe ≥ 0.40 ✗ · 2/3 sub-periods ✓ · > random p95 ✗ · LOO ✗ · DD ≤ 3×vol ✓ · p < 0.05 ✗.

Component correlations (dev): carry–value 0.10, carry–momentum −0.07, value–momentum −0.23 → diversification works
(vol halves), but two of three components have no edge 2010–2020 in this 5-currency universe.

Capital diagnostic (10% vol target, CME micro futures, dev): €15k SR 0.10 · €25k −0.09 · €50k 0.03 · €100k 0.06
(unrounded target 0.03). Account size does not create an edge.

Checks: value reproduces R06 exactly (gross 0.33, retail −0.03). Independent recompute of carry / momentum gross:
−0.05 / 0.00 (engine −0.07 / −0.06; small alignment differences, same conclusion).
