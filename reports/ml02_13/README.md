# 1:3 stop/target sensitivity run (17 Dec 2026) — learning only, not a candidate test

Anil asked to re-run every test with win rate > 40% (T1, T3, T6, ML02 logistic, ML02 LightGBM) with a 1R stop and 3R
target. This changes rules after results were seen, so per the rulebook it cannot produce a candidate.
Code: `tools/t13_run.py`, `research/lab/ml02_13_run.py`; results `reports/T13_mh30`, `reports/T13_mh90`, this folder.

| Test | Max hold | Win rate (was) | Target hit | Avg win / loss (R, CFD) | Gross R | CFD R/trade | 2020–23 CFD |
|---|---|---|---|---|---|---|---|
| T1 RSI(2) | 5 d | 44% (64%) | 3% | 1.01 / 0.85 | +0.018 | −0.032 | −0.082 |
| T1 RSI(2) | 15 d | 32% | 14% | 1.93 / 1.01 | +0.002 | −0.076 | −0.076 |
| T3 MTF MACD | 5 d | 36% (45%) | 11% | 1.55 / 0.98 | +0.001 | −0.071 | −0.011 |
| T3 MTF MACD | 15 d | 29% | 21% | 2.39 / 1.05 | +0.042 | −0.044 | −0.043 |
| T6 ADX fade | 5 d | 35% (47%) | 11% | 1.79 / 1.00 | +0.031 | −0.034 | +0.012 |
| T6 ADX fade | 15 d | 29% | 24% | 2.61 / 1.08 | +0.064 | −0.017 | −0.060 |
| ML02 logistic | 5 d | 36% (50%) | 14% | 1.89 / 1.17 | −0.015 | −0.076 | +0.079 |
| ML02 logistic | 20 d | 26% | 25% | 2.99 / 1.25 | −0.062 | −0.136 | +0.195 |
| ML02 LightGBM | 5 d | 34% (50%) | 15% | 2.07 / 1.19 | −0.023 | −0.086 | +0.113 |
| ML02 LightGBM | 20 d | 26% | 25% | 3.04 / 1.26 | −0.063 | −0.137 | +0.159 |

Dev periods: T-track 2010–2019, ML02 2016–2020. All CFD results negative; no 95% CI above zero; none beats its
random baseline at p95. T-track criteria passed: 1–2 of 7. ML02 stops are checked on H1 closes (crosses are synthetic),
so average losses exceed 1R (overshoot) — slightly pessimistic for ML02 only.
