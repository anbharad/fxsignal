# R01 methodology audit — implementation vs the two Dahlquist–Hasseltoft specifications

5 Dec 2026, from source code (`research/lab/econmom.py`, `research/lab/r01_run.py`, commit ed8c440).

## Answer to the review's question

Trade balance, yield spread and 10Y rate **were part of the R01 combo signal, not diagnostics only.** R01 implemented the
**2015 working-paper specification** (8 variables, 776 sub-strategies) that Anil uploaded and approved. That
specification differs from the **published JFE 2020 model** (2 indices, 5 variables, 120 sub-strategies).

**Classification:** R01 = replication of the 2015 working paper, with stated deviations; relative to the published JFE
model it is an **adaptation (earlier specification)**. Its failed result stays on record unchanged. R01b tests the JFE model.

## Comparison

| Element | 2015 WP (uploaded) | R01 as coded | JFE 2020 (published) |
|---|---|---|---|
| Variables | 8: short rate, spread, 10Y, CPI, trade balance, IP, retail, inv. unemployment | Same 8, all in the combo | 5: IP, retail, inv. unemployment, CPI, PPI |
| Aggregation of variables | Each variable its own sub-strategies | Same | 2 indices: activity (IP, retail, inv. unemp.), inflation (CPI, PPI), equal-weight growth |
| Trend measures | Changes h = 1–60 + NW time-trend t-stats h = 24–60 | Same | Log growth of index over h = 1–60 (no time-trend measure) |
| Sub-strategies | 799 (20 ccys) | 776 (8 × 97) | 120 (2 × 60) |
| Short-rate input | Daily 1M CIP-implied, normalised by EWMA vol | Monthly 3M interbank, normalised by 36m std ⚠ deviation | Not used |
| Information lag | 3 months (non-rate variables) | Same; rates unlagged | 3 months |
| Quarterly data | Not stated | Dated to quarter's last month, forward-filled | Repeated over months |
| Rank weights | κ·(rank − mean), $1 long / $1 short | Same | Same |
| Sub-strategy weighting | Inverse 3-year vol (monthly) | Inverse 36m vol of monthly returns, ≥ 24 obs | Inverse vol, EWMA λ 0.94 on daily spot returns; 3-year equal-weight burn-in |
| Aggregate scaling | × 5% / past realised vol | Same (36m) | Not confirmed (not used in R01b) |
| Returns | (S_t+1 − F_t)/F_t, forward via CIP | Same, F from 3M interbank ⚠ proxy | Same concept |
| Universe | 20 currencies | 5 vs USD | 21 developed + EM |

⚠ = deviation already declared in the R01 pre-registration.

## Source note

The JFE text was not retrievable from this environment (PDF hosts blocked). R01b's specification comes from the
review's extraction of the March 2019 manuscript, corroborated by Zhang et al. (2024, J. Int. Fin. Markets), which follows
D&H: index = average log growth of its components, signal = cumulative change over 1–60 months, 2 × 60 = 120
sub-strategies, rank weights $1/$1, inverse ex-ante vol from EWMA of daily returns.
