# ST01 — v10 currency strength + technical entries (+ ML), exploratory (17 Dec 2026, rulebook parked)

T1 / T3 / T6 with original exits; filter = trade only when the bias agrees with the trade direction. Window 2016–2023.
Gross R per trade (net CFD in brackets). "Removed" = gross R of the trades the filter threw away.

| | T1 RSI(2) | T3 MTF MACD | T6 ADX fade |
|---|---|---|---|
| No filter | +0.015 (−0.012), n 3,377, win 66% | +0.030 (−0.028), n 1,253, win 48% | −0.045 (−0.094), n 328, win 48% |
| v10 M01 macro | +0.024 (−0.002); removed +0.006 | −0.028 (−0.082); removed +0.088 | −0.140 (−0.195); removed +0.018 |
| v10 M02 hybrid | +0.007 (−0.019); removed +0.053 | −0.007 (−0.061); removed +0.080 | −0.177 (−0.233); removed +0.024 |
| ML02 LightGBM bias | −0.005 (−0.033); removed +0.026 | +0.027 (−0.035); removed +0.031 | −0.127 (−0.173); removed +0.039 |
| Meta-label logistic | +0.013 (−0.014) | +0.021 (−0.031) | −0.105 (−0.151) |
| Meta-label LightGBM | +0.005 (−0.021) | +0.031 (−0.031) | +0.043 (−0.007); removed −0.134; n 164 |

Random-filter p95 (same share kept): T1 0.021–0.032, T3 0.071–0.099, T6 0.044–0.084. No variant exceeds it.
Pattern: strength filters mostly remove the *better* trades (consistent with v10-R's slightly negative IC). 2016–19
mostly negative, 2020–23 mostly positive (same regime split as before). T6 + meta-LightGBM is the only positive net-ish
cell (−0.007 net, ~20 trades/yr, 1 of 15 combinations) — what chance alone would produce.
