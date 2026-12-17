# ML02 result — ML on v10 currency-strength factors (17 Dec 2026)

Pre-registration: `research/ML02_currency_strength_ml_preregistration.md` (committed before the run).
15 pairs from USD/EUR/GBP/JPY/CHF/AUD; features = factor differences (CB, 2Y, INF, RSK, POS, price strength s1/s5/s20)
+ VIX regime; label = 5-day pair direction from 07:00 UTC; walk-forward yearly retraining with 10-day purge.

**Verdict: both ML models FAIL (1 of 7 criteria each; only "beats fixed weights").**

| Model | OOS AUC 2016–20 | Hit rate when active | CFD Sharpe dev | 2016–17 | 2018–19 | 2020 | 2021–23* |
|---|---|---|---|---|---|---|---|
| L0 fixed M02 weights | — | — | −0.79 | −1.06 | −0.44 | −0.86 | −0.38 |
| Logistic | 0.497 | 49.6% | −0.44 | −0.72 | −0.66 | 0.46 | 0.46 |
| LightGBM | 0.495 | 49.7% | −0.41 | −0.70 | −0.71 | 0.51 | 0.41 |

*not independent. Random-shift p95: 0.37 / 0.28. LOO: every currency negative. Holm p = 1.0.
LightGBM gain importance: price strength s20 25%, s5 19%, s1 13%, INF 11%, RSK 8%, POS 7%, 2Y 7%, CB 5%, regime 6%.

Checks: plant test (`research/lab/ml02_plant_test.py`) — a known weak signal injected into the labels is recovered
(AUC 0.660 logistic / 0.659 LightGBM vs 0.664 oracle) → the pipeline works; the real factors carry no 5-day direction
signal. The pre-registered volatility control (AUC 0.51) is uninformative: these features contain no volatility
information, so it cannot validate the pipeline (replaced by the plant test).

Reading: ML learns slightly better than the fixed weights (less negative), but the factors carry no predictable
direction 2016–2019. 2020–2023 positive again = the same monetary-divergence regime seen in v13, v15.1 and R01; not a
basis for a strategy without an independent test.
