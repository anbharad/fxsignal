# T-track result — pure technical H4 strategies T1–T6 (17 Dec 2026)

Pre-registration: `research/T_technical_preregistration.md` (committed before the run). Data: Dukascopy H1 bid/ask
(branch `data-h1`), 6 Execute pairs, dev 2010–2019, validation 2020–2023. Holdout 2024–2026 not downloaded.

**Verdict: 0 of 6 pass. No candidate.**

| # | Strategy | Trades/yr | Gross R | Futures R | CFD R | CFD 95% CI | Random p95 | Val 20–23 CFD | Criteria |
|---|---|---|---|---|---|---|---|---|---|
| T1 | RSI(2) pullback | 418 | +0.013 | −0.043 | −0.013 | −0.028…+0.004 | 0.011 | −0.007 | 2/7 |
| T2 | Bollinger squeeze | 144 | +0.088 | −0.040 | +0.007 | −0.093…+0.109 | 0.050 | −0.058 | 3/7 |
| T3 | MTF EMA + MACD | 151 | +0.017 | −0.079 | −0.047 | −0.110…+0.015 | 0.055 | +0.021 | 2/7 |
| T4 | Ichimoku | 128 | +0.053 | −0.021 | +0.006 | −0.062…+0.078 | 0.249* | −0.081 | 1/7 |
| T5 | Pin bar at pivot | 214 | −0.036 | −0.221 | −0.139 | −0.201…−0.076 | 0.045 | −0.025 | 1/7 |
| T6 | ADX range fade | 36 | −0.068 | −0.156 | −0.119 | −0.222…−0.014 | 0.055 | −0.033 | 1/7 |

Holm-corrected p = 1.0 for all six. *T4 random baseline inflated by EUR/CHF during the SNB floor (see below).

Average CFD cost per trade (R): T1 0.026 · T2 0.081 (spread 0.049 + financing 0.032) · T3 0.063 · T4 0.048 ·
T5 0.103 · T6 0.051.

## Post-hoc sensitivity (not part of the decision)

EUR/CHF 6 Sep 2011 – 15 Jan 2015 (SNB floor): ATR collapsed, ATR stops were a few pips; one random trade made
+301R on the unpeg. Excluding that window (`sensitivity_ex_eurchf_peg.json`): T2 gross +0.085 vs random p95 0.050,
CFD +0.012 (CI −0.078…+0.112); T4 gross +0.043 vs p95 0.039, CFD +0.004 (CI −0.056…+0.068). Without the top 1% of
trades: T2 gross −0.002, T4 −0.008. All verdicts unchanged.

## Checks

- Random-walk synthetic data (near-continuous paths): random entries give ≈ 0R for all exit logics → no engine bias.
  (Coarse synthetic paths showed +0.03–0.07R from stop overshoot; artefact of 7-pip jumps, not present in tick-derived data.)
- Independent re-implementation of T1 on EUR/USD (plain loops, separate indicator code): 724 trades, +0.0013R —
  identical to the engine.

## Reading

1. T2 (squeeze breakout) is the only rule with a gross effect clearly above random timing; it lives in a few large
   trend days, fades over time (2010–13 +0.042 → 2017–19 −0.045 CFD) and is negative in 2020–23. Costs (≈ 0.08R)
   eat it.
2. T1 and T4 show tiny gross effects; T3 none; T5 and T6 lose money even before costs.
3. H4 lowered costs versus intraday (0.03–0.10R vs 0.10–0.17R), but the gross edges are smaller still.

Code: `fxsignal/tech.py`, `tools/t_run.py`, `tools/t_sensitivity.py`; trades `trades.csv.gz`; summary `summary.json`.
