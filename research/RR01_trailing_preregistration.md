# RR01 — 4h model + event/profile features, traded with 1:2, 1:3 and trailing stops (frozen 2026-12-23, before results)

Requested by Anil: R:R 1:2 or 1:3, winners run further with trailing stops; event/profile features included.

- **Signals:** PROF04 "BASE+EVENT/PROFILE" 4h model, yearly walk-forward predictions, every 4th H1 bar per pair.
  - LONG if p ≥ 0.5 + T, SHORT if p ≤ 0.5 − T. T = 90th percentile of |p − 0.5| over the previous calendar year (top ~10% confidence).
- **Entry:** next M15 open after the H1 close. One open position per pair. Max hold 3 days, then exit at market.
- **Stop:** 2 × H1 ATR(14) from entry (≈ one 4h range). Gap through the stop fills at the bar open. Stop first if stop and target fall in the same M15 bar.
- **Exit variants:**
  - A fixed target 2R.
  - B fixed target 3R.
  - C target 3R, stop to breakeven after +1R.
  - D no target: breakeven after +1R, then trail the stop 1.5R behind the best M15 close.
- **Costs** (real Capital.com spread medians logged 18–23 Dec 2026, in pips):
  - EURUSD 0.7, AUDUSD 0.6, AUDJPY 0.6, USDJPY 1.4, EURCHF 1.5, EURGBP 2.0, GBPJPY 2.3, GBPCHF 2.4, CHFJPY 2.8, EURJPY 3.2, GBPUSD 5.0, EURAUD 6.6, USDCHF 6.8.
  - Not logged: AUDCHF and GBPAUD at 3.0.
  - Plus 0.5 pip slippage on stop exits and 1.5% p.a. financing per night.
- **Periods:** dev 2014–2023. Check 2024-01 – 2025-03 (calendar end), semi-clean.
- **Report:** R/trade, pips/trade, win rate, t, years positive, €10k at 1% and 3% risk with max drawdown; all pairs and the 4 cheapest pairs (EURUSD, AUDUSD, AUDJPY, USDJPY).
- **Pass (per variant):** dev mean net R > 0 with t > 2, ≥ 6/10 years positive, and 2024–25Q1 mean > 0. No changes after seeing results.

## RESULT (2026-12-23) — all four variants FAIL
- Deviation: 2014 has no previous-year predictions for the threshold, so dev runs 2015–2023 (9 years).
- Dev 2015–2023, all pairs: about 1,300–1,400 trades/yr.
  - Gross +0.017 … +0.038R, net −0.077 … −0.097R, t −5.9 … −6.8, 0/9 years positive. €10k → €0 at 1% and 3%.
- Dev, 4 cheapest pairs:
  - A −0.030R, B −0.032R, C −0.005R, D (trailing) −0.003R (t −0.1). 3–5/9 years positive.
  - €10k at 1% → €2.6k–6.5k, max DD −71…−89%.
- Check 2024–25Q1, cheap pairs: −0.027 … −0.058R.
- Trailing (D) has the best gross (+0.062R on cheap pairs) but costs and slippage eat it.
