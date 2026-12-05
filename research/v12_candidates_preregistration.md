# v12 entry candidates — pre-registration (5 Dec 2026, before any test)

Context: v11.1 LS-FVG produced 0 trades 2021–2023 (Phase 0A). Anil trades Berlin daytime only (option A: can react
all day). Asia (01:00–09:00 Berlin) is used for levels only. These rules are fixed BEFORE the first run and are not
changed after seeing results. Dev period 2021-01-01 – 2023-12-31 only; 2024–2026 stays untouched.

## Common to all candidates
- Pairs: EUR/USD, GBP/USD, USD/JPY, USD/CHF, EUR/CHF, EUR/AUD. Both directions (technical-only; macro filter = Phase 0B).
- Data: Dukascopy M5 bid/ask; signals on mid; M15/H1 resampled from M5; indicators causal (closed candles only).
- Entry: next M5 open after the signal candle closes; long at ask + slippage, short at bid − slippage (P32: 0.2 pip majors, 0.5 crosses).
- Exits: SL/TP on the exit side (bid for long, ask for short); SL and TP in the same M5 candle → SL; gap through SL → fill at open.
- Target: TP = entry ± 2.0 × initial risk (fixed 2R). Hard exit 17:30 Berlin at the exit-side open.
- Max 1 trade per pair per candidate per day. No entries 24 Dec – 2 Jan.
- Spread filter: skip if spread at entry > 2 × median M5 spread of that pair over the prior 20 trading days (09:00–17:30).
- Stop sanity: skip if initial risk < 0.3 × ATR(14, H1) or > 2.0 × ATR(14, H1).

## C1 — Asian range breakout (London)
- Asian range: high/low of M5 mid 01:00–09:00 Berlin. Skip the day if range > 0.8 × ADR(20) (D1, NY close).
- Signal: first M15 candle closing 09:00–12:00 above the range high (long) or below the range low (short).
- SL: range midpoint.

## C2 — Trend pullback (all day)
- Trend (H1, closed candles): long if close > EMA50 and EMA20 > EMA50; short mirrored.
- Pullback: an M15 candle whose low ≤ EMA20(M15) (short: high ≥ EMA20) while its close stays above EMA50(M15) (short: below).
- Signal: the next M15 candle closing above the pullback candle's high (short: below its low); signal close 09:00–17:00.
- SL: pullback candle low − 0.1 × ATR(14, M15) (short mirrored).

## C3 — NY open sweep of the London range (reversal)
- London range: high/low of M5 mid 09:00–14:30 Berlin.
- Sweep: an M15 candle (closing 14:45–17:00) trades above the London high and closes back below it (short), or below
  the London low and closes back above it (long). First qualifying candle only.
- SL: sweep extreme + 0.1 × ATR(14, M15) (beyond the wick).

## Reporting (every candidate)
Trades/year, win rate, avg win/loss R, expectancy after costs + weekly block-bootstrap 95% CI, profit factor,
max DD (R), max losing streak, cost sensitivity 1.5× / 2×, by pair / year / side; raw and after the existing price-only
daily gates (HTF, freshness ex-F3, market confirmation).

## Pass rule for the single out-of-sample test (spec §24D, applied to dev first)
Expectancy ≥ +0.10R after costs AND profit factor ≥ 1.20 AND expectancy > 0 at 1.5× costs AND max DD ≤ 8R
(scaled per 100 trades) AND no single pair > 50% of total R AND ≥ 100 trades over the dev period after daily gates.
A candidate failing on dev is dropped, not tuned.
