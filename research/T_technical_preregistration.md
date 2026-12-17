# T-track pre-registration — pure technical analysis, H4 swing (17 Dec 2026)

Written and committed **before** any T-track result was computed. Rules below are fixed; failed strategies are
dropped, not tuned. v10/v11 logic (SMC, LS-FVG, macro layers) is not used anywhere.

## Universe and data

- Pairs: the 6 Execute pairs — EUR/USD, GBP/USD, USD/JPY, USD/CHF, EUR/CHF, EUR/AUD.
- Data: Dukascopy H1 bid/ask, Jul 2009 – Dec 2023 (branch `data-h1`). 2024–2026 holdout is not downloaded.
- Bars: H4 in Berlin time (00–04, 04–08, …, 20–24 local), built from H1. D1 bars end 23:00 Berlin (NY close).
- Indicators on mid prices ((bid+ask)/2). Warm-up Jul–Dec 2009; trades counted from 2010-01-01.
- **Development (decision) period: 2010–2019.** Sub-periods 2010–13 / 2014–16 / 2017–19.
  **Validation: 2020–2023**, reported for every strategy, used as an extra pass condition.

## Execution (all strategies)

- Signal on H4 close t → market entry at the open of bar t+1.
- Stops and targets checked on the H1 path inside each H4 bar; if stop and target fall in the same H1 bar → stop.
- Close-based exits: signal at H4 close → exit at the next H4 open.
- Max hold 30 H4 bars → exit at the open of bar entry+30.
- One open position per pair per strategy; signals while in a position are ignored.
- 1R = |entry − initial stop| at mid. Results in R per trade.

## Cost layers

| Layer | Fills | Extra |
|---|---|---|
| Gross | Mid, no slippage | none |
| Futures | Mid | 1.5 bp per side per USD leg (crosses EUR/CHF, EUR/AUD = 2 legs) |
| CFD (decision layer) | Long buys ask / sells bid; short mirrored (Dukascopy spread) | Slippage 0.2 pip on market fills, 0.5 pip on stop fills; financing 1.5% p.a. of notional per night at 23:00 Berlin, Wednesday ×3 |

Capital.com spreads are usually wider than Dukascopy's → CFD layer is if anything optimistic.

## Indicators

EMA(n) standard (α = 2/(n+1)); SMA; RSI(n) and ATR(n) and ADX(n) with Wilder smoothing; Bollinger(20, 2) with
population std; MACD(12, 26, 9); Ichimoku(9, 26, 52), spans plotted 26 bars ahead. ATR = ATR(14) on H4.

## Strategies (long rule; short is the mirror image)

| # | Entry at H4 close t | Initial stop | Exit |
|---|---|---|---|
| T1 RSI(2) pullback | close > EMA200 and RSI(2) < 10 (short: < EMA200, RSI(2) > 90) | entry − 3·ATR | close > EMA5 (short: < EMA5) |
| T2 Bollinger squeeze | BB width at t−1 ≤ 10th percentile of BB width over t−250…t−1, and close > upper band | entry − 1.5·ATR | trailing stop = highest high since entry − 3·ATR (tighten only, updated at H4 close); or close < SMA20 |
| T3 MTF EMA + MACD | previous D1: EMA50 > EMA200 and close > EMA50; some H4 low in t−4…t ≤ EMA20(H4); MACD hist_t > 0 and hist_{t−1} ≤ 0 | min(lowest low t−4…t, entry − 1.5·ATR) | target +2R; after +1R reached, trailing stop = highest high − 2·ATR (tighten only) |
| T4 Ichimoku | close > top of cloud; Tenkan crosses above Kijun at t; close_t > close_{t−26}; Span A_t > Span B_t (future cloud) | Kijun_t − 1.5·ATR | close < Kijun |
| T5 Pin bar at pivot | lower wick ≥ 2/3 of range, close in top third, low ≤ level < close for level ∈ {S1, S2 (previous D1 floor pivots), previous-week low} | low − 0.2·ATR | target +2R |
| T6 ADX range fade | ADX(14) < 20, close < lower BB(20, 2), RSI(14) < 30 | entry − 2·ATR | close ≥ SMA20 |

All strategies also have the 30-bar max hold. Change vs the T00 draft fixed here: T5 target is 2R only (the daily
pivot P is often < 1R away).

## Random baseline

Per strategy, 300 draws: for each pair the same number of entries at random H4 bars in the same period, directions =
the strategy's own directions shuffled, initial stop = the strategy's median stop distance in ATR units, same exit
logic as the strategy. Statistic: gross mean R.

## Pass criteria (all on the development period 2010–2019 unless stated)

1. CFD net mean R > 0 with 95% block-bootstrap CI (calendar-month blocks, 2,000 resamples) above 0.
2. ≥ 300 trades.
3. Gross mean R above the random-baseline 95th percentile.
4. CFD net mean R > 0 in ≥ 2 of 3 sub-periods.
5. No single pair contributes > 50% of total CFD net R (when total is positive).
6. Holm-corrected one-sided bootstrap p < 0.05 across the 6 strategies (CFD layer).
7. Validation 2020–2023: CFD net mean R > 0.

A strategy passing all seven is a **candidate**, not a live system: Anil approves before any further step
(point-in-time / paper trading / holdout). The futures layer is reported for information; a micro FX future
(~€12,500 notional) is too large for a €1,500 account.
