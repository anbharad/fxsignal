# v13 — Rate-differential swing (pre-registration, 5 Dec 2026, before any test)

Hypothesis: the direction of a currency pair over days–weeks follows the momentum of its 2-year yield differential
(the v11 F-2Y factor). Technical analysis is used only for timing (trend filter) and risk (ATR stop).
Rules fixed BEFORE the first run; dev 2021-01-01 – 2023-12-31 only; 2024–2026 untouched; failing = dropped, not tuned.

## Data
- 2Y yields (official): US Treasury par curve, ECB AAA spot 2Y, BoE nominal spot 2Y, MoF JGB 2Y, SNB Confederation
  2Y (old methodology, valid to Jul 2025), RBA F2 2Y. A yield dated D is used only from 09:00 Berlin on D + 2 business
  days (conservative: covers next-day publication). Missing yield for a currency → no signal for its pairs that day.
- Prices: Dukascopy M5 bid/ask (as Phase 0A); D1 = New York 17:00 close.

## Signal (each trading day, 09:00 Berlin)
- Per currency: Δ20 = latest available 2Y minus the value 20 observations earlier, in bp.
- Currency score = v11 F-2Y bands: ≥ +15 → +2; ≥ +5 → +1; > −5 → 0; > −15 → −1; else −2.
- Pair score S = score(base) − score(quote), range −4…+4. LONG if S ≥ +2, SHORT if S ≤ −2.
- Timing filter: last completed D1 close above EMA20(D1) for LONG, below for SHORT.

## Trades
- Pairs: EUR/USD, GBP/USD, AUD/USD, USD/JPY, USD/CHF, EUR/CHF, EUR/AUD. One position per pair at a time.
- Entry: 09:00 Berlin M5 open on a day where signal + filter hold; long at ask + slippage, short at bid − slippage
  (P32: 0.2 pip majors, 0.5 crosses; AUD/USD 0.2). No new entries 24 Dec – 2 Jan.
- Stop: 1.5 × ATR(14, D1) (last completed D1) from entry; hit on the exit side; gap through → fill at open.
- No fixed target. Exit at the 09:00 Berlin M5 open when (a) S no longer agrees (S ≤ 0 for long, S ≥ 0 for short), or
  (b) 20 trading days after entry. Exit side: bid for long, ask for short, minus slippage.
- Portfolio cap: max 3 open positions; if more qualify on one day, rank by |S|, then by |Δ20 base − Δ20 quote|;
  the rest are skipped (not queued).
- Financing (CFD overnight fee assumption, no historical broker data): per calendar night held,
  cost = entry price × max(0, 2.5% − dir × (y2_base − y2_quote)) / 365, yields as known at entry. Positive carry is
  never credited (conservative).

## Report and pass rule
Per-trade R after spread, slippage and financing; equity in R; trades/year; win rate; avg win/loss; expectancy with
weekly block-bootstrap 95% CI; profit factor; max DD (R); losing streak; 1.5× / 2× costs; by pair / year / side.
Pass (spec §24D on dev): expectancy ≥ +0.10R after costs AND PF ≥ 1.20 AND expectancy > 0 at 1.5× costs AND max DD
≤ 8R per 100 trades AND no pair > 50% of total R AND ≥ 100 trades (if fewer: report and decide; never loosen rules).
