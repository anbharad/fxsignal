# v15 — Phase 0B: full v11.1 macro plan + entries (pre-registration, 5 Dec 2026, before any test)

Question: does the v11.1 macro score (direction + pair selection, §2–§6) combined with an entry give a robust net edge?
Fixed BEFORE the first run. Window 2013-11-01 – 2023-12-31 (AUD daily 2Y starts Sep 2013). 2024–2026 untouched.
Failing = reported and dropped, not tuned.

## Macro score (spec §24B replay rules; scoring code = the live app's `macro.score_currency(replay=True, pmi_available=False)`)
Computed each trading day at 06:45 Berlin from data published by then:
- F-CB (25%): policy-rate series (Fed upper target, ECB deposit rate, BoE Bank Rate, RBA cash-rate target; BoJ and SNB
  from a hand-entered change table, documented). Decision = hike / cut if the rate on the previous day differs from the
  rate 45 calendar days earlier (≈ latest meeting), else hold. Hold-bias = 0 (spec replay rule).
- F-2Y (25%): 20-observation change of the 2Y yield, yields dated ≤ D − 2 business days.
- F-INF (15%): latest and prior CPI YoY. Monthly CPI for month M usable from the 22nd of M+1. AUD: quarterly CPI
  (monthly not published before Oct 2025), quarter ending in month M usable from the 1st of M+2; prior = previous quarter.
  JPY: OECD/FRED national CPI YoY (same month+1/22nd rule).
- F-GRO (15%): omitted (no free PMI history); weighted score ÷ 0.85 (spec §24B).
- F-RSK (10%): VIX close of the previous US session and its 5-session change → v11 regime table.
- F-POS (10%): CFTC legacy net non-commercial, 156-week midrank percentile, a report usable from the Monday after
  its Friday release (holiday-shifted).
- Any missing factor → currency DATA BLOCKED (never imputed), exactly as live.

## Daily plan
The live `signal.daily_plan` (tiers A/A+, §5 HTF, §5A freshness incl. F3 from 5D 2Y changes, §7 market confirmation,
§6 EUR/AUD leg rule, hard skips) with a fresh account, no event calendar (EVENT/CB-day skips not applied — documented),
holidays only 24 Dec – 2 Jan. Output: primary and backup pair with direction (0–2 pairs per day).

## Entries (each evaluated separately on primary + backup only, in the macro direction only)
- E1: v11.1 ICT engine (§9–§12) unchanged, hard exit 17:00.
- E2 / E3 / E4: v12 C1 (Asian breakout), C2 (trend pullback), C3 (NY sweep) exactly as pre-registered in
  `v12_candidates_preregistration.md`, but only signals in the macro direction count (first such signal of the day).
- E5: swing — enter at 09:00 Berlin on a primary/backup pair in the macro direction if no position in that pair; stop
  1.5 × ATR(14, D1); exit at the 09:00 open when that pair's macro direction flips or its tier drops below A, or after
  20 trading days; max 3 open. Financing: Capital.com FX daily fee ≈ 1.5% p.a. on notional, plus the policy-rate
  differential credited/debited (tom-next proxy).
Costs everywhere: Dukascopy bid/ask + P32 slippage. Results in R per trade.

## Baselines and reporting
- Matched random direction: same plan pair-days, direction by coin flip, same entry rules and costs; 100 draws.
- Report per entry: trades, win rate, expectancy after costs (weekly block-bootstrap CI), PF, max DD, by year /
  sub-period / pair, gross vs net, macro vs random.

## Pass rule (per entry)
Spec §24D on the whole window (expectancy ≥ +0.10R after costs, PF ≥ 1.20, expectancy > 0 at 1.5× costs, max DD ≤ 8R
per 100 trades, no pair > 50% of total R, ≥ 100 trades) AND expectancy > 0 in both 2013-11 – 2020 and 2021–2023 AND
expectancy above the 95th percentile of the random-direction baseline.
