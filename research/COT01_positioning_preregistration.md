# COT01 — CFTC positioning vs FX direction: pre-registration (18 Dec 2026, written before any COT data is loaded)

Exploratory (rulebook parked), but rules are frozen here and committed before the data arrives.

## Data
- CFTC Traders in Financial Futures (TFF), futures only: fin_fut_txt_2006_2016.zip + fut_fin_txt_2017…2026.zip.
- Currencies (CME contracts vs USD): EUR, GBP, JPY, CHF, AUD.
- Positioning measure: leveraged funds net = (long − short) / open interest.
- Timing: report is as of Tuesday and published Friday 15:30 New York. Entry is the first H1 bar at or after Monday 07:00 UTC (avoids Sunday-open spreads), so nothing is used before publication.
- Prices: Dukascopy H1 mid. AUDUSD = EURUSD / EURAUD. Trades are in currency-vs-USD terms (USDJPY and USDCHF are inverted for the sign).

## Signals (each per currency, every week)
- **S1 contrarian extremes:** z = leveraged-funds net %OI vs its trailing 156-week mean and std (needs ≥ 104 weeks).
  - z > +1.5: short the currency vs USD.
  - z < −1.5: long the currency vs USD.
  - Otherwise flat.
- **S2 follow the flow:** 1-week change in leveraged-funds net %OI.
  - Trade in the direction of the change when |change| exceeds its trailing 156-week 70th percentile of |change|.
- **Holds:** 1 week (exit next Monday 07:00 UTC) or 4 weeks (non-overlapping: a currency with an open trade is not re-entered).

That gives 4 variants (S1/S2 × 1w/4w), and nothing else is tried.

## Costs (Capital.com)
- Median Dukascopy spread at entry plus 0.3 pip per side markup and 0.1 pip per side slippage.
- 1.5% p.a. financing on notional per day held. Positive carry is never credited.

## Periods
- DEV 2013–2020: choose the variant.
- TEST 2021–2023: confirm it.
- HOLDOUT 2024–2026: untouched; one shot later only if TEST passes.

## Selection rule (DEV)
- Pick the variant with the best DEV net bp per trade among those with ≥ 20 trades per year.
- If none has gross t ≥ 2.0 and a gross result above the 95th percentile of the random-direction baseline (same entries, random sign, 1,000 draws), the test FAILS at DEV.

## Pass rule (TEST, the selected variant only)
All three are required:
1. Net bp per trade > 0.
2. At least 2 of 3 years net positive.
3. Gross above the random-direction 95th percentile.

## Reported regardless
- All 4 variants on DEV and TEST, per currency and per year.
- Equal-notional weekly portfolio Sharpe.
- Asset-manager net positioning, as a descriptive correlation only (not a candidate).
