# H01 pre-registration — one-shot holdout test 2024–2026 (17 Dec 2026)

Approved by Anil (17 Dec 2026). Frozen and committed **before** any 2024–2026 price data is downloaded. The holdout is
used once: no strategy, parameter, filter or cost assumption below is changed after results are seen, and no failed
strategy is re-run with tweaks on this data.

## Data

- Dukascopy H1 bid/ask, 6 pairs (EUR/USD, GBP/USD, USD/JPY, USD/CHF, EUR/CHF, EUR/AUD), 2024-01-01 → 2026-12-16
  (new branch `data-h1-holdout`), appended to the existing 2009–2023 H1 history for indicator warm-up.
- Only trades **entered on or after 2024-01-01** count.

## Strategies (code exactly as committed on branch `t-blend`)

| # | Strategy | Definition |
|---|---|---|
| S1 | SMA 50/100 H4 | `tools/sma_run.py`: cross → long/short next open, stop 2.5 ATR, exit on opposite cross, max 180 bars |
| S2 | SMA 50/200 H4 | same, 50/200 |
| S3 | SMA 50/100 + 50/200 | both together in one account |
| S4 | T1 RSI(2) pullback | `research/T_technical_preregistration.md`, original exits |
| S5 | T3 MTF EMA + MACD | same |
| S6 | T6 ADX range fade | same |
| S7 | T1 + T3 | both together in one account |

All with the filters chosen on 17 Dec: skip entries if H4 ATR percentile (trailing 500 bars) > 0.80 or entry spread >
1.2 × trailing 720-H1-bar median spread (applied to the generated trade list, as in `tools/sma_run.py`).
Unfiltered results reported for information.

## Costs and account

| Layer | Rule |
|---|---|
| No costs | — |
| Capital.com (decision layer) | Dukascopy spread + 0.3 pip markup per side + 0.2 / 0.5 pip slippage + 1.5% p.a. overnight fee |
| Raw ECN best case (info) | half spread/slippage + 0.35 bp/side commission + 0.5% p.a. financing |

Account: €10,000, 1.5% of current equity risked per trade, max 10 open, profits compounded.

## Verdict per strategy

- **CONFIRMED** if both: (1) Capital.com net mean R per trade > 0, and (2) the €10k Capital.com account ends above €10,000.
- Otherwise **NOT CONFIRMED**.
- Reported alongside: gross mean R, win rate, one-sided month-block bootstrap p for net mean R > 0, the identical
  numbers for 2010–2023 from the same code, and per-year results.
- Power caveat (stated in advance): ~3 years gives ~90–130 trades for S1/S2 — a CONFIRMED verdict is encouraging, not
  proof; NOT CONFIRMED on a strategy whose 2010–2023 edge rests on a few big trends is equally weak evidence.

## After the test

Whatever the outcome, no money moves without Anil's explicit decision; a CONFIRMED strategy would go to paper trading
first. The €1,500 stays parked until then.
