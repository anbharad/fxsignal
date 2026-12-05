# v14 — Diversified FX carry (pre-registration, 5 Dec 2026, before any test)

Hypothesis: currencies with higher interest rates earn a premium over lower-yielding ones (the "carry" premium),
net of spot moves, over a multi-year horizon. Portfolio strategy, not trade-by-trade R.
Fixed BEFORE the first run. Test window 2013-11-01 – 2023-12-31 (2013–2020 pre-sample + 2021–2023 dev).
2024–2026 stays untouched. A failing result is reported and the hypothesis dropped, not tuned.

## Data
- Rates proxy: 2Y government yields (Treasury, ECB AAA spot, BoE, MoF, SNB old curve, RBA) — a proxy for the 1–3M rates
  that drive actual swap points (documented limitation). A yield dated D is used only from D + 2 business days.
- Prices: Dukascopy bid/ask (H1 for 2013–2020, M5 aggregated to H1 for 2021–2023), via EUR/USD, GBP/USD, AUD/USD,
  USD/JPY, USD/CHF (every currency expressed against USD).

## Rules
- Universe: USD, EUR, GBP, JPY, CHF, AUD.
- Rebalance on the first trading day of each month at 09:00 Berlin (H1 open).
- Rank the 6 currencies by 2Y yield. LONG the top 2, SHORT the bottom 2, equal notional, each leg held against USD
  (a USD leg has no position and zero return; the portfolio is then net long/short USD accordingly).
- Hold to the next rebalance. No stops, no technical filter.

## Costs
- Trading: when a leg changes at a rebalance, close at bid/ask and open at bid/ask, plus P32 slippage
  (0.2 pip majors). Unchanged legs cost nothing.
- Carry: per calendar night, dir × (y_ccy − y_USD) / 365 on notional (yields as known at rebalance, fixed for the month).
- Broker fee: Capital.com FX daily fee 0.00411% ≈ 1.5% p.a. on notional per open leg, always a debit (base case);
  stress test 2.5% p.a. Currency-conversion fee on realised P&L (0.7%) not modelled.

## Measurement
- Monthly portfolio return = mean of the 4 legs (spot + carry − fee − trading cost), as a return on per-leg notional.
- Report: annualised return and volatility, Sharpe (0% risk-free), max drawdown, worst month, by year, by sub-period,
  contribution per currency, gross (no costs/fee) vs net, fee 1.5% vs 2.5%.
- Random baseline: each month pick 2 random longs and 2 random shorts from the 6; same costs; 1,000 draws.
- Dependence-aware CI: 3-month block bootstrap of monthly returns.

## Pass rule (net, base-case fee)
Sharpe ≥ 0.5 over 2013-11 – 2023-12 AND annualised return > 0 in both 2013-11 – 2020 and 2021–2023 AND Sharpe above
the 95th percentile of the random baseline AND max drawdown ≤ 2.5 × annualised volatility.
