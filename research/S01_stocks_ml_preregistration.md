# S01 — ML direction models on NVDA, GOOGL, MSFT (frozen 2026-12-23, before the data was downloaded)

Requested by Anil 2026-12-23: 10–15 years of daily OHLC, all required features, ML models only, train/test,
2026 kept as unseen data, predictions from the latest prices. Learning/research only; no orders, no money.

## Data
- Daily OHLCV 2010-01-01 → latest available (Yahoo via GitHub Actions, Stooq fallback), branch `data-stocks`.
- Prices split- and dividend-adjusted: O/H/L scaled by Adj Close / Close.
- Context series: SPY, QQQ, SMH (semiconductors), ^VIX, ^TNX (US 10-year yield). All same-day closes.
- Features at day t use only data up to the close of day t. Leak test: rebuild with the data cut at 2018-06-30, and all earlier feature values must be identical.

## Targets
- **Primary y1:** next-day close-to-close direction (up = 1).
- Secondary y5: 5-day direction.

## Features (~60, fixed list in code)
- Returns over 1/2/3/5/10/20/60/120/250 days.
- Volatility over 5/20/60 days and ATR%.
- Indicators: RSI 2/14, MACD histogram, Bollinger %B/width, Stochastic, CCI, Williams %R, ADX/DI, Aroon, EMA20/50/200 distance, distance to the 52-week high/low.
- Candle body and wicks, overnight gap.
- Volume: z-score, OBV slope, MFI, CMF, dollar volume.
- Market context:
  - SPY/QQQ/SMH returns;
  - stock minus QQQ (relative strength);
  - residual return after rolling 250-day beta to QQQ;
  - VIX level and 5-day change;
  - 10-year yield 5/20-day change.
- Calendar: weekday, month, turn of month.
- Stock id.

## Splits
- TRAIN 2011–2021 (2010 = feature warm-up).
- TEST 2022–2025, walk-forward: for test year Y, train on all labels known before Y-01-01 (purge h days), predict Y.
- **HOLDOUT 2026-01-01 → latest:** one model trained on labels known by 2025-12-31, applied once. No changes afterwards.

## Models (fixed hyperparameters, no tuning)
- Logistic regression, Gaussian Naive Bayes, k-NN (k=100), linear SVM (calibrated), RBF SVM (calibrated).
- Random forest, extra trees, LightGBM, XGBoost, CatBoost.
- MLP 64-32.
- Average ensemble of logistic, LightGBM, XGBoost, CatBoost and MLP.
- One pooled model for the 3 stocks (with stock id); results also reported per stock.

## Metrics and benchmarks
- Classification: accuracy vs the base rate (share of up days), AUC, log-loss vs base-rate log-loss, confusion matrix, precision/recall.
- Strategy per stock: long if p > 0.5 else cash, at the close; costs 5 bp per side per position change. Compare with buy & hold of the same stock on CAGR, Sharpe and max drawdown. Long/short reported as secondary.

## Decision rules (fixed now)
- Model selection: the model with the highest pooled mean y1 test AUC over 2022–2025 becomes the holdout model. Ties go to the faster model.
- HOLDOUT pass:
  - 2026 pooled y1 AUC > 0.5 with bootstrap (day blocks) one-sided p < 0.05; AND
  - the long/flat equal-weight 3-stock portfolio has Sharpe ≥ the buy & hold equal-weight Sharpe.
- After the holdout: retrain the selected model on all labels known to date and print next-day and 5-day P(up) for each stock (educational, not advice).

## RESULT (run once, 2026-12-23) — PRIMARY: FAIL
- Data: Yahoo, daily 2010-01-04 → 2026-12-21 close (Dec 22 row incomplete, dropped). Leak test: 0 of 59 features differ.
- Selected on TEST 2022–25 (highest pooled y1 AUC): RBF SVM, AUC 0.533 (yearly 0.531/0.530/0.539/0.545), accuracy
  53.3% vs always-up 52.9%. Equal-weight long/flat Sharpe 1.21 vs buy & hold 1.00 (CAGR 33.4% vs 31.3%).
- HOLDOUT 2026 (y1, 729 stock-days): AUC 0.490, bootstrap p 0.67, accuracy 49.1% (always-up 48.6%).
  Equal-weight long/flat Sharpe −0.02 vs buy & hold −0.16 (CAGR −4.2% vs −9.0%) → criterion 2 met, criterion 1 not → FAIL.
- Secondary y5 holdout: AUC 0.557 (p 0.013), but the same model's y5 test AUC 2022–25 was 0.499 and it predicted UP 90%
  of the time → treated as noise.
- Latest P(up) from the 2026-12-21 close: RBF SVM next day NVDA 0.53, GOOGL 0.56, MSFT 0.56; ensemble NVDA 0.43,
  GOOGL 0.48, MSFT 0.51. Educational only.
