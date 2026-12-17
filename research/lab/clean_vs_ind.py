"""Quick test: does dropping RSI/trend indicators lose anything for predicting next-hour currency strength?
Target: each currency's next-hour move vs the 6-currency average (bp). H1 Dukascopy 2009-07 .. 2026-12.
Feature sets (per currency, all from prices only):
  CLEAN       move vs basket over 1h, 2h, 4h, 8h, 24h, 120h (6 numbers)
  CLEAN+TIME  CLEAN + hour (Berlin) + weekday
  IND         indicators on the currency's strength index: RSI(2), RSI(14), distance to EMA20/50/200 (in 24h-vol units),
              MACD histogram, Bollinger %B (7 numbers)
  CLEAN+IND+TIME  everything
LightGBM, retrained every January on earlier years only; tested 2013-2026. Metrics: correlation predicted vs actual,
hit rate of the predicted strongest / weakest, strongest-minus-weakest next-hour move (bp).
usage: python research/lab/clean_vs_ind.py <h1_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1 = sys.argv[1]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy()]
rel = lambda d: d.sub(d.mean(axis=1), axis=0)
SI = rel(L) * 1e4                                    # currency strength index (bp, vs basket)
NEXT = (SI.shift(-1) - SI)
loc = L.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(L.index.year)
T = len(L)
vol24 = (SI - SI.shift(1)).abs().rolling(24, min_periods=12).mean()

feats = {}
for k in (1, 2, 4, 8, 24, 120):
    feats[f"m{k}"] = SI - SI.shift(k)
for n in (2, 14):
    d = SI.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    feats[f"rsi{n}"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
for n in (20, 50, 200):
    feats[f"dema{n}"] = (SI - SI.ewm(span=n, adjust=False).mean()) / vol24.replace(0, np.nan)
macd = SI.ewm(span=12, adjust=False).mean() - SI.ewm(span=26, adjust=False).mean()
feats["macdh"] = (macd - macd.ewm(span=9, adjust=False).mean()) / vol24.replace(0, np.nan)
mid, sd = SI.rolling(20).mean(), SI.rolling(20).std()
feats["pctb"] = (SI - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)

rows = []
for j, c in enumerate(CCY):
    d = pd.DataFrame({k: v[c].to_numpy() for k, v in feats.items()})
    d["hour"], d["wday"], d["year"], d["t"], d["ci"] = HOUR, WDAY, YEAR, np.arange(T), j
    d["y"] = NEXT[c].to_numpy()
    rows.append(d)
D = pd.concat(rows, ignore_index=True).dropna()
CLEAN = ["m1", "m2", "m4", "m8", "m24", "m120"]
IND = ["rsi2", "rsi14", "dema20", "dema50", "dema200", "macdh", "pctb"]
SETS = {"CLEAN": CLEAN, "CLEAN+TIME": CLEAN + ["hour", "wday"], "IND": IND, "IND+TIME": IND + ["hour", "wday"],
        "CLEAN+IND+TIME": CLEAN + IND + ["hour", "wday"]}
nxt = NEXT.to_numpy()
print(f"H1 {L.index[0].date()} .. {L.index[-1].date()} | {T:,} hours | tested 2013-2026")
for name, fe in SETS.items():
    pred = np.full((T, 6), np.nan)
    for yr in range(2013, 2027):
        tr, te = D[D.year < yr], D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-50, 50))
        pred[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    ok = (YEAR >= 2013) & ~np.isnan(pred).any(1) & ~np.isnan(nxt).any(1)
    P, A = pred[ok], nxt[ok]
    corr = np.corrcoef(P.ravel(), A.ravel())[0, 1]
    i = np.arange(len(P))
    top, bot = P.argmax(1), P.argmin(1)
    up, dn = (A[i, top] > 0).mean(), (A[i, bot] < 0).mean()
    tmb = (A[i, top] - A[i, bot]).mean()
    by_year = pd.Series(A[i, top] - A[i, bot]).groupby(YEAR[ok]).mean()
    print(f"  {name:15} ({len(fe):2} inputs): corr {corr:+.4f} | predicted #1 up {up:.1%} | predicted #6 down {dn:.1%} | "
          f"strongest-minus-weakest {tmb:+.2f} bp/hour | years > 0: {(by_year > 0).sum()}/{len(by_year)}", flush=True)
