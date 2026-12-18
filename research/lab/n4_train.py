"""Train + export the next-4h strength forecast with confidence buckets (frozen model for the app and the journal).

Model: LightGBM on each currency's own strength change over 1/2/4/8/24/120h + Berlin hour + weekday (RANK01/CAL4H).
Walk-forward 2015-2026 (train on all earlier years, retrain each January) gives the backtest hit rate per confidence
bucket. Bucket edges = quintiles of the forecast gap, set each January on the last two TRAINING years (no look-ahead).
The exported model is trained on all data; its edges come from its own 2025-2026 forecasts, the same way.
usage: python research/lab/n4_train.py <fx_h1_dir> <out_models_dir>"""
import glob, gzip, io, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import strength_now as SN  # noqa: E402

FX, OUTD = sys.argv[1], Path(sys.argv[2])
H = 4
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
PAIRS = list(combinations(range(6), 2))


def read(pattern):
    d = pd.concat(pd.read_csv(io.BytesIO(gzip.open(f).read() if f.endswith(".gz") else open(f, "rb").read()))
                  for f in sorted(glob.glob(pattern))).drop_duplicates("timestamp")
    d = d[d.volume > 0] if "volume" in d else d
    return pd.Series(d.close.to_numpy(), index=pd.to_datetime(d.timestamp, unit="ms", utc=True))


close = {}
for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]:
    b, a = read(f"{FX}/{p.lower()}-h1-bid-*.csv*"), read(f"{FX}/{p.lower()}-h1-ask-*.csv*")
    j = pd.concat([b.rename("b"), a.rename("a")], axis=1, join="inner")
    close[p] = (j.b + j.a) / 2
si = SN.strength_index(close)
si = si[si.index >= "2013-01-01"]
T, YEAR = len(si), np.asarray(si.index.year)
Y = si.shift(-H) - si
X = SN.long_frame(SN.clean_features(si), si.index, Y)
X["year"] = YEAR[X.t.to_numpy()]
X = X.dropna(subset=["y"])
FE = SN.NEXT4_FEATURES


def fit(d):
    return LGBMRegressor(**PARAMS).fit(d[FE], d.y.clip(-100, 100))


def edges_from(m, d):
    pr = np.full((T, 6), np.nan)
    pr[d.t.to_numpy(), d.ci.to_numpy()] = m.predict(d[FE])
    pr = pr[~np.isnan(pr).any(1)]
    gaps = np.concatenate([np.abs(pr[:, i] - pr[:, j]) for i, j in PAIRS])
    return (np.percentile(gaps, [20, 40, 60, 80]).tolist(),
            np.percentile(pr.max(1) - pr.min(1), [20, 40, 60, 80]).tolist())


P = np.full((T, 6), np.nan)
pair_b, spr_b = np.full((T, 15), -1), np.full(T, -1)
for yr in range(2015, 2027):
    cut = si.index.searchsorted(pd.Timestamp(f"{yr}-01-01", tz="UTC")) - H
    tr, te = X[(X.year < yr) & (X.t < cut)], X[X.year == yr]
    m = fit(tr)
    P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[FE])
    pe, se = edges_from(m, tr[tr.year >= yr - 2])
    rows = np.where(YEAR == yr)[0]
    for k, (i, j) in enumerate(PAIRS):
        pair_b[rows, k] = np.searchsorted(pe, np.abs(P[rows, i] - P[rows, j]))
    spr_b[rows] = np.searchsorted(se, np.nanmax(P[rows], 1) - np.nanmin(P[rows], 1))
A = Y.to_numpy()
ok = (YEAR >= 2015) & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
pair_tab, top_tab = {}, {}
for b in range(5):
    hits, hits25 = [], []
    for k, (i, j) in enumerate(PAIRS):
        sel = ok & (pair_b[:, k] == b)
        h = np.sign(P[sel, i] - P[sel, j]) == np.sign(A[sel, i] - A[sel, j])
        hits.append(h)
        hits25.append(h[YEAR[sel] >= 2025])
    h, h25 = np.concatenate(hits), np.concatenate(hits25)
    pair_tab[SN.CONF_LABELS[b]] = {"right": round(float(h.mean()), 4), "right_2025_26": round(float(h25.mean()), 4), "n": int(len(h))}
    sel = ok & (spr_b == b)
    i = np.arange(sel.sum())
    p, a = P[sel], A[sel]
    w = a[i, p.argmax(1)] > a[i, p.argmin(1)]
    top_tab[SN.CONF_LABELS[b]] = {"right": round(float(w.mean()), 4),
                                  "right_2025_26": round(float(w[YEAR[sel] >= 2025].mean()), 4), "n": int(len(w))}
print("pair level:", json.dumps(pair_tab))
print("strongest vs weakest:", json.dumps(top_tab))
mf = fit(X)
pe, se = edges_from(mf, X[X.year >= 2025])
tm = SN.TreeModel.from_lightgbm(mf.booster_)
samp = X.sample(3000, random_state=3)
assert np.max(np.abs(tm.predict(samp[FE]) - mf.predict(samp[FE]))) < 1e-6
assert tm.features == FE
meta = {"model_id": "next4h-frozen-2026-12-18", "horizon_h": H, "trained_on": f"{si.index[0]:%Y-%m-%d} .. {si.index[-1]:%Y-%m-%d} (Dukascopy H1)",
        "pair_gap_edges": pe, "spread_edges": se, "labels": SN.CONF_LABELS,
        "backtest_pair_level": pair_tab, "backtest_strongest_vs_weakest": top_tab,
        "backtest": "walk-forward 2015-2026, retrained each January; edges from the last two training years",
        "note": "Weak tilt. All-cost tests of trading it failed (HOURLY, RANK01). Recent hit rate does not predict the next."}
tm.meta = meta
OUTD.mkdir(parents=True, exist_ok=True)
tm.save(OUTD / "next4h.json")
print("saved", OUTD / "next4h.json", f"{(OUTD / 'next4h.json').stat().st_size / 1e6:.1f} MB", "edges", [round(x, 2) for x in se])
