"""Train + export the 'Currency strength now' models (display-only gauge in the app).

Uses the SAME feature code as the live app (fxsignal/strength_now.py). Steps:
  1. Dukascopy H1 FX (mid) + driver instruments -> strength index + driver features (k = 1, 4).
  2. Check: train on 2013-2024, test 2025-01 .. latest (never seen by that model): pairs in right order, #1 right.
  3. Check: the numpy tree evaluator reproduces LightGBM predictions (max abs diff) incl. missing values,
     and path attributions + bias add up to the prediction.
  4. Train on all data, export data/models/strength_now_{1h,4h}.json with the check results in meta.
usage: python research/lab/sn_train.py <fx_h1_dir> <driver_h1_dir> <out_models_dir>"""
import glob
import gzip
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import strength_now as SN  # noqa: E402

FX, DRV, OUTD = sys.argv[1], sys.argv[2], Path(sys.argv[3])
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
PAIRS = list(combinations(range(6), 2))


def read_csvs(pattern):
    parts = []
    for f in sorted(glob.glob(pattern)):
        b = gzip.open(f, "rb").read() if f.endswith(".gz") else open(f, "rb").read()
        if len(b) > 50:
            parts.append(pd.read_csv(io.BytesIO(b)))
    d = pd.concat(parts).drop_duplicates("timestamp").sort_values("timestamp")
    if "volume" in d:
        d = d[d.volume > 0]
    return pd.Series(d.close.to_numpy(), index=pd.to_datetime(d.timestamp, unit="ms", utc=True))


close = {}
for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]:
    b, a = read_csvs(f"{FX}/{p.lower()}-h1-bid-*.csv*"), read_csvs(f"{FX}/{p.lower()}-h1-ask-*.csv*")
    j = pd.concat([b.rename("b"), a.rename("a")], axis=1, join="inner")
    close[p] = (j.b + j.a) / 2
si = SN.strength_index(close)
si = si[si.index >= "2013-01-01"]
logp = {k: np.log(read_csvs(f"{DRV}/{inst}-h1-bid-*.csv*")) for k, (inst, *_r) in SN.DRIVERS.items()}
D = SN.align_drivers(logp, si.index)
T = len(si)
YEAR = np.asarray(si.index.year)
print(f"FX hours {T}, {si.index[0]} .. {si.index[-1]}; driver coverage since 2019: "
      + ", ".join(f"{k} {D.loc['2019':, k].notna().mean():.0%}" for k in D.columns))


def score(P, A, sel):
    ok = sel & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    p, a = P[ok], A[ok]
    i = np.arange(len(p))
    pr = np.mean([np.mean(np.sign(p[:, x] - p[:, y]) == np.sign(a[:, x] - a[:, y])) for x, y in PAIRS])
    ra = a.argsort(1).argsort(1)[i, p.argmax(1)]
    return {"hours": int(ok.sum()), "corr": round(float(np.corrcoef(p.ravel(), a.ravel())[0, 1]), 3),
            "pairs_right": round(float(pr), 3), "top1_right": round(float(np.mean(ra == 5)), 3)}


OUTD.mkdir(parents=True, exist_ok=True)
for k in (1, 4):
    feats = SN.driver_features(D, k)
    y = si - si.shift(k)
    X = SN.long_frame(feats, si.index, y).dropna(subset=["y"])
    FE = SN.features(k)
    X["year"] = YEAR[X.t.to_numpy()]
    # 2. out-of-sample check 2025+
    tr, te = X[X.year <= 2024], X[X.year >= 2025]
    m = LGBMRegressor(**PARAMS).fit(tr[FE], tr.y.clip(-50 * np.sqrt(k), 50 * np.sqrt(k)))
    P = np.full((T, 6), np.nan)
    P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[FE])
    oos = score(P, y.to_numpy(), YEAR >= 2025)
    # 3. evaluator check on the test rows (includes NaN inputs)
    tm = SN.TreeModel.from_lightgbm(m.booster_)
    samp = te.sample(3000, random_state=1)
    ours, C, bias = tm.predict(samp[FE], contrib=True)
    diff = float(np.max(np.abs(ours - m.predict(samp[FE]))))
    add = float(np.max(np.abs(C.sum(1) + bias - ours)))
    nan_rows = int(samp[FE].isna().any(axis=1).sum())
    print(f"{k}h  OOS 2025+: {oos} | numpy-vs-LightGBM max diff {diff:.2e} ({nan_rows} rows with missing inputs) | "
          f"attribution sum check {add:.2e}")
    assert diff < 1e-6 and add < 1e-6
    # 4. final model on all data
    mf = LGBMRegressor(**PARAMS).fit(X[FE], X.y.clip(-50 * np.sqrt(k), 50 * np.sqrt(k)))
    meta = {"window_h": k, "trained_on": f"{si.index[0]:%Y-%m-%d} .. {si.index[-1]:%Y-%m-%d} (Dukascopy H1)",
            "test_2025_plus_model_trained_to_2024": oos,
            "chance": {"pairs_right": 0.5, "top1_right": round(1 / 6, 3)},
            "params": PARAMS, "drivers": {kk: v[0] for kk, v in SN.DRIVERS.items()},
            "note": "Describes the window that just closed. Not a forecast; next-window tests ~51% (RANK01/FS2)."}
    SN.TreeModel.from_lightgbm(mf.booster_, meta).save(OUTD / f"strength_now_{k}h.json")
    print(f"saved {OUTD / f'strength_now_{k}h.json'} ({(OUTD / f'strength_now_{k}h.json').stat().st_size / 1e6:.1f} MB)")
