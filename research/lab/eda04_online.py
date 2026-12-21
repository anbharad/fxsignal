"""EDA04 — online gradient-descent learners: predict a day, wait for outcomes, update on the error, predict next day.
Labels are used for an update only once realised (bar time + h <= start of the next prediction batch).

usage: python research/lab/eda04_online.py <pairs15.parquet> <features_dropped.csv> <out_dir> [h=4,24]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import kept_features, pip_bp_table, retail_cost, summarize  # noqa: E402

warnings.filterwarnings("ignore")
IN, DROPPED, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
HZ = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4,24").split(",")]
OUT.mkdir(parents=True, exist_ok=True)
P = pd.read_parquet(IN)
P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
feats = [f for f in kept_features(P, DROPPED) if f not in ("hour", "wday")]
pairs = sorted(P.index.get_level_values("pair").unique())
pipbp = pip_bp_table()
WARM_END = pd.Timestamp("2014-01-01", tz="UTC")


def design(D, med, sd):
    X = ((D[feats] - med) / sd).clip(-5, 5).fillna(0).to_numpy(np.float32)
    hr = np.eye(24, dtype=np.float32)[D["hour"].to_numpy().astype(int)]
    wd = np.eye(5, dtype=np.float32)[np.clip(D["wday"].to_numpy().astype(int), 0, 4)]
    pr = np.eye(len(pairs), dtype=np.float32)[pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes]
    return np.hstack([X, hr, wd, pr])


res, curves = [], []
for h in HZ:
    pos = P.groupby(level="pair").cumcount().to_numpy()
    D = P[(pos % h == 0) & P[f"y_{h}"].notna().to_numpy() & (P[f"y_{h}"].to_numpy() != 0)].sort_index(level="time")
    t = D.index.get_level_values("time")
    warm = D[t < WARM_END - pd.Timedelta(hours=h + 1)]
    med, sd = warm[feats].median(), warm[feats].std().replace(0, 1)
    X = design(D, med, sd)
    y = (D[f"y_{h}"].to_numpy() > 0).astype(int)
    tw = t < WARM_END - pd.Timedelta(hours=h + 1)
    models = {
        "SGD_logistic": SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.002, random_state=0),
        "MLP_32x16": MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=5e-4, batch_size=256,
                                   random_state=0),
    }
    for name, mdl in models.items():
        # warm-up: several epochs on 2010-2013 only
        for ep in range(5):
            idx = np.random.default_rng(ep).permutation(np.where(tw)[0])
            mdl.partial_fit(X[idx], y[idx], classes=[0, 1])
        days = pd.DatetimeIndex(t.normalize().unique())
        days = days[days >= WARM_END]
        label_time = t + pd.Timedelta(hours=h)
        used = tw.copy()
        p_out = np.full(len(D), np.nan)
        ll = []
        for i, d in enumerate(days):
            nxt = days[i + 1] if i + 1 < len(days) else d + pd.Timedelta(days=1)
            te = (t >= d) & (t < nxt)
            if te.any():
                p_out[te] = mdl.predict_proba(X[te])[:, 1]
            # learn from every sample whose outcome is now known
            new = (~used) & (label_time <= nxt) & (t < nxt)
            new &= ~np.isnan(p_out) | (t < WARM_END)
            if new.sum():
                pe = np.clip(p_out[new], 1e-6, 1 - 1e-6)
                ll.append((d, -np.mean(y[new] * np.log(pe) + (1 - y[new]) * np.log(1 - pe)), new.sum()))
                mdl.partial_fit(X[new], y[new])
                used |= new
        m = ~np.isnan(p_out)
        cc = retail_cost(D.index[m], D["spread_bp"].to_numpy()[m], pipbp)
        s = summarize(p_out[m], D[f"y_{h}"].to_numpy()[m], D["spread_bp"].to_numpy()[m], cc, t[m].year)
        s["h"], s["model"] = h, name
        res.append(s)
        L = pd.DataFrame(ll, columns=["day", "logloss", "n"]).set_index("day")
        curves.append(L["logloss"].rolling(250, min_periods=50).mean().rename(f"{name}_h{h}"))
        pd.DataFrame({"p": p_out[m], "y": D[f"y_{h}"].to_numpy()[m]}, index=D.index[m]).to_parquet(OUT / f"pred_{name}_h{h}.parquet")
        print(f"h={h} {name}: AUC {s.AUC:.4f} hit_top1 {s.hit_top1:.3f} netCC_top1 {s.netCC_top1:.2f} bp", flush=True)

R = pd.DataFrame(res).set_index(["h", "model"])
R.to_csv(OUT / "online_summary.csv")
pd.concat(curves, axis=1).to_csv(OUT / "online_logloss_curve.csv")
pd.set_option("display.width", 250)
print(R.round(4).to_string())
