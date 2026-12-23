"""PROF04 — does adding event / daily-profile features (PROF03) improve the 4h model? yearly walk-forward 2014-2025Q1."""
import sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent)); from eda04_common import kept_features
warnings.filterwarnings("ignore")
E = "/home/claude/eda/"
P = pd.read_parquet(E + "pairs_full.parquet")
P = P[P.index.get_level_values("time") < pd.Timestamp("2025-04-01", tz="UTC")]
base = [f for f in kept_features(P, E + "out3_15/features_dropped.csv") if not f.startswith("cs_F_")]
N = pd.read_parquet(E + "feat_prof03.parquet")
pos = P.groupby(level="pair").cumcount().to_numpy()
D = P[(pos % 4 == 0) & P.y_4.notna().to_numpy() & (P.y_4.to_numpy() != 0)]
X = D[base].astype("float32").join(N.reindex(D.index))
pairs = sorted(D.index.get_level_values("pair").unique()); X["pair_id"] = pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes
t = D.index.get_level_values("time"); y = D.y_4
s = pd.read_csv("/tmp/sent.csv"); s["pip"] = np.where(s.epic.str.contains("JPY"), 0.01, 0.0001)
real = ((s.offer - s.bid) / s.pip).groupby(s.epic.str.lower()).median().to_dict()
pa = D.index.get_level_values("pair"); pipbp = np.where(pa.str.contains("jpy"), 0.01, 0.0001) / np.exp(0) # placeholder
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)
V = {"BASE": base, "BASE+EVENT/PROFILE": base + list(N.columns)}
preds = {}
for name, cols in V.items():
    p = pd.Series(np.nan, index=D.index); imp = None
    for yr in range(2014, 2026):
        st = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        tr = (t < st - pd.Timedelta(hours=5)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = t.year == yr
        m = lgb.LGBMClassifier(**PARAMS).fit(X.loc[tr, cols + ["pair_id"]], (y[tr] > 0).astype(int), categorical_feature=["pair_id"])
        p[te] = m.predict_proba(X.loc[te, cols + ["pair_id"]])[:, 1]
        g = pd.Series(m.booster_.feature_importance("gain"), index=cols + ["pair_id"]); imp = g if imp is None else imp + g
    preds[name] = p
    p.dropna().to_frame("p").assign(y=y).to_parquet(E + f"pred_prof04_{name.split('+')[0] if '+' not in name else 'EVENT'}.parquet")
    for lab, m_ in [("2014-2023", (t.year >= 2014) & (t.year <= 2023)), ("2024-2025Q1", t.year >= 2024)]:
        ok = m_ & p.notna().to_numpy(); pp, yy = p[ok].to_numpy(), y[ok].to_numpy()
        conf = np.abs(pp - .5); top = conf >= np.quantile(conf, 0.9)
        print(f"{name:20s} {lab}: AUC {roc_auc_score(yy > 0, pp):.4f}  top-10% right {((pp[top] > .5) == (yy[top] > 0)).mean():.3f}", flush=True)
    if name != "BASE":
        sh = imp / imp.sum(); newf = [c for c in N.columns]
        print("  share of model gain from new features:", round(sh[newf].sum(), 3), "| top:", sh[newf].sort_values(ascending=False).head(6).round(3).to_dict())
