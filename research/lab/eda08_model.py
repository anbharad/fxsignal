"""EDA08 — does adding SMA / S-R / Fibonacci / candles / 2h / risk-sentiment features help the 4h model? (dev 2014-2023)"""
import sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent)); from eda04_common import kept_features, pip_bp_table
warnings.filterwarnings("ignore")
E = "/home/claude/eda/"
P = pd.read_parquet(E + "pairs15.parquet"); P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
base = [f for f in kept_features(P, E + "out3_15/features_dropped.csv") if not f.startswith("cs_F_")]
pos = P.groupby(level="pair").cumcount().to_numpy()
D = P[(pos % 4 == 0) & P.y_4.notna().to_numpy() & (P.y_4.to_numpy() != 0)]
N = pd.read_parquet(E + "feat8.parquet").reindex(D.index)
FAM = {"SMA": [c for c in N if "sma" in c or "cross" in c], "SR": [c for c in N if c.startswith(("sr_", "round"))],
       "FIB": [c for c in N if "fib_" in c], "CANDLE": [c for c in N if "cdl_" in c], "H2": [c for c in N if c.startswith("h2_") and "cdl_" not in c],
       "RISK": [c for c in N if c.startswith("risk_")]}
X = pd.concat([D[base], N], axis=1).astype("float32")
pairs = sorted(D.index.get_level_values("pair").unique())
X["pair_id"] = pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes
t = D.index.get_level_values("time"); y = D.y_4
pb = pip_bp_table(); cc = np.maximum(1.8 * pb.reindex(list(zip(D.index.get_level_values("pair"), t.year))).to_numpy(), 1.5 * D.spread_bp.to_numpy())
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)
V = {"BASE (EDA03)": base, "BASE+ALL NEW": base + sum(FAM.values(), [])}
V.update({f"BASE+{k}": base + v for k, v in FAM.items()})
rows = []; imp = None
for name, cols in V.items():
    p = pd.Series(np.nan, index=D.index)
    for yr in range(2014, 2024):
        s = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        tr = (t < s - pd.Timedelta(hours=5)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = t.year == yr
        m = lgb.LGBMClassifier(**PARAMS).fit(X.loc[tr, cols + ["pair_id"]], (y[tr] > 0).astype(int), categorical_feature=["pair_id"])
        p[te] = m.predict_proba(X.loc[te, cols + ["pair_id"]])[:, 1]
        if name == "BASE+ALL NEW":
            g = pd.Series(m.booster_.feature_importance("gain"), index=cols + ["pair_id"]); imp = g if imp is None else imp + g
    p.dropna().to_frame("p").assign(y=y.reindex(p.dropna().index)).to_parquet(E + "pred8_" + name.split(" ")[0].replace("+", "_") + ".parquet")
    ok = p.notna().to_numpy(); pp, yy = p[ok].to_numpy(), y[ok].to_numpy()
    conf = np.abs(pp - 0.5); top = conf >= np.quantile(conf, 0.9)
    exp = (2 * pp - 1) * 0.70 * D.atr_bp.to_numpy()[ok]; c = cc[ok]; tr_ = np.abs(exp) > c + 2
    net = np.sign(exp[tr_]) * yy[tr_] - c[tr_]; yrs = pd.Series(net).groupby(t[ok].year[tr_]).mean()
    rows.append({"features": name, "n_feat": len(cols), "AUC": roc_auc_score(yy > 0, pp), "acc_top10": ((pp[top] > .5) == (yy[top] > 0)).mean(),
                 "rule trades/yr": tr_.sum() / 10, "rule net pips (EURUSD eq)": net.mean() * 1.1, "t": net.mean() / net.std() * np.sqrt(len(net)),
                 "yrs+": f"{(yrs > 0).sum()}/10"})
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(E + "out8_model_comparison.csv", index=False)
pd.set_option("display.width", 220); print(R.round(4).to_string(index=False))
fam_of = {c: k for k, v in FAM.items() for c in v}
share = (imp / imp.sum()).groupby(lambda c: fam_of.get(c, "pair_id" if c == "pair_id" else "base")).sum().sort_values(ascending=False)
print("\nshare of model gain by family (BASE+ALL NEW):", share.round(3).to_dict())
print("top new features:", (imp / imp.sum())[[c for c in imp.index if c in fam_of]].sort_values(ascending=False).head(12).round(4).to_dict())
