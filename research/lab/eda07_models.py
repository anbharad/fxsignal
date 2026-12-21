"""EDA07 — model-family comparison on the EDA03 15-pair 4h dataset (dev 2014-2023, yearly walk-forward, purge 5h).
Same features, same labels, same splits for every model. Metrics: AUC, accuracy, top-10% accuracy, log-loss, and the
EDA05 trading rule (enter if expected bp > Capital.com-like cost + 2 bp).
usage: python research/lab/eda07_models.py <pairs15.parquet> <features_dropped.csv> <out_dir> [model,model,...]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC
sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import kept_features, pip_bp_table
warnings.filterwarnings("ignore")
IN, DROPPED, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
ALL = ["logistic", "naive_bayes", "knn", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "lightgbm",
       "xgboost", "catboost", "mlp"]
WANT = sys.argv[4].split(",") if len(sys.argv) > 4 else ALL
H = 4
import pyarrow.parquet as pq
cols = [c for c in pq.read_schema(IN).names if c not in ("time", "pair")]
P = pd.read_parquet(IN)
P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
feats = kept_features(P, DROPPED)
pos = P.groupby(level="pair").cumcount().to_numpy()
D = P[(pos % H == 0) & P.y_4.notna().to_numpy() & (P.y_4.to_numpy() != 0)]
del P
t = D.index.get_level_values("time"); pairs = sorted(D.index.get_level_values("pair").unique())
Xraw = D[feats].astype("float32")
pair_oh = pd.get_dummies(pd.Categorical(D.index.get_level_values("pair"), categories=pairs)).to_numpy(np.float32)
y = (D.y_4 > 0).astype(int).to_numpy(); ret = D.y_4.to_numpy(); atr = D.atr_bp.to_numpy()
pb = pip_bp_table()
cc = np.maximum(1.8 * pb.reindex(list(zip(D.index.get_level_values("pair"), t.year))).to_numpy(), 1.5 * D.spread_bp.to_numpy())


def make(name):
    return {
        "logistic": lambda: LogisticRegression(C=0.05, max_iter=300),
        "naive_bayes": lambda: GaussianNB(),
        "knn": lambda: KNeighborsClassifier(n_neighbors=300, n_jobs=2),
        "linear_svm": lambda: CalibratedClassifierCV(LinearSVC(C=0.01, dual=False), cv=3),
        "rbf_svm": lambda: CalibratedClassifierCV(SVC(C=1.0, gamma="scale"), cv=3),
        "random_forest": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=300, max_features="sqrt",
                                                        max_samples=0.3, n_jobs=2, random_state=0),
        "extra_trees": lambda: ExtraTreesClassifier(n_estimators=150, min_samples_leaf=300, max_features="sqrt",
                                                    bootstrap=True, max_samples=0.3, n_jobs=2, random_state=0),
        "lightgbm": lambda: lgb.LGBMClassifier(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31,
                                               min_child_samples=500, subsample=0.7, subsample_freq=1,
                                               colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2),
        "xgboost": lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, min_child_weight=200,
                                             subsample=0.7, colsample_bytree=0.7, reg_lambda=5.0, tree_method="hist",
                                             n_jobs=2, verbosity=0),
        "catboost": lambda: CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, l2_leaf_reg=5, verbose=0,
                                               thread_count=2, random_seed=0),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=5e-4, batch_size=512,
                                     early_stopping=True, max_iter=30, random_state=0),
    }[name]()


SUBSAMPLE = {"knn": 60000, "rbf_svm": 15000, "linear_svm": 120000}
TREES = {"random_forest", "extra_trees", "lightgbm", "xgboost", "catboost"}
for name in WANT:
    t0 = time.time(); p_out = np.full(len(D), np.nan)
    for yr in range(2014, 2024):
        s = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        tr = np.where((t < s - pd.Timedelta(hours=H + 1)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")))[0]
        te = np.where(t.year == yr)[0]
        med = Xraw.iloc[tr].median(); sd = Xraw.iloc[tr].std().replace(0, 1)
        if name in TREES:
            Xtr = np.hstack([Xraw.iloc[tr].fillna(med).to_numpy(), pair_oh[tr]]); Xte = np.hstack([Xraw.iloc[te].fillna(med).to_numpy(), pair_oh[te]])
        else:
            Z = lambda idx: np.hstack([((Xraw.iloc[idx] - med) / sd).clip(-5, 5).fillna(0).to_numpy(np.float32), pair_oh[idx]])
            Xtr, Xte = Z(tr), Z(te)
        ytr = y[tr]
        if name in SUBSAMPLE and len(tr) > SUBSAMPLE[name]:
            k = np.random.default_rng(yr).choice(len(tr), SUBSAMPLE[name], replace=False); Xtr, ytr = Xtr[k], ytr[k]
        m = make(name); m.fit(Xtr, ytr); p_out[te] = m.predict_proba(Xte)[:, 1]
    pd.DataFrame({"p": p_out, "y": ret}, index=D.index).dropna().to_parquet(OUT / f"pred_{name}.parquet")
    print(f"{name} done in {time.time() - t0:.0f}s", flush=True)

# ---------------- evaluation (also includes an average ensemble of whatever exists)
preds = {f.stem[5:]: pd.read_parquet(f).p for f in sorted(OUT.glob("pred_*.parquet")) if f.stem != "pred_ensemble"}
ens_members = [k for k in ["logistic", "lightgbm", "xgboost", "catboost", "mlp"] if k in preds]
if len(ens_members) >= 3:
    preds["ensemble_avg"] = pd.concat([preds[k] for k in ens_members], axis=1).mean(axis=1)
idx = D.index
rows = []
for name, p in preds.items():
    p = p.reindex(idx).to_numpy(); ok = ~np.isnan(p)
    pp, yy, rr, aa, cost, yr = np.clip(p[ok], 1e-6, 1 - 1e-6), y[ok], ret[ok], atr[ok], cc[ok], t.year[ok]
    conf = np.abs(pp - 0.5); top = conf >= np.quantile(conf, 0.9)
    # rule A: expected bp = (2p-1) * c * ATR, c from prior years
    c = np.array([np.median(np.abs(ret[(t.year < Y)]) / atr[(t.year < Y)]) for Y in yr]) if False else None
    cy = {Y: np.nanmedian(np.abs(ret[t.year < Y]) / atr[t.year < Y]) for Y in range(2014, 2024)}
    exp = (2 * pp - 1) * np.array([cy[Y] for Y in yr]) * aa
    trade = np.abs(exp) > cost + 2
    pnl = np.sign(exp[trade]) * rr[trade] - cost[trade]
    by = pd.Series(pnl).groupby(yr[trade]).mean()
    rows.append({"model": name, "AUC": roc_auc_score(yy, pp), "accuracy": ((pp > 0.5) == yy).mean(),
                 "pred_up_share": (pp > 0.5).mean(), "acc_top10": ((pp[top] > 0.5) == yy[top]).mean(),
                 "logloss": log_loss(yy, pp), "rule_trades/yr": trade.sum() / 10,
                 "rule_net_bp": pnl.mean() if len(pnl) else np.nan,
                 "rule_t": pnl.mean() / pnl.std() * np.sqrt(len(pnl)) if len(pnl) > 2 else np.nan,
                 "rule_yrs+": f"{(by > 0).sum()}/{len(by)}"})
R = pd.DataFrame(rows).sort_values("AUC", ascending=False)
R.to_csv(OUT / "model_comparison.csv", index=False)
pd.set_option("display.width", 220); print(R.round(4).to_string(index=False))
