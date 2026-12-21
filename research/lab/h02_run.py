"""H02 — one-shot holdout run (research/H02_4h_model_holdout_preregistration.md).
usage: RAW_DIRS=a:b:c:d python research/lab/h02_run.py <pairs_full.parquet> <features_dropped.csv> <out_dir>
"""
import subprocess, sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import kept_features
warnings.filterwarnings("ignore")
IN, DROPPED, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
H = 4
P = pd.read_parquet(IN)
feats = [f for f in kept_features(P, DROPPED) if not f.startswith("cs_F_")]
pairs = sorted(P.index.get_level_values("pair").unique())
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2)
pos = P.groupby(level="pair").cumcount().to_numpy()
D = P[(pos % H == 0) & P[f"y_{H}"].notna().to_numpy() & (P[f"y_{H}"].to_numpy() != 0)]
t = D.index.get_level_values("time")
X = D[feats].astype("float32"); X["pair_id"] = pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes
y = D[f"y_{H}"]; p_out = pd.Series(np.nan, index=D.index)
DONE = (OUT / "pred_h02.parquet").exists()  # reuse the one-shot predictions if already made
for ms in ([] if DONE else pd.date_range("2023-01-01", "2026-12-01", freq="MS", tz="UTC")):
    me = ms + pd.offsets.MonthBegin(1)
    tr = (t < ms - pd.Timedelta(hours=H + 1)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = (t >= ms) & (t < me)
    if te.sum() == 0: continue
    m = lgb.LGBMClassifier(**PARAMS).fit(X[tr], (y[tr] > 0).astype(int), categorical_feature=["pair_id"])
    p_out[te] = m.predict_proba(X[te])[:, 1]; print(ms.date(), tr.sum(), te.sum(), flush=True)
if DONE:
    pr = pd.read_parquet(OUT / "pred_h02.parquet")
else:
    ok = p_out.notna().to_numpy()
    pr = p_out[ok].to_frame("p").assign(y=y[ok].to_numpy()); pr.to_parquet(OUT / "pred_h02.parquet")
subprocess.run([sys.executable, str(Path(__file__).parent / "eda04_limit_bt.py"), str(OUT / "pred_h02.parquet"), "4",
                str(OUT / "bt_h02.csv")], check=False, capture_output=True)  # its 2015-23 summary table is empty here; trades file is written first
T = pd.read_parquet(OUT / "bt_h02_trades.parquet")
rows = []
for top in (0.02, 0.01):
    S = pd.concat([T[(T.index.year == yr) & (T.conf >= T[T.index.year == yr - 1].conf.quantile(1 - top))] for yr in (2024, 2025, 2026)])
    for lab, col, comm in [("ECN+0.7bp comm (PRIMARY if top2%)", "ECN_market", 0.7), ("ECN raw", "ECN_market", 0.0), ("Capital.com-like", "CC_market", 0.0)]:
        x = S[col] - comm; by = x.groupby(x.index.year).mean()
        rows.append({"top": f"{top:.0%}", "cost": lab, "trades": len(x), "hit": (x > 0).mean(), "avg_bp": x.mean(),
                     "t": x.mean() / x.std() * np.sqrt(len(x)), "2024": by.get(2024), "2025": by.get(2025), "2026": by.get(2026),
                     "yrs+": int((by > 0).sum())})
R = pd.DataFrame(rows); R.to_csv(OUT / "h02_result.csv", index=False)
h = pr[pr.index.get_level_values("time").year >= 2024]
print(f"\nAUC 2024-26: {roc_auc_score(h.y > 0, h.p):.4f}   hit all: {((h.p > 0.5) == (h.y > 0)).mean():.4f}")
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
prim = R.iloc[0]
print("\nPRIMARY:", "PASS" if (prim.avg_bp > 0 and prim.t > 1.65 and prim["yrs+"] >= 2) else "FAIL")
