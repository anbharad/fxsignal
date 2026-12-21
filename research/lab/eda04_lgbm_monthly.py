"""EDA04 — LightGBM retrained every month on all outcomes known so far (expanding window, purge h+1 hours).
usage: python research/lab/eda04_lgbm_monthly.py <pairs15.parquet> <features_dropped.csv> <out_dir> [h=4,24]
"""
import sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import kept_features, pip_bp_table, retail_cost, summarize
warnings.filterwarnings("ignore")
IN, DROPPED, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
HZ = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4,24").split(",")]
OUT.mkdir(parents=True, exist_ok=True)
P = pd.read_parquet(IN); P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
feats = kept_features(P, DROPPED); pairs = sorted(P.index.get_level_values("pair").unique())
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2)
pipbp = pip_bp_table(); res = []
for h in HZ:
    pos = P.groupby(level="pair").cumcount().to_numpy()
    D = P[(pos % h == 0) & P[f"y_{h}"].notna().to_numpy() & (P[f"y_{h}"].to_numpy() != 0)]
    t = D.index.get_level_values("time")
    X = D[feats].astype("float32"); X["pair_id"] = pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes
    y = D[f"y_{h}"]; p_out = pd.Series(np.nan, index=D.index)
    for ms in pd.date_range("2014-01-01", "2023-12-01", freq="MS", tz="UTC"):
        me = ms + pd.offsets.MonthBegin(1)
        tr = (t < ms - pd.Timedelta(hours=h + 1)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = (t >= ms) & (t < me)
        m = lgb.LGBMClassifier(**PARAMS).fit(X[tr], (y[tr] > 0).astype(int), categorical_feature=["pair_id"])
        p_out[te] = m.predict_proba(X[te])[:, 1]
        print(h, ms.date(), flush=True)
    ok = p_out.notna().to_numpy()
    p_out[ok].to_frame("p").assign(y=y[ok].to_numpy()).to_parquet(OUT / f"pred_lgbm_monthly_h{h}.parquet")
    s = summarize(p_out[ok], y[ok], D.spread_bp[ok], retail_cost(D.index[ok], D.spread_bp[ok], pipbp), t[ok].year)
    s["h"], s["model"] = h, "LGBM_monthly"; res.append(s)
R = pd.DataFrame(res).set_index(["h", "model"]); R.to_csv(OUT / "lgbm_monthly_summary.csv")
pd.set_option("display.width", 250); print(R.round(4).to_string())
