"""EDA05 — enter only when the expected move in bp beats the cost (exploratory, dev 2014-2023 only).
A) expected bp = (2p-1) x E|move|, E|move| = c x ATR (c fitted on prior years), p from monthly LightGBM classifier
B) expected bp from a LightGBM regression on the 4h return itself (Huber loss), retrained yearly
Trade if |expected bp| > cost + margin. P&L uses real bid/ask from eda04_limit_bt trades (market entry, 4h exit).
"""
import sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import kept_features, pip_bp_table
warnings.filterwarnings("ignore")
E = "/home/claude/eda/"
P = pd.read_parquet(E + "pairs15.parquet"); P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
feats = kept_features(P, E + "out3_15/features_dropped.csv"); pairs = sorted(P.index.get_level_values("pair").unique())
pos = P.groupby(level="pair").cumcount().to_numpy()
D = P[(pos % 4 == 0) & P.y_4.notna().to_numpy()]
t = D.index.get_level_values("time")
X = D[feats].astype("float32"); X["pair_id"] = pd.Categorical(D.index.get_level_values("pair"), categories=pairs).codes
# B) direct regression of the 4h return in bp, yearly walk-forward
reg = pd.Series(np.nan, index=D.index)
for yr in range(2014, 2024):
    s = pd.Timestamp(f"{yr}-01-01", tz="UTC")
    tr = (t < s - pd.Timedelta(hours=5)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = t.year == yr
    yy = D.y_4[tr].clip(-200, 200)
    m = lgb.LGBMRegressor(objective="huber", alpha=15, learning_rate=0.03, n_estimators=300, num_leaves=31,
                          min_child_samples=500, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1, n_jobs=2)
    m.fit(X[tr], yy, categorical_feature=["pair_id"]); reg[te] = m.predict(X[te])
# A) classifier prob x expected size
cls = pd.read_parquet(E + "out4/pred_lgbm_monthly_h4.parquet").p
A = pd.DataFrame({"p": cls}).join(D[["atr_bp", "y_4"]], how="inner")
A["absy"] = A.y_4.abs()
A["c"] = np.nan
for yr in range(2014, 2024):
    prior = (A.index.get_level_values("time").year < yr)
    base = D[(t.year < yr)]
    c = (base.y_4.abs() / base.atr_bp).median()
    A.loc[A.index.get_level_values("time").year == yr, "c"] = c
A["expA"] = (2 * A.p - 1) * A.c * A.atr_bp
A["expB"] = reg.reindex(A.index)
T = pd.read_parquet(E + "out4/limit_bt_monthly_h4_trades.parquet").set_index("pair", append=True)
T.index.names = ["time", "pair"]
J = A.join(T[["ECN_market", "CC_market"]], how="inner")
pb = pip_bp_table()
key = list(zip(J.index.get_level_values("pair"), J.index.get_level_values("time").year))
spread = D.spread_bp.reindex(J.index).to_numpy()
J["cost_ecn"] = spread + 0.7
J["cost_cc"] = np.maximum(1.8 * pb.reindex(key).to_numpy(), 1.5 * spread)
rows = []
for model in ["expA", "expB"]:
    e = J[model]
    for costname, pnlcol, comm in [("ECN+comm", "ECN_market", 0.7), ("Capital.com-like", "CC_market", 0.0)]:
        cost = J["cost_ecn" if comm else "cost_cc"]
        for margin in [0, 1, 2, 4, 8]:
            m = e.abs() > cost + margin
            sig = np.sign(e[m])
            # trades file P&L is for the classifier's direction; flip where model B disagrees
            pnl = J.loc[m, pnlcol] - comm
            if model == "expB":
                same = np.sign(J.loc[m, "p"] - 0.5) == sig
                # opposite direction P&L = -(gross) - 2x spread-ish cost; recompute from mid return
                mid = J.loc[m, "y_4"] * sig
                pnl = mid - cost[m]
            x = pnl
            by = x.groupby(x.index.get_level_values("time").year).mean()
            rows.append({"model": {"expA": "A prob x size", "expB": "B regression"}[model], "cost": costname,
                         "enter if exp > cost +": margin, "trades/yr": len(x) / 10,
                         "avg exp bp": e[m].abs().mean(), "avg real bp": x.mean(),
                         "t": x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan,
                         "yrs+": f"{(by > 0).sum()}/{len(by)}"})
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
R.to_csv(E + "out4/bp_threshold.csv", index=False); print(R.round(2).to_string(index=False))
print("\nexpected vs realised (model B, deciles of predicted bp):")
q = pd.qcut(J.expB, 10, labels=False)
print(pd.DataFrame({"pred_bp": J.expB.groupby(q).mean(), "real_bp": J.y_4.groupby(q).mean()}).round(2).T.to_string())
