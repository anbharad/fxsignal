"""EDA03 — pair correlation, feature pruning and walk-forward LightGBM direction model (exploratory).
usage: python research/lab/eda03_model.py <pairs.parquet> <out_dir> [variants=full,no_smc,smc_only] [horizons=1,4,24]
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

IN, OUT = sys.argv[1], Path(sys.argv[2])
VARIANTS = (sys.argv[3] if len(sys.argv) > 3 else "full").split(",")
HZ = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,4,24").split(",")]
OUT.mkdir(parents=True, exist_ok=True)
TEST_YEARS = range(2014, 2024)
P = pd.read_parquet(IN)
P = P[P.index.get_level_values("time") < pd.Timestamp("2024-01-01", tz="UTC")]
time = P.index.get_level_values("time")
pair = P.index.get_level_values("pair")
pairs = sorted(pair.unique())
print("pairs:", len(pairs), pairs)

# 1) pair return correlation (daily, 2010-2020) and greedy de-correlated subset
dr = P["ret1_bp"].unstack("pair").resample("1D").sum(min_count=1).dropna(how="all")
C = dr[dr.index.year <= 2020].corr()
C.round(2).to_csv(OUT / "pair_corr.csv")
order = C.abs().mean().sort_values().index.tolist()
keep_pairs = []
for p in order:
    if all(abs(C.loc[p, q]) < 0.6 for q in keep_pairs):
        keep_pairs.append(p)
print("\nPair |corr| matrix (daily returns 2010-2020):\n", C.round(2).to_string())
print("De-correlated subset (|rho|<0.6):", keep_pairs)

# 2) feature pruning on 2010-2013 only (before any test year): drop |spearman|>0.9 duplicates
feat_all = [c for c in P.columns if not c.startswith("y_")]
S = P.loc[time.year <= 2013, feat_all].sample(200000, random_state=0) if (time.year <= 2013).sum() > 200000 else P.loc[time.year <= 2013, feat_all]
R = S.rank().corr().abs()
cover = S.notna().mean()
feats, dropped = [], {}
for f in sorted(feat_all, key=lambda x: -cover[x]):
    hit = [g for g in feats if R.loc[f, g] > 0.9]
    if hit:
        dropped[f] = hit[0]
    else:
        feats.append(f)
pd.Series(dropped, name="kept_instead").to_csv(OUT / "features_dropped.csv")
print(f"\nFeatures: {len(feat_all)} -> {len(feats)} after |rho|>0.9 pruning; dropped:", dropped)


def family(f):
    if f.startswith("smc_"): return "SMC_H1"
    if f.startswith(("h4_smc", "d1_smc")): return "SMC_HTF"
    if f.startswith(("h4_", "d1_")): return "HTF_indicators"
    if f.startswith("cs_"): return "ccy_strength/fund"
    if f.startswith(("vol_", "obv", "mfi", "cmf", "vwap")): return "tick_volume"
    if f.startswith("spread"): return "spread"
    if f in ("hour", "wday"): return "time"
    if f.startswith("ret"): return "returns"
    return "indicators"


FAM = {f: family(f) for f in feats}
X_all = P[feats].astype("float32")
X_all["pair_id"] = pd.Categorical(pair, categories=pairs).codes
pos_in_pair = P.groupby(level="pair").cumcount().to_numpy()
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2)


def cols_for(variant):
    if variant == "full": return feats + ["pair_id"]
    if variant == "no_smc": return [f for f in feats if not FAM[f].startswith("SMC")] + ["pair_id"]
    if variant == "no_macro": return [f for f in feats if not f.startswith("cs_F_")] + ["pair_id"]
    if variant == "smc_only": return [f for f in feats if FAM[f].startswith("SMC")] + ["pair_id"]
    raise ValueError(variant)


preds, imps = [], []
for h in HZ:
    y = P[f"y_{h}"]
    step = (pos_in_pair % h == 0) if h > 1 else np.ones(len(P), bool)
    ok = step & y.notna().to_numpy() & (y.to_numpy() != 0)
    for v in VARIANTS:
        cols = cols_for(v)
        for yr in TEST_YEARS:
            start = pd.Timestamp(f"{yr}-01-01", tz="UTC")
            tr = ok & (time < start - pd.Timedelta(hours=h + 1)) & (time >= pd.Timestamp("2010-03-01", tz="UTC"))
            te = ok & (time.year == yr)
            if h == 1:  # thin the 1h training set for speed
                tr = tr & (pos_in_pair % 2 == 0)
            mdl = lgb.LGBMClassifier(**PARAMS)
            mdl.fit(X_all.loc[tr, cols], (y[tr] > 0).astype(int), categorical_feature=["pair_id"])
            p = mdl.predict_proba(X_all.loc[te, cols])[:, 1]
            preds.append(pd.DataFrame({"h": h, "variant": v, "year": yr, "p": p, "y": y[te].to_numpy(),
                                       "spread": P.loc[te, "spread_bp"].to_numpy(),
                                       "revsig": -np.sign(P.loc[te, f"ret{min(h, 24) if h != 1 else 1}_bp"].to_numpy())},
                                      index=P.index[te]))
            if v == "full":
                imps.append(pd.Series(mdl.booster_.feature_importance("gain"), index=cols, name=(h, yr)))
            print(f"h={h} {v} {yr} train={tr.sum()} test={te.sum()} auc={roc_auc_score(y[te] > 0, p):.4f}", flush=True)

D = pd.concat(preds)
D.to_parquet(OUT / "predictions.parquet")
if imps:
    I = pd.concat(imps, axis=1)
    I.to_csv(OUT / "importance_gain.csv")


def summary(d):
    up = d.y > 0
    conf = (d.p - 0.5).abs()
    top = conf >= conf.quantile(0.9)
    sig = np.sign(d.p - 0.5)
    return pd.Series({
        "n": len(d), "AUC": roc_auc_score(up, d.p), "hit_all": ((sig > 0) == up).mean(),
        "hit_top10": ((sig[top] > 0) == up[top]).mean(),
        "gross_bp_all": (sig * d.y).mean(), "gross_bp_top10": (sig[top] * d.y[top]).mean(),
        "spread_bp": d.spread.mean(),
        "net_bp_top10": (sig[top] * d.y[top]).mean() - d.spread[top].mean(),
        "naive_reversal_hit": ((d.revsig > 0) == up)[d.revsig != 0].mean()})


pd.set_option("display.width", 220)
S1 = D.groupby(["h", "variant"]).apply(summary)
S1.to_csv(OUT / "summary.csv")
print("\n=== Walk-forward 2014-2023, all pairs ===\n", S1.round(4).to_string())
S2 = D[D.index.get_level_values("pair").isin(keep_pairs)].groupby(["h", "variant"]).apply(summary)
print("\n=== De-correlated pairs only ===\n", S2.round(4).to_string())
S3 = D[D.variant == "full"].groupby(["h", "year"]).apply(summary)[["AUC", "hit_top10", "net_bp_top10"]]
S3.to_csv(OUT / "by_year.csv")
print("\n=== Full model by year ===\n", S3.unstack("h").round(3).to_string())
S4 = D[D.variant == "full"].groupby(["h", D[D.variant == "full"].index.get_level_values("pair")]).apply(summary)[["AUC", "hit_top10", "gross_bp_top10", "spread_bp", "net_bp_top10"]]
S4.to_csv(OUT / "by_pair.csv")
print("\n=== Full model by pair ===\n", S4.round(3).to_string())
if imps:
    fam = I.groupby(lambda c: FAM.get(c, "pair_id")).sum()
    fam = (fam / fam.sum()).T.groupby(level=0).mean().T
    print("\n=== Share of gain by family (avg over years) ===\n", fam.round(3).to_string())
    top = (I / I.sum()).T.groupby(level=0).mean().T
    for h in HZ:
        print(f"\nTop 15 features h={h}:\n", top[h].sort_values(ascending=False).head(15).round(4).to_string())
