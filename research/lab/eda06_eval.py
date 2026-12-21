"""EDA06 — classification evaluation of all direction models: confusion matrix, precision/recall/F1, AUC,
log-loss, Brier, calibration. Up = 4h (or h) forward mid return > 0."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, confusion_matrix, f1_score, balanced_accuracy_score
E = "/home/claude/eda/"
M = {}
Y = pd.read_parquet(E + "out3_15/predictions.parquet")
for (h, v), g in Y.groupby(["h", "variant"]):
    M[f"LGBM yearly {v} {h}h"] = g[["p", "y"]]
for h in (4, 24):
    M[f"LGBM monthly {h}h"] = pd.read_parquet(E + f"out4/pred_lgbm_monthly_h{h}.parquet")
    M[f"SGD logistic online {h}h"] = pd.read_parquet(E + f"out4/pred_SGD_logistic_h{h}.parquet")
    M[f"MLP online {h}h"] = pd.read_parquet(E + f"out4/pred_MLP_32x16_h{h}.parquet")
H = pd.read_parquet(E + "out_h02/pred_h02.parquet")
M["H02 HOLDOUT 2024-26 4h"] = H[H.index.get_level_values("time").year >= 2024]
rows, cms, cal = [], {}, {}
for name, d in M.items():
    d = d[(d.y != 0) & d.p.notna()]
    yt = (d.y > 0).astype(int).to_numpy(); p = d.p.clip(1e-6, 1 - 1e-6).to_numpy(); yp = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    conf = np.abs(p - 0.5); top = conf >= np.quantile(conf, 0.9)
    tn2, fp2, fn2, tp2 = confusion_matrix(yt[top], yp[top], labels=[0, 1]).ravel()
    base = yt.mean()
    rows.append({"model": name, "n": len(yt), "share_up": base, "pred_up_share": yp.mean(),
                 "accuracy": (tp + tn) / len(yt), "bal_acc": balanced_accuracy_score(yt, yp),
                 "prec_up": tp / max(tp + fp, 1), "recall_up": tp / max(tp + fn, 1),
                 "prec_down": tn / max(tn + fn, 1), "recall_down": tn / max(tn + fp, 1),
                 "F1_macro": f1_score(yt, yp, average="macro"), "AUC": roc_auc_score(yt, p),
                 "logloss": log_loss(yt, p), "logloss_base": log_loss(yt, np.full(len(yt), base)),
                 "brier": brier_score_loss(yt, p), "brier_base": base * (1 - base),
                 "acc_top10": (tp2 + tn2) / top.sum()})
    cms[name] = (tn, fp, fn, tp, tn2, fp2, fn2, tp2)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal[name] = pd.DataFrame({"p_mean": pd.Series(p).groupby(q).mean(), "up_rate": pd.Series(yt).groupby(q).mean()})
R = pd.DataFrame(rows).set_index("model"); R.to_csv(E + "out4/eval_all.csv")
pd.set_option("display.width", 260)
print(R.round(4).to_string())
print("\nCONFUSION MATRICES  (rows = actual, cols = predicted)  [all bars | top-10% confidence]")
for k in ["LGBM yearly full 1h", "LGBM yearly full 4h", "LGBM monthly 4h", "LGBM yearly full 24h", "MLP online 4h", "H02 HOLDOUT 2024-26 4h"]:
    tn, fp, fn, tp, tn2, fp2, fn2, tp2 = cms[k]
    print(f"\n{k}\n            pred DOWN  pred UP   |  pred DOWN  pred UP\n actual DOWN {tn:9d} {fp:8d}   | {tn2:9d} {fp2:8d}\n actual UP   {fn:9d} {tp:8d}   | {fn2:9d} {tp2:8d}")
print("\nCALIBRATION (decile of predicted P(up): mean predicted vs actual up-rate)")
for k in ["LGBM monthly 4h", "H02 HOLDOUT 2024-26 4h", "MLP online 4h"]:
    print(k); print(cal[k].T.round(3).to_string())
pd.concat(cal, names=["model", "decile"]).to_csv(E + "out4/calibration_all.csv")
