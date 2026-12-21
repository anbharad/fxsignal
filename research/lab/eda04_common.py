"""Shared helpers for EDA04 (exploratory)."""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAW_DIRS = os.environ.get("RAW_DIRS", "/home/claude/eda/data-h1/out/h1:/home/claude/eda/data-x/out/h1").split(":")


def pip_bp_table():
    """Mean close per pair-year -> bp value of one pip."""
    rows = []
    for d in RAW_DIRS:
        for f in glob.glob(f"{d}/*-h1-bid-20*.csv*"):
            if os.path.getsize(f) < 60:
                continue
            p, yr = os.path.basename(f).split("-")[0], int(os.path.basename(f).split("-")[3][:4])
            c = pd.read_csv(f, usecols=["close"]).close.mean()
            rows.append((p, yr, (0.01 if "jpy" in p else 0.0001) / c * 1e4))
    return pd.DataFrame(rows, columns=["pair", "year", "pip_bp"]).set_index(["pair", "year"]).pip_bp


def retail_cost(index, spread_bp, pipbp):
    """Capital.com-like round trip: max(1.8 pips, 1.5 x Dukascopy spread)."""
    key = list(zip(index.get_level_values("pair"), index.get_level_values("time").year))
    pb = pipbp.reindex(key).to_numpy()
    return np.maximum(1.8 * pb, 1.5 * np.asarray(spread_bp))


def kept_features(P, dropped_csv):
    dropped = set(pd.read_csv(dropped_csv, index_col=0).index)
    return [c for c in P.columns if not c.startswith("y_") and c not in dropped]


def summarize(p, y, spread, cc, year):
    p, y, spread, cc, year = map(np.asarray, (p, y, spread, cc, year))
    up = y > 0
    sig = np.sign(p - 0.5)
    r = sig * y
    conf = np.abs(p - 0.5)
    out = {"n": len(y), "AUC": roc_auc_score(up, p), "hit_all": ((sig > 0) == up).mean()}
    for q, lab in [(0.9, "10"), (0.98, "2"), (0.99, "1")]:
        m = conf >= np.quantile(conf, q)
        net = r[m] - cc[m]
        yrs = pd.Series(net).groupby(year[m]).mean()
        out.update({f"hit_top{lab}": ((sig[m] > 0) == up[m]).mean(), f"gross_top{lab}": r[m].mean(),
                    f"netCC_top{lab}": net.mean(), f"yrs+_top{lab}": int((yrs > 0).sum())})
    return pd.Series(out)
