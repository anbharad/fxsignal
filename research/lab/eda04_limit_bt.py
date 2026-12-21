"""EDA04 — trade the 4h model's confident signals: market vs limit entry, ECN (Dukascopy) vs Capital.com-like quotes.
Confidence threshold for year Y = quantile of |p-0.5| over the previous 12 months of predictions (no look-ahead).
usage: python research/lab/eda04_limit_bt.py <pred.parquet with p,y index (time,pair)> <h> <out_csv>
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import RAW_DIRS, pip_bp_table  # noqa: E402

PRED, H, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
FIN_BP_NIGHT = 150 / 365  # 1.5% p.a. per night held over 22:00 UTC
pr = pd.read_parquet(PRED)
pr = pr[pr.index.get_level_values("time").year >= 2014]
pipbp = pip_bp_table()


def raw(pair):
    out = {}
    for side in ("bid", "ask"):
        fs = sorted(f for d in RAW_DIRS for f in glob.glob(f"{d}/{pair}-h1-{side}-20[12][0-9].csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs])
        df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
        out[side] = df[~df.index.duplicated()].sort_index()
    b, a = out["bid"], out["ask"].reindex(out["bid"].index)
    q = pd.DataFrame({"bc": b.close, "bl": b.low, "bh": b.high, "ac": a.close, "al": a.low, "ah": a.high, "v": b.volume})
    return q[(q.v > 0) & (q.index >= "2013-01-01")].dropna()


trades = []
for pair, g in pr.groupby(level="pair"):
    q = raw(pair)
    g = g.droplevel("pair")
    pos = q.index.get_indexer(g.index)
    g, pos = g[pos >= 0], pos[pos >= 0]
    n = len(q)
    ok = pos + H < n
    g, pos = g[ok], pos[ok]
    s = np.sign(g.p.to_numpy() - 0.5)
    mid = (q.bc + q.ac).to_numpy() / 2
    bc, ac, bl, ah, al, bh = (q[c].to_numpy() for c in ["bc", "ac", "bl", "ah", "al", "bh"])
    midl, midh = (bl + al) / 2, (bh + ah) / 2
    yr = g.index.year
    pb = pipbp.reindex(list(zip([pair] * len(g), yr))).to_numpy()
    spread_rel = (ac[pos] - bc[pos]) / mid[pos]
    hs_cc = np.maximum(1.8 * pb / 1e4, 1.5 * spread_rel) / 2  # Capital.com-like half spread (fraction)
    hrs = g.index.hour.to_numpy()
    nights = ((hrs < 22) & (hrs + H >= 22)).astype(float) + ((hrs >= 22) & (hrs + H >= 46)).astype(float)
    fin = nights * FIN_BP_NIGHT
    ex = pos + H
    res = {}
    # ECN market: long buy ask, sell bid
    res["ECN_market"] = np.where(s > 0, np.log(bc[ex] / ac[pos]), np.log(bc[pos] / ac[ex])) * 1e4
    # ECN limit at own side of the book, valid for the next bar only
    long_fill = al[pos + 1] <= bc[pos]
    short_fill = bh[pos + 1] >= ac[pos]
    fill = np.where(s > 0, long_fill, short_fill)
    r = np.where(s > 0, np.log(bc[ex] / bc[pos]), np.log(ac[pos] / ac[ex])) * 1e4
    res["ECN_limit"] = np.where(fill, r, np.nan)
    # Capital.com-like quotes around mid
    cb, ca = mid * (1 - 0), mid  # placeholders for readability
    hs = hs_cc
    res["CC_market"] = np.where(s > 0, np.log(mid[ex] * (1 - hs) / (mid[pos] * (1 + hs))),
                                np.log(mid[pos] * (1 - hs) / (mid[ex] * (1 + hs)))) * 1e4 - fin
    L_long, L_short = mid[pos] * (1 - hs), mid[pos] * (1 + hs)
    ccfill = np.where(s > 0, midl[pos + 1] * (1 + hs) <= L_long, midh[pos + 1] * (1 - hs) >= L_short)
    rcc = np.where(s > 0, np.log(mid[ex] * (1 - hs) / L_long), np.log(L_short / (mid[ex] * (1 + hs)))) * 1e4 - fin
    res["CC_limit"] = np.where(ccfill, rcc, np.nan)
    T = pd.DataFrame(res, index=g.index)
    T["pair"], T["conf"], T["p"] = pair, np.abs(g.p.to_numpy() - 0.5), g.p.to_numpy()
    trades.append(T)

T = pd.concat(trades).sort_index()
T.to_parquet(OUT.replace(".csv", "_trades.parquet"))
# trailing-12-month confidence thresholds
rows = []
for top in [1.0, 0.10, 0.05, 0.02, 0.01]:
    sel = []
    for yr in range(2015, 2024):
        prev = T[(T.index >= pd.Timestamp(f"{yr - 1}-01-01", tz="UTC")) & (T.index < pd.Timestamp(f"{yr}-01-01", tz="UTC"))]
        thr = prev.conf.quantile(1 - top) if top < 1 else -1
        cur = T[T.index.year == yr]
        sel.append(cur[cur.conf >= thr])
    S = pd.concat(sel)
    for c in ["ECN_market", "ECN_limit", "CC_market", "CC_limit"]:
        x = S[c].dropna()
        by = x.groupby(x.index.year)
        rows.append({"top": f"{top:.0%}", "exec": c, "signals/yr": len(S) / 9, "fill_rate": len(x) / len(S),
                     "trades/yr": len(x) / 9, "hit": (x > 0).mean(), "avg_bp": x.mean(),
                     "sum_bp/yr": by.sum().mean(), "yrs+": f"{(by.sum() > 0).sum()}/9",
                     "worst_yr_bp": by.sum().min(), "best_yr_bp": by.sum().max()})
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(R.round(2).to_string(index=False))
