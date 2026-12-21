"""EDA02 — univariate screen (research/EDA02_protocol.md).
usage: python research/lab/eda02_screen.py <panel.parquet> <out_dir> [period: dev|cmp]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PANEL, OUT = sys.argv[1], Path(sys.argv[2])
PERIOD = sys.argv[3] if len(sys.argv) > 3 else "dev"
OUT.mkdir(parents=True, exist_ok=True)
YRS = {"dev": (2013, 2020), "cmp": (2021, 2023)}[PERIOD]
HZ = [1, 4, 24, 120]
HURDLE_IC = {1: 0.12, 4: 0.06, 24: 0.024, 120: 0.011}
COST_BP = 2.5

P = pd.read_parquet(PANEL)
feat = [c for c in P.columns if not c.startswith(("y_", "a_"))]
t = P.index.get_level_values("time")
P = P[(t.year >= YRS[0]) & (t.year <= YRS[1])]
times = P.index.get_level_values("time").unique().sort_values()
pos = pd.Series(np.arange(len(times)), index=times)
binary = [c for c in feat if set(np.unique(P[c].dropna().to_numpy()[:5000])) <= {0.0, 1.0}]


def screen(target_prefix):
    rows, yearly = [], []
    for h in HZ:
        keep = pos.loc[P.index.get_level_values("time")].to_numpy() % h == 0
        D = P[keep]
        y = D[f"{target_prefix}_{h}"]
        grp = [D.index.get_level_values("ccy"), D.index.get_level_values("time").year]
        ic_cy = {}
        q_acc = {f: [] for f in feat}
        for (c, yr), g in D.groupby(grp):
            g = g[g[f"{target_prefix}_{h}"].notna()]
            if len(g) < 40:
                continue
            yr_rank = g[f"{target_prefix}_{h}"].rank()
            R = g[feat].rank()
            ic_cy[(c, yr)] = R.corrwith(yr_rank)
            if target_prefix == "y":
                yy = g[f"{target_prefix}_{h}"]
                for f in feat:
                    x = g[f]
                    ok = x.notna()
                    if ok.sum() < 40 or x[ok].nunique() < 2:
                        continue
                    if f in binary:
                        q_acc[f].append((yy[ok][x[ok] == 0].mean(), np.nan, np.nan, np.nan, yy[ok][x[ok] == 1].mean()))
                    else:
                        try:
                            qb = pd.qcut(x[ok].rank(method="first"), 5, labels=False)
                        except ValueError:
                            continue
                        m = yy[ok].groupby(qb).mean()
                        q_acc[f].append(tuple(m.reindex(range(5)).to_numpy()))
        IC = pd.DataFrame(ic_cy).T  # (ccy, year) x feat
        IC.index.names = ["ccy", "year"]
        ICy = IC.groupby(level="year").mean()
        for f in feat:
            v = ICy[f].dropna()
            cyv = IC[f].dropna()
            if len(v) < 3:
                continue
            m = v.mean()
            tt = m / (v.std(ddof=1) / np.sqrt(len(v))) if v.std(ddof=1) > 0 else 0.0
            p = 2 * stats.t.sf(abs(tt), len(v) - 1)
            row = {"feature": f, "family": f.split("_")[0], "h": h, "IC": m, "t_year": tt, "p": p, "n_years": len(v),
                   "sign_share": float((np.sign(v) == np.sign(m)).mean()),
                   "t_ccyyear": cyv.mean() / (cyv.std(ddof=1) / np.sqrt(len(cyv))) if len(cyv) > 2 else np.nan,
                   "ccy_same_sign": int((np.sign(IC[f].groupby(level='ccy').mean()) == np.sign(m)).sum())}
            if target_prefix == "y" and q_acc[f]:
                q = np.nanmean(np.array(q_acc[f], dtype=float), axis=0)
                row.update({f"Q{i+1}": q[i] for i in range(5)})
                row["Q5_Q1"] = q[4] - q[0]
                row["binary"] = f in binary
            rows.append(row)
            yearly.append({"feature": f, "h": h, **{int(k): float(x) for k, x in v.items()}})
    res = pd.DataFrame(rows)
    # Benjamini–Hochberg over all tests of this target
    pv = res["p"].to_numpy()
    o = np.argsort(pv)
    q = np.empty_like(pv)
    ranked = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    q[o] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    res["q_BH"] = q
    return res, pd.DataFrame(yearly)


dirn, dir_year = screen("y")
dirn["hurdle_IC"] = dirn["h"].map(HURDLE_IC)
dirn["econ"] = (dirn["IC"].abs() >= dirn["hurdle_IC"]) | (dirn["Q5_Q1"].abs() >= COST_BP)
dirn["stable"] = dirn["sign_share"] >= 0.75
dirn["survivor"] = (dirn["q_BH"] < 0.10) & dirn["stable"] & dirn["econ"]
dirn.to_csv(OUT / f"screen_direction_{PERIOD}.csv", index=False)
dir_year.to_csv(OUT / f"screen_direction_yearly_{PERIOD}.csv", index=False)
size, size_year = screen("a")
size.to_csv(OUT / f"screen_size_{PERIOD}.csv", index=False)

pd.set_option("display.width", 220)
print(f"=== DIRECTION ({PERIOD} {YRS}) — tests {len(dirn)}, FDR q<0.10: {(dirn.q_BH < 0.10).sum()}, "
      f"stable: {dirn.stable.sum()}, econ: {dirn.econ.sum()}, SURVIVORS: {dirn.survivor.sum()}")
cols = ["feature", "h", "IC", "t_year", "q_BH", "sign_share", "ccy_same_sign", "Q1", "Q5", "Q5_Q1", "hurdle_IC", "econ", "survivor"]
print(dirn.sort_values("t_year", key=abs, ascending=False)[cols].head(40).round(4).to_string(index=False))
print("\nBest |IC| per family and horizon:")
best = dirn.loc[dirn.groupby(["family", "h"])["IC"].apply(lambda s: s.abs().idxmax())]
print(best[["family", "h", "feature", "IC", "t_year", "q_BH", "hurdle_IC"]].round(4).to_string(index=False))
print(f"\n=== SIZE (|move|) — FDR q<0.10: {(size.q_BH < 0.10).sum()} of {len(size)}")
print(size.sort_values("IC", key=abs, ascending=False)[["feature", "h", "IC", "t_year", "q_BH", "sign_share"]].head(15).round(3).to_string(index=False))
