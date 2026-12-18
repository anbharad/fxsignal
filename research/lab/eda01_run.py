"""EDA01 — what in our data predicts FX moves, at which horizon, and is it bigger than costs?
DEV years 2013-2020 only (TEST 2021-23 and HOLDOUT 2024-26 untouched).
usage: python research/lab/eda01_run.py <h1_dir> <driver_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

H1, DRV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
PAIRS = ["eurusd", "gbpusd", "usdjpy", "usdchf", "eurchf", "euraud"]
PIP = {"usdjpy": 0.01}
YEARS = range(2012, 2021)
HZ = [1, 4, 24, 120]
CC_EXTRA_PIPS = 0.6 + 0.2   # Capital.com markup 0.3/side + ~0.1/side slippage
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(str(s))


def load(path_glob_fn, years):
    fr = []
    for y in years:
        p = path_glob_fn(y)
        if p.exists():
            fr.append(pd.read_csv(p))
    d = pd.concat(fr)
    d["time"] = pd.to_datetime(d.timestamp, unit="ms", utc=True)
    return d.set_index("time").drop(columns="timestamp")


px = {}
for p in PAIRS:
    a = load(lambda y: H1 / f"{p}-h1-ask-{y}.csv.gz", YEARS)
    b = load(lambda y: H1 / f"{p}-h1-bid-{y}.csv.gz", YEARS)
    d = pd.DataFrame({"mid": (a.close + b.close) / 2, "spr": a.close - b.close,
                      "hi": (a.high + b.high) / 2, "lo": (a.low + b.low) / 2, "vol": b.volume}).dropna()
    d = d[d.vol > 0]
    px[p] = d

drv = {}
for f in sorted({x.name.split("-h1")[0] for x in DRV.glob("*.csv.gz")}):
    try:
        d = load(lambda y: DRV / f"{f}-h1-bid-{y}.csv.gz", YEARS)
        drv[f] = d.close[d.volume > 0]
    except ValueError:
        pass


def ic_table(feats, horizons, step_by_h=True):
    """mean Spearman IC over pair-years (DEV 2013-20), t-stat over pair-years."""
    rows = []
    for name, fn in feats.items():
        for h in horizons:
            ics = []
            for p, d in px.items():
                r = np.log(d.mid)
                fwd = r.shift(-h) - r
                x = fn(p, d)
                df = pd.DataFrame({"x": x, "y": fwd}).dropna()
                df = df[(df.index >= "2013-01-01") & (df.index < "2021-01-01")]
                df = df.iloc[:: (h if step_by_h else 1)]
                for _, g in df.groupby(df.index.year):
                    if len(g) > 30 and g.x.std() > 0:
                        ics.append(spearmanr(g.x, g.y)[0])
            ics = np.array(ics)
            rows.append({"feature": name, "h": h, "IC": ics.mean(), "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)),
                         "pos_share": (ics > 0).mean(), "n": len(ics)})
    return pd.DataFrame(rows)


# ---------------- A. cost hurdle ----------------
log("A. COST HURDLE (DEV 2013-20): typical move vs Capital.com round-trip cost")
rowsA = []
for h in HZ:
    for p, d in px.items():
        d2 = d[(d.index >= "2013-01-01") & (d.index < "2021-01-01")]
        pip = PIP.get(p, 0.0001)
        mv = (d2.mid.shift(-h) - d2.mid).abs().iloc[::h] / pip
        cost = d2.spr.median() / pip + CC_EXTRA_PIPS
        rowsA.append({"h": h, "pair": p, "median_move_pips": mv.median(), "std_move_pips": (d2.mid.shift(-h) - d2.mid).iloc[::h].std() / pip,
                      "cost_pips": cost})
A = pd.DataFrame(rowsA)
A["cost_%_of_std"] = 100 * A.cost_pips / A.std_move_pips
# break-even IC: top-third trade edge ~ IC * 1.09 * std  >= cost
A["breakeven_IC"] = A.cost_pips / (1.09 * A.std_move_pips)
Ag = A.groupby("h")[["median_move_pips", "std_move_pips", "cost_pips", "cost_%_of_std", "breakeven_IC"]].mean().round(3)
log(Ag.to_string())
A.to_csv(OUT / "A_cost_hurdle.csv", index=False)

# ---------------- B. direction predictability from price ----------------
log("\nB. DIRECTION: Spearman IC of past-price features vs forward return (mean over 48 pair-years)")


def pastret(k):
    return lambda p, d: np.log(d.mid).diff(k)


def zdist(k):
    return lambda p, d: (d.mid - d.mid.rolling(k).mean()) / d.mid.rolling(k).std()


def rng_pos(k):
    return lambda p, d: (d.mid - d.lo.rolling(k).min()) / (d.hi.rolling(k).max() - d.lo.rolling(k).min())


featsB = {"ret_1h": pastret(1), "ret_4h": pastret(4), "ret_24h": pastret(24), "ret_120h": pastret(120),
          "ret_480h(20d)": pastret(480), "ret_1500h(~3m)": pastret(1500),
          "z_vs_20d_mean": zdist(480), "pos_in_5d_range": rng_pos(120)}
B = ic_table(featsB, HZ)
log(B.pivot(index="feature", columns="h", values="IC").round(4).to_string())
log("t-stats:")
log(B.pivot(index="feature", columns="h", values="t").round(1).to_string())
B.to_csv(OUT / "B_price_ic.csv", index=False)

# ---------------- C. direction predictability from market drivers ----------------
log("\nC. DIRECTION: IC of past 24h driver change vs forward pair return (h=4,24,120)")
featsC = {}
for name, s in drv.items():
    def mk(s=s):
        lr = np.log(s)
        return lambda p, d: (lr.diff(24)).reindex(d.index, method="ffill")
    featsC[f"{name}_chg24h"] = mk()
C = ic_table(featsC, [4, 24, 120])
pv = C.pivot(index="feature", columns="h", values="IC")
# per-pair sign differs (USD base vs quote), so report |IC| per pair averaged
log("(signed IC pooled over pairs can cancel; per-pair absolute IC below)")
rowsC = []
for name, fn in featsC.items():
    for h in [4, 24, 120]:
        for p, d in px.items():
            r = np.log(d.mid)
            df = pd.DataFrame({"x": fn(p, d), "y": r.shift(-h) - r}).dropna()
            df = df[(df.index >= "2013-01-01") & (df.index < "2021-01-01")].iloc[::h]
            yrs = [spearmanr(g.x, g.y)[0] for _, g in df.groupby(df.index.year) if len(g) > 30]
            if len(yrs) >= 3:
                yrs = np.array(yrs)
                rowsC.append({"driver": name, "h": h, "pair": p, "IC": yrs.mean(), "same_sign_years": max((yrs > 0).mean(), (yrs < 0).mean()), "n_years": len(yrs)})
C2 = pd.DataFrame(rowsC)
best = C2.assign(absIC=C2.IC.abs()).sort_values("absIC", ascending=False).head(12)
log(best.round(3).to_string(index=False))
log(f"share of driver x pair x horizon cells with |IC| >= 0.05: {(C2.IC.abs() >= 0.05).mean():.1%} of {len(C2)}")
C2.to_csv(OUT / "C_driver_ic.csv", index=False)

# same-hour (DESCRIBE) for contrast
rowsCd = []
for name, s in drv.items():
    lr = np.log(s)
    for p, d in px.items():
        x = lr.diff(4).reindex(d.index, method="ffill")
        y = np.log(d.mid).diff(4)
        df = pd.DataFrame({"x": x, "y": y}).dropna()
        df = df[(df.index >= "2013-01-01") & (df.index < "2021-01-01")].iloc[::4]
        if len(df) > 200:
            rowsCd.append({"driver": name, "pair": p, "IC_same_window": spearmanr(df.x, df.y)[0]})
Cd = pd.DataFrame(rowsCd)
log("\nC'. SAME-WINDOW (describe) |IC| — drivers vs pair move in the same 4h: top 8")
log(Cd.assign(a=Cd.IC_same_window.abs()).sort_values("a", ascending=False).head(8).drop(columns="a").round(3).to_string(index=False))

# ---------------- D. volatility predictability ----------------
log("\nD. SIZE OF MOVE: IC of past realised vol vs future |return|")
featsD = {"rv_24h": lambda p, d: np.log(d.mid).diff().abs().rolling(24).mean(),
          "rv_120h": lambda p, d: np.log(d.mid).diff().abs().rolling(120).mean()}
rowsD = []
for name, fn in featsD.items():
    for h in HZ:
        ics = []
        for p, d in px.items():
            r = np.log(d.mid)
            df = pd.DataFrame({"x": fn(p, d), "y": (r.shift(-h) - r).abs()}).dropna()
            df = df[(df.index >= "2013-01-01") & (df.index < "2021-01-01")].iloc[::h]
            ics += [spearmanr(g.x, g.y)[0] for _, g in df.groupby(df.index.year) if len(g) > 30]
        rowsD.append({"feature": name, "h": h, "IC": np.mean(ics), "pos_share": np.mean(np.array(ics) > 0)})
D = pd.DataFrame(rowsD)
log(D.pivot(index="feature", columns="h", values="IC").round(3).to_string())
# hour-of-day volatility profile
hv = []
for p, d in px.items():
    d2 = d[(d.index >= "2013-01-01") & (d.index < "2021-01-01")]
    a = np.log(d2.mid).diff().abs()
    hv.append(a.groupby(a.index.tz_convert("Europe/Berlin").hour).mean() / a.mean())
HV = pd.concat(hv, axis=1).mean(axis=1).round(2)
log("hour-of-day |move| vs average (Berlin): " + ", ".join(f"{h}h {v}" for h, v in HV.items()))
D.to_csv(OUT / "D_vol_ic.csv", index=False)
HV.to_csv(OUT / "D_hour_profile.csv")

# ---------------- E. regime stability ----------------
log("\nE. REGIMES: 24h-momentum IC at h=24 by year (does trend/mean-reversion flip?)")
rowsE = []
for p, d in px.items():
    r = np.log(d.mid)
    df = pd.DataFrame({"x": r.diff(24), "y": r.shift(-24) - r}).dropna()
    df = df[(df.index >= "2013-01-01") & (df.index < "2021-01-01")].iloc[::24]
    for y, g in df.groupby(df.index.year):
        rowsE.append({"pair": p, "year": y, "IC": spearmanr(g.x, g.y)[0]})
E = pd.DataFrame(rowsE).pivot(index="pair", columns="year", values="IC").round(3)
log(E.to_string())
E.to_csv(OUT / "E_regimes.csv")

# day-of-week drift
log("\nF. CALENDAR DRIFT: mean 24h return by weekday (bp), pooled")
dw = []
for p, d in px.items():
    d2 = d[(d.index >= "2013-01-01") & (d.index < "2021-01-01")]
    r = np.log(d2.mid).diff() * 1e4
    dw.append(r.groupby(r.index.dayofweek).sum() / r.groupby(r.index.dayofweek).apply(lambda s: s.index.normalize().nunique()))
log(pd.concat(dw, axis=1, keys=PAIRS).round(2).to_string())

(OUT / "eda01_result.txt").write_text("\n".join(lines))
