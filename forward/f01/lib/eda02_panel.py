"""EDA02 — build the point-in-time feature panel (research/EDA02_protocol.md).

usage: python research/lab/eda02_panel.py <h1_dir> <fund_dir> <yields_parquet> <v10r_factors_parquet> <out_parquet>
Output: long panel indexed by (time, ccy) with features (P_,X_,V_,T_,M_,D_,R_,F_) and targets (y_1..y_120, a_1..a_120).
Only files dated <= 2023 are read.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import os
H1 = [Path(x) for x in sys.argv[1].split(":")]  # one or more dirs, ":"-separated
FUND = [Path(x) for x in sys.argv[2].split(":")]
YLD, V10, OUT = sys.argv[3], sys.argv[4], sys.argv[5]
YEARS = range(2009, int(os.environ.get("LAST_YEAR", "2023")) + 1)
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
PAIRS = ["eurusd", "gbpusd", "usdjpy", "usdchf", "eurchf", "euraud"]
PAIR_CCY = {"eurusd": ("EUR", "USD"), "gbpusd": ("GBP", "USD"), "usdjpy": ("USD", "JPY"), "usdchf": ("USD", "CHF"),
            "eurchf": ("EUR", "CHF"), "euraud": ("EUR", "AUD")}
OWN_IDX = {"USD": "usa500idxusd", "EUR": "deuidxeur", "GBP": "gbridxgbp", "JPY": "jpnidxjpy", "CHF": "cheidxchf",
           "AUD": "ausidxaud"}
RES_COMMON = ["usa500idxusd", "volidxusd", "xauusd", "coppercmdusd", "brentcmdusd"]


def load(stem, side, bases):
    fr = []
    for y in YEARS:
      for base in bases:
        p = base / f"{stem}-h1-{side}-{y}.csv.gz"
        if p.exists() and p.stat().st_size > 60:
            try:
                fr.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:
                pass
    if not fr:
        return None
    d = pd.concat(fr).drop_duplicates("timestamp")
    d.index = pd.to_datetime(d.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)  # bar close
    return d.drop(columns="timestamp").sort_index()


# ------------------------------------------------------------------ FX prices
mid, spr, vol = {}, {}, {}
for p in PAIRS:
    a, b = load(p, "ask", H1), load(p, "bid", H1)
    d = pd.DataFrame({"a": a.close, "b": b.close, "v": b.volume}).dropna()
    d = d[(d.v > 0) & (d.a >= d.b)]
    mid[p] = (d.a + d.b) / 2
    spr[p] = (d.a - d.b) / mid[p] * 1e4
    vol[p] = d.v
idx = mid["eurusd"].index
for p in ["gbpusd", "usdjpy", "usdchf", "euraud"]:
    idx = idx.intersection(mid[p].index)
import os
CUT = os.environ.get("CUTOFF", "2024-01-01")
idx = idx[idx < CUT]
M = pd.DataFrame({p: mid[p].reindex(idx) for p in PAIRS})
L = np.log(M)
val = pd.DataFrame({"USD": 0.0, "EUR": L.eurusd, "GBP": L.gbpusd, "JPY": -L.usdjpy, "CHF": -L.usdchf,
                    "AUD": L.eurusd - L.euraud}, index=idx)[CCY]
S = val.sub(val.mean(axis=1), axis=0)          # strength (log), cross-sectionally demeaned
dS = S.diff()
T = len(idx)
print("bars", T, idx.min(), idx.max(), flush=True)

F = {}  # name -> DataFrame (T x 6)


def put(name, df):
    F[name] = df.astype("float32")


# ------------------------------------------------------------------ P momentum / reversal
rv_unit = dS.rolling(512, min_periods=200).std()
for k in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    m = S - S.shift(k)
    put(f"P_mom{k}", m * 1e4)
    put(f"P_momz{k}", m / (rv_unit * np.sqrt(k)))

# ------------------------------------------------------------------ X cross-section
for k in [4, 24, 120, 512]:
    put(f"X_rank{k}", (S - S.shift(k)).rank(axis=1))
r24 = (S - S.shift(24)).rank(axis=1)
put("X_rankchg24", r24 - r24.shift(24))

# ------------------------------------------------------------------ V volatility / shape
for k in [8, 32, 128, 512]:
    put(f"V_rv{k}", dS.rolling(k, min_periods=k // 2).std() * 1e4)
put("V_rvratio", F["V_rv32"] / F["V_rv512"])
put("V_volofvol", F["V_rv32"].rolling(512, min_periods=200).std() / F["V_rv512"])
for k in [24, 120, 512]:
    lo, hi = S.rolling(k, min_periods=k // 2).min(), S.rolling(k, min_periods=k // 2).max()
    put(f"V_rangepos{k}", (S - lo) / (hi - lo))
    put(f"V_emadist{k}", (S - S.ewm(span=k, adjust=False).mean()) / (rv_unit * np.sqrt(k)))
put("V_skew128", dS.rolling(128, min_periods=64).skew())
put("V_ac1_128", dS.rolling(128, min_periods=64).corr(dS.shift(1)))
put("V_maxmove24", dS.abs().rolling(24, min_periods=12).max() / rv_unit)

# ------------------------------------------------------------------ T time (same value for all currencies)
def same(x):
    return pd.DataFrame(np.repeat(np.asarray(x, dtype="float32")[:, None], 6, axis=1), index=idx, columns=CCY)


hr, wd = idx.hour, idx.dayofweek
for h in range(24):
    put(f"T_h{h:02d}", same(hr == h))
for w in range(5):
    put(f"T_wd{w}", same(wd == w))
dates = pd.Series(idx.normalize(), index=idx)
ud = pd.Series(sorted(set(dates)))
mon = ud.dt.to_period("M")
last2 = set(ud[mon != mon.shift(-1)]) | set(ud[mon != mon.shift(-2)])
first2 = set(ud[mon != mon.shift(1)]) | set(ud[mon != mon.shift(2)])
put("T_monthend", same(dates.isin(last2)))
put("T_monthstart", same(dates.isin(first2)))
put("T_frilate", same((wd == 4) & (hr >= 16)))
gaph = pd.Series(idx, index=idx).diff().dt.total_seconds().div(3600).fillna(1).to_numpy()
after_break = pd.Series((gaph > 1.5).astype(float), index=idx)
put("T_afterbreak4", same(after_break.rolling(4, min_periods=1).max()))

# ------------------------------------------------------------------ M microstructure
def seasonal_z(x, days=20):
    """z-score vs the same hour-of-day over the previous `days` occurrences (shifted: past only)."""
    s = pd.Series(x.reindex(idx).to_numpy(), index=idx)
    g = s.groupby(idx.hour)
    mu = g.transform(lambda v: v.shift(1).rolling(days, min_periods=10).mean())
    sd = g.transform(lambda v: v.shift(1).rolling(days, min_periods=10).std())
    return (s - mu) / sd


sz = {p: seasonal_z(spr[p]) for p in PAIRS}
vz = {p: seasonal_z(np.log(vol[p])) for p in PAIRS}
sp_c = pd.DataFrame({c: pd.concat([sz[p] for p in PAIRS if c in PAIR_CCY[p]], axis=1).mean(axis=1) for c in CCY})
vl_c = pd.DataFrame({c: pd.concat([vz[p] for p in PAIRS if c in PAIR_CCY[p]], axis=1).mean(axis=1) for c in CCY})
put("M_spreadz", sp_c)
put("M_tickvolz", vl_c)
put("M_tickvolz24", vl_c.rolling(24, min_periods=12).mean())
gap = dS.where(pd.Series(gaph > 1.5, index=idx), 0.0)
put("M_gap", gap * 1e4)
put("M_gap120", gap.rolling(120, min_periods=1).sum() * 1e4)

# ------------------------------------------------------------------ D drivers (same for all currencies)
drv = {}
for f in sorted({x.name.split("-h1")[0] for D in FUND for x in D.glob("*.csv.gz")}):
    d = load(f, "bid", FUND)
    if d is None:
        continue
    c = d.close[d.volume > 0]
    c = c[c.index < CUT]
    drv[f] = np.log(c.reindex(idx.union(c.index)).ffill(limit=3).reindex(idx))
for f, x in drv.items():
    for k in [1, 4, 24, 120]:
        put(f"D_{f}_{k}", same((x - x.shift(k)) * 1e4))
print("drivers", list(drv), flush=True)

# ------------------------------------------------------------------ R mispricing (rolling driver regression residual)
dX = {f: drv[f].diff() for f in drv}
resid = pd.DataFrame(np.nan, index=idx, columns=CCY)
day_id = pd.factorize(idx.normalize())[0]
day_starts = np.r_[0, np.flatnonzero(np.diff(day_id)) + 1]
for c in CCY:
    names = RES_COMMON + ([OWN_IDX[c]] if OWN_IDX[c] not in RES_COMMON else [])
    X = pd.concat([dX[n] for n in names if n in dX], axis=1).fillna(0.0).to_numpy()
    y = dS[c].to_numpy()
    out = np.full(T, np.nan)
    for i, s0 in enumerate(day_starts):
        s1 = day_starts[i + 1] if i + 1 < len(day_starts) else T
        lo = max(0, s0 - 1000)
        if s0 - lo < 600:
            continue
        Xw, yw = X[lo:s0], y[lo:s0]
        ok = np.isfinite(yw) & np.isfinite(Xw).all(axis=1)
        if ok.sum() < 500:
            continue
        A = np.c_[np.ones(ok.sum()), Xw[ok]]
        beta = np.linalg.lstsq(A, yw[ok], rcond=None)[0]
        out[s0:s1] = y[s0:s1] - np.c_[np.ones(s1 - s0), X[s0:s1]] @ beta
    resid[c] = out
for k in [4, 24, 120]:
    put(f"R_resid{k}", resid.rolling(k, min_periods=k // 2).sum() * 1e4)
    put(f"R_residz{k}", resid.rolling(k, min_periods=k // 2).sum() / (resid.rolling(512, min_periods=200).std() * np.sqrt(k)))

# ------------------------------------------------------------------ F macro (daily → hourly, point-in-time)
y2 = pd.read_parquet(YLD)
y2.index = pd.to_datetime(y2.index)
y2 = y2[CCY]
avail = (y2.index + pd.offsets.BDay(2)).tz_localize("UTC")          # known 2 business days later
y2a = pd.DataFrame(y2.to_numpy(), index=avail, columns=CCY)
y2a = y2a[y2a.index < CUT]
y2h = y2a.reindex(idx.union(y2a.index)).ffill().reindex(idx)
rel = y2h.sub(y2h.mean(axis=1), axis=0)
put("F_y2rel", rel)
for k in [5, 20]:
    put(f"F_y2relchg{k}", (rel - rel.shift(24 * k)) * 100)
fac = pd.read_parquet(V10)
for f in ["CB", "2Y", "INF", "RSK", "POS"]:
    w = fac.pivot(index="date", columns="ccy", values=f)[CCY].astype(float)
    w.index = pd.to_datetime(w.index).tz_localize("UTC") + pd.Timedelta(hours=7)
    w = w[w.index < CUT]
    put(f"F_v10_{f}", w.reindex(idx.union(w.index)).ffill(limit=24 * 5).reindex(idx))

# ------------------------------------------------------------------ targets
tg = {}
for h in [1, 4, 24, 120]:
    yh = (S.shift(-h) - S) * 1e4
    tg[f"y_{h}"] = yh.astype("float32")
    tg[f"a_{h}"] = yh.abs().astype("float32")

# ------------------------------------------------------------------ long panel
cols = {k: v.stack(future_stack=True) for k, v in {**F, **tg}.items()}
panel = pd.DataFrame(cols)
panel.index.names = ["time", "ccy"]
panel = panel[panel.index.get_level_values("time") >= "2010-01-01"]
panel.to_parquet(OUT)
print("panel", panel.shape, "features", len(F), flush=True)
