"""FS-1h (exploratory): fundamental currency strength per hour from intraday market drivers (free Dukascopy H1).
Drivers per currency: own bond future (USD T-Bond, EUR Bund, GBP Long Gilt; none for JPY/CHF/AUD), own equity index
(US500, Germany 40, FTSE 100, Japan 225, Swiss 20, Australia 200), global risk (VIX, US500, gold) signed by a fixed
safe-haven weight, commodities (copper, Brent) for AUD only, US Dollar Index for USD only.
Part 1 DESCRIBE: same-hour currency move vs same-hour driver moves (walk-forward LightGBM + linear check).
Part 2 PREDICT: next-hour currency move; CLEAN+TIME (8 inputs, quick-test winner) vs CLEAN+TIME+DRIVERS (lagged).
Walk-forward: retrain every January on earlier years; tested 2015-2026 (drivers start 2013; Bund 2016, Gilt 2018).
usage: python research/lab/fs1h_run.py <fx_h1_dir> <fund_dir> OUT_TXT"""
import glob
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1, FD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
HAVEN = {"JPY": 1.0, "CHF": 1.0, "USD": 0.5, "EUR": 0.0, "GBP": -0.5, "AUD": -1.0}
BOND = {"USD": "ustbondtrusd", "EUR": "bundtreur", "GBP": "ukgilttrgbp"}
EQ = {"USD": "usa500idxusd", "EUR": "deuidxeur", "GBP": "gbridxgbp", "JPY": "jpnidxjpy", "CHF": "cheidxchf",
      "AUD": "ausidxaud"}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------- FX currency strength index
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2013-01-01")]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
loc = L.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(L.index.year)
T = len(L)


# ---------------- drivers
def load_inst(inst):
    files = sorted(glob.glob(f"{FD}/{inst}-h1-bid-*.csv*"))
    parts = []
    for f in files:
        b = gzip.open(f, "rb").read() if f.endswith(".gz") else open(f, "rb").read()
        if len(b) < 50:
            continue
        parts.append(pd.read_csv(io.BytesIO(b)))
    if not parts:
        return None
    d = pd.concat(parts).drop_duplicates("timestamp").sort_values("timestamp")
    if "volume" in d:
        d = d[d.volume > 0]
    s = pd.Series(np.log(d.close.to_numpy()), index=pd.to_datetime(d.timestamp, unit="ms", utc=True))
    return s


DRV = {}
for inst in sorted(set(BOND.values()) | set(EQ.values()) | {"volidxusd", "xauusd", "brentcmdusd", "coppercmdusd",
                                                             "dollaridxusd"}):
    s = load_inst(inst)
    if s is None:
        log(f"  driver {inst}: NO DATA")
        continue
    DRV[inst] = s.reindex(L.index.union(s.index)).ffill(limit=3).reindex(L.index)
    log(f"  driver {inst:14} {s.index[0].date()} .. {s.index[-1].date()} | coverage of FX hours since start "
        f"{DRV[inst][DRV[inst].index >= s.index[0]].notna().mean():.0%}")


def chg(inst, k):
    if inst not in DRV:
        return pd.Series(np.nan, index=L.index)
    return (DRV[inst] - DRV[inst].shift(k)) * 1e4


def driver_feats(k):
    """per-currency driver moves over the last k hours (bp), as DataFrames [time x ccy]"""
    f = {}
    bond_all = pd.DataFrame({c: chg(BOND[c], k) for c in BOND})
    f[f"bond{k}"] = pd.DataFrame({c: (bond_all[c] if c in BOND else np.nan) for c in CCY})
    f[f"bond_rel{k}"] = f[f"bond{k}"].sub(bond_all.mean(axis=1), axis=0)
    eq_all = pd.DataFrame({c: chg(EQ[c], k) for c in CCY})
    f[f"eq{k}"] = eq_all
    f[f"eq_rel{k}"] = eq_all.sub(eq_all.mean(axis=1), axis=0)
    vix, spx, gold = chg("volidxusd", k), chg("usa500idxusd", k), chg("xauusd", k)
    f[f"vix_h{k}"] = pd.DataFrame({c: vix * HAVEN[c] for c in CCY})
    f[f"spx_h{k}"] = pd.DataFrame({c: spx * HAVEN[c] for c in CCY})
    f[f"gold_h{k}"] = pd.DataFrame({c: gold * HAVEN[c] for c in CCY})
    cu, oil, dxy = chg("coppercmdusd", k), chg("brentcmdusd", k), chg("dollaridxusd", k)
    f[f"comm{k}"] = pd.DataFrame({c: (cu + oil) / 2 if c == "AUD" else 0.0 * cu for c in CCY})
    f[f"dxy{k}"] = pd.DataFrame({c: dxy if c == "USD" else 0.0 * dxy for c in CCY})
    return f


def to_long(feats, target):
    rows = []
    for j, c in enumerate(CCY):
        d = pd.DataFrame({k: v[c].to_numpy() for k, v in feats.items()})
        d["hour"], d["wday"], d["year"], d["t"], d["ci"] = HOUR, WDAY, YEAR, np.arange(T), j
        d["y"] = target[c].to_numpy()
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def walk(D, fe, years=range(2015, 2027)):
    pred = np.full((T, 6), np.nan)
    D = D.dropna(subset=["y"])
    for yr in years:
        tr, te = D[D.year < yr], D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-50, 50))
        pred[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    return pred


def score(pred, actual, label):
    ok = (YEAR >= 2015) & ~np.isnan(pred).any(1) & ~np.isnan(actual).any(1)
    P, A = pred[ok], actual[ok]
    i = np.arange(len(P))
    top, bot = P.argmax(1), P.argmin(1)
    corr = np.corrcoef(P.ravel(), A.ravel())[0, 1]
    # did the predicted #1 actually rank #1 / top-2 among the 6?
    rank_top = (A.argsort(1).argsort(1)[i, top])          # 5 = actually strongest
    by_year = pd.Series(A[i, top] - A[i, bot]).groupby(YEAR[ok]).mean()
    log(f"  {label:34} corr {corr:+.3f} | predicted #1 up {(A[i, top] > 0).mean():.1%} | was actually #1 "
        f"{(rank_top == 5).mean():.1%} (top-2 {(rank_top >= 4).mean():.1%}) | strongest-minus-weakest "
        f"{(A[i, top] - A[i, bot]).mean():+.2f} bp | years > 0: {(by_year > 0).sum()}/{len(by_year)}")


# ---------------- Part 1: DESCRIBE (same hour)
same = driver_feats(1)
D1 = to_long(same, SI - SI.shift(1))
FE_D = list(same.keys())
log("\nPart 1 - DESCRIBE: which currency is strong THIS hour, from this hour's driver moves (not tradable)")
p_desc = walk(D1, FE_D)
score(p_desc, (SI - SI.shift(1)).to_numpy(), "drivers -> same-hour strength")
for k in (4, 24):
    f = driver_feats(k)
    Dk = to_long(f, SI - SI.shift(k))
    score(walk(Dk, list(f.keys())), (SI - SI.shift(k)).to_numpy(), f"drivers -> same {k}h strength")
# simple linear read-out (pooled OLS on standardised same-hour moves, 2015-2026) for interpretation
lin = D1[(D1.year >= 2015)].dropna(subset=["y"])
xs = ["bond_rel1", "eq_rel1", "vix_h1", "spx_h1", "gold_h1", "comm1", "dxy1"]
Z = lin[xs].fillna(0.0)
Z = (Z - Z.mean()) / Z.std()
beta = np.linalg.lstsq(np.c_[Z.to_numpy(), np.ones(len(Z))], lin.y.to_numpy(), rcond=None)[0][:-1]
log("  linear read-out (bp of currency move per 1 standard deviation of the driver this hour): " +
    ", ".join(f"{x} {b:+.2f}" for x, b in zip(xs, beta)))

# ---------------- Part 2: PREDICT next hour
clean = {f"m{k}": SI - SI.shift(k) for k in (1, 2, 4, 8, 24, 120)}
drv = {}
for k in (1, 4, 24):
    drv.update(driver_feats(k))
NEXT = SI.shift(-1) - SI
D2 = to_long({**clean, **drv}, NEXT)
CLEAN = list(clean.keys()) + ["hour", "wday"]
DRVF = list(drv.keys())
log("\nPart 2 - PREDICT: next-hour strength (walk-forward 2015-2026)")
p_clean = walk(D2, CLEAN)
score(p_clean, NEXT.to_numpy(), f"CLEAN+TIME ({len(CLEAN)} inputs)")
p_all = walk(D2, CLEAN + DRVF)
score(p_all, NEXT.to_numpy(), f"CLEAN+TIME+DRIVERS ({len(CLEAN + DRVF)} inputs)")
p_drv = walk(D2, DRVF + ["hour", "wday"])
score(p_drv, NEXT.to_numpy(), f"DRIVERS+TIME only ({len(DRVF) + 2} inputs)")
Path(OUT).write_text("\n".join(lines))
