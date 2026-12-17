"""FS2 (exploratory): 'fundamental strength' per 1h and 4h window, built from everything learned so far.
Inputs per currency (all point-in-time):
  MARKET drivers  - own bond future (T-Bond / Bund / Gilt), own equity index, global risk (VIX, US500, gold) x safe-haven
                    weight, copper+Brent (AUD), dollar index (USD)            [Dukascopy H1]
  CALENDAR        - sum of own high-impact surprise z released in the window, own central-bank event in window,
                    own high-impact event scheduled in the NEXT window (known in advance)   [Forex Factory CSV]
  PRICE + TIME    - own strength moves over 1/2/4/8/24/120h, Berlin hour, weekday
Two jobs:
  DESCRIBE  which currency is fundamentally strong in the window that just closed (explains, not a forecast)
  PREDICT   which currency will be strong in the NEXT window
Walk-forward LightGBM, retrained each January, tested 2015 .. 2025-03 (calendar ends 2025-04-07).
usage: python research/lab/fs2_run.py <fx_h1_dir> <fund_dir> <calendar_csv> OUT_TXT"""
import glob
import gzip
import io
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech, calendar_ff  # noqa: E402

H1, FD, CAL, OUT = sys.argv[1:5]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
HAVEN = {"JPY": 1.0, "CHF": 1.0, "USD": 0.5, "EUR": 0.0, "GBP": -0.5, "AUD": -1.0}
BOND = {"USD": "ustbondtrusd", "EUR": "bundtreur", "GBP": "ukgilttrgbp"}
EQ = {"USD": "usa500idxusd", "EUR": "deuidxeur", "GBP": "gbridxgbp", "JPY": "jpnidxjpy", "CHF": "cheidxchf",
      "AUD": "ausidxaud"}
END = pd.Timestamp("2025-04-01", tz="UTC")
PAIRS = list(combinations(range(6), 2))
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------- strength index
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2013-01-01") & (L.index < END)]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
T = len(SI)
loc = SI.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(SI.index.year)


# ---------------- market drivers
def load_inst(inst):
    parts = []
    for f in sorted(glob.glob(f"{FD}/{inst}-h1-bid-*.csv*")):
        b = gzip.open(f, "rb").read() if f.endswith(".gz") else open(f, "rb").read()
        if len(b) > 50:
            parts.append(pd.read_csv(io.BytesIO(b)))
    d = pd.concat(parts).drop_duplicates("timestamp").sort_values("timestamp")
    d = d[d.volume > 0] if "volume" in d else d
    s = pd.Series(np.log(d.close.to_numpy()), index=pd.to_datetime(d.timestamp, unit="ms", utc=True))
    return s.reindex(SI.index.union(s.index)).ffill(limit=3).reindex(SI.index)


DRV = {i: load_inst(i) for i in set(BOND.values()) | set(EQ.values()) |
       {"volidxusd", "xauusd", "brentcmdusd", "coppercmdusd", "dollaridxusd"}}


def chg(inst, k, lag=0):
    return (DRV[inst].shift(lag) - DRV[inst].shift(lag + k)) * 1e4


def drivers(k, lag=0):
    f = {}
    ball = pd.DataFrame({c: chg(BOND[c], k, lag) for c in BOND})
    f["bond"] = pd.DataFrame({c: ball[c] if c in BOND else np.nan for c in CCY})
    f["bond_rel"] = f["bond"].sub(ball.mean(axis=1), axis=0)
    eq = pd.DataFrame({c: chg(EQ[c], k, lag) for c in CCY})
    f["eq_rel"] = eq.sub(eq.mean(axis=1), axis=0)
    vix, spx, gold = chg("volidxusd", k, lag), chg("usa500idxusd", k, lag), chg("xauusd", k, lag)
    for n, s in (("vix_h", vix), ("spx_h", spx), ("gold_h", gold)):
        f[n] = pd.DataFrame({c: s * HAVEN[c] for c in CCY})
    comm = (chg("coppercmdusd", k, lag) + chg("brentcmdusd", k, lag)) / 2
    dxy = chg("dollaridxusd", k, lag)
    f["comm"] = pd.DataFrame({c: comm if c == "AUD" else 0.0 * comm for c in CCY})
    f["dxy"] = pd.DataFrame({c: dxy if c == "USD" else 0.0 * dxy for c in CCY})
    return {f"{n}{k}": v for n, v in f.items()}


# ---------------- calendar
cal = calendar_ff.load(CAL)
cal = cal[(cal.utc >= SI.index[0]) & (cal.utc < END)].copy()
cal["t"] = SI.index.searchsorted(cal.utc.dt.floor("h"))
cal = cal[cal.t < T]
cal["ci"] = cal.Currency.map({c: i for i, c in enumerate(CCY)})
zbar = np.zeros((T, 6))
cbbar = np.zeros((T, 6))
hibar = np.zeros((T, 6))
zz = cal[cal.high & cal.z.notna()]
np.add.at(zbar, (zz.t.to_numpy(), zz.ci.to_numpy()), zz.z.to_numpy())
cc = cal[cal.high & cal.cb]
cbbar[cc.t.to_numpy(), cc.ci.to_numpy()] = 1
hh = cal[cal.high]
hibar[hh.t.to_numpy(), hh.ci.to_numpy()] = 1


def roll(a, k, lag=0):                       # sum over bars (t-lag-k, t-lag]
    return pd.DataFrame(a).shift(lag).rolling(k, min_periods=1).sum().to_numpy()


def fwd(a, k):                               # any in bars (t, t+k]  (scheduled events, known in advance)
    return pd.DataFrame(a[::-1]).rolling(k, min_periods=1).sum().to_numpy()[::-1][np.r_[1:T, T - 1]] > 0


def calendar_feats(k, lag=0):
    return {f"cal_z{k}": roll(zbar, k, lag), f"cal_cb{k}": roll(cbbar, k, lag)}


clean = {f"m{j}": (SI - SI.shift(j)).to_numpy() for j in (1, 2, 4, 8, 24, 120)}


def frame(feats, y):
    rows = []
    for k, c in enumerate(CCY):
        d = pd.DataFrame({n: (v[c].to_numpy() if isinstance(v, pd.DataFrame) else v[:, k]) for n, v in feats.items()})
        d["hour"], d["wday"], d["year"], d["t"], d["ci"], d["y"] = HOUR, WDAY, YEAR, np.arange(T), k, y[:, k]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def walk(D, fe, H):
    P = np.full((T, 6), np.nan)
    D = D.dropna(subset=["y"])
    for yr in range(2015, 2026):
        cut = SI.index.searchsorted(pd.Timestamp(f"{yr}-01-01", tz="UTC")) - H
        tr, te = D[(D.year < yr) & (D.t < cut)], D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-50 * np.sqrt(H), 50 * np.sqrt(H)))
        P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    return P


def score(P, A, label, sel=None):
    ok = (YEAR >= 2015) & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    if sel is not None:
        ok &= sel
    p, a = P[ok], A[ok]
    i = np.arange(len(p))
    pr = np.mean([np.mean(np.sign(p[:, x] - p[:, y]) == np.sign(a[:, x] - a[:, y])) for x, y in PAIRS])
    ra = a.argsort(1).argsort(1)[i, p.argmax(1)]
    yrs = pd.Series(a[i, p.argmax(1)] - a[i, p.argmin(1)]).groupby(YEAR[ok]).mean()
    log(f"  {label:44} n={ok.sum():6} corr {np.corrcoef(p.ravel(), a.ravel())[0, 1]:+.3f} | pairs right {pr:.1%} | "
        f"#1 right {np.mean(ra == 5):.1%} | strongest-weakest {(a[i, p.argmax(1)] - a[i, p.argmin(1)]).mean():+6.2f} bp "
        f"| yrs>0 {(yrs > 0).sum()}/{len(yrs)}")


log(f"FS2 — data {SI.index[0].date()} .. {SI.index[-1].date()}, tested 2015 .. 2025-03; calendar high-impact events "
    f"{int(cal.high.sum())}, with surprise {int(zz.shape[0])}")
TIME = ["hour", "wday"]
for H in (1, 4):
    log(f"\n===== {H}h window =====")
    # DESCRIBE the window that just closed
    A = (SI - SI.shift(H)).to_numpy()
    dm, dc = drivers(H), calendar_feats(H)
    D = frame({**dm, **dc}, A)
    log("DESCRIBE (which currency is fundamentally strong in the window that just closed; explains, not tradable)")
    score(walk(D, list(dm) + TIME, H), A, "market drivers")
    score(walk(D, list(dc) + TIME, H), A, "calendar surprises only")
    Pd = walk(D, list(dm) + list(dc) + TIME, H)
    score(Pd, A, "market drivers + calendar")
    evw = roll(hibar, H).max(1) > 0
    score(Pd, A, "  ... only windows with a high-impact release", evw)
    score(Pd, A, "  ... only windows without one", ~evw)
    # PREDICT the next window
    Y = (SI.shift(-H) - SI).to_numpy()
    pm = {**drivers(1), **drivers(4), **drivers(24)}
    pc = {**calendar_feats(H), **calendar_feats(24), f"next_ev{H}": fwd(hibar, H).astype(float),
          f"next_cb{H}": fwd(cbbar, H).astype(float)}
    Dp = frame({**clean, **pm, **pc}, Y)
    log(f"PREDICT (which currency will be strong in the NEXT {H}h)")
    base = list(clean) + TIME
    score(walk(Dp, base, H), Y, "price moves + time (RANK01 baseline)")
    score(walk(Dp, base + list(pm), H), Y, "+ market drivers")
    score(walk(Dp, base + list(pm) + list(pc), H), Y, "+ market drivers + calendar")
    score(walk(Dp, list(pc) + TIME, H), Y, "calendar + time only")
Path(OUT).write_text("\n".join(lines))
