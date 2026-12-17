"""Robustness checks for the H4 SMA crossover result (exploratory)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech
import t_run
H1 = sys.argv[1]
T = pd.read_csv("reports/sma/sma_h4_result.trades.csv.gz"); T["t_entry"] = pd.to_datetime(T.t_entry, utc=True)
for v in ("SMA 50/100", "SMA 50/200"):
    g = T[(T.strategy == v) & T.filt_ok]
    r = g.R_gross.sort_values(ascending=False)
    print(f"\n{v} filtered n={len(g)} gross {g.R_gross.mean():+.4f} | without top 5 trades {r.iloc[5:].mean():+.4f} | without top 1% {r.iloc[int(len(r)*.01):].mean():+.4f} | top trade {r.iloc[0]:.1f}R")
    print("  by pair:", g.groupby("pair").R_gross.agg(["count", "mean"]).round(3).to_dict("index"))
    print("  by year:", g.groupby(g.t_entry.dt.year).R_gross.mean().round(2).to_dict())
    a = T[T.strategy == v]
    vol_only = a[~(a.index.isin(g.index))]
    print(f"  filtered-out trades gross {vol_only.R_gross.mean():+.4f} (n={len(vol_only)})")

# neighbouring settings + random-timing baseline (enter in the trend direction at random bars, same exits/filters)
_rs, _rr = tech.run_strategy, tech.run_random
tech.run_strategy = lambda *a: _rs(*a, 180)
bars, arr = {}, {}
for p in tech.PAIRS:
    b = tech.build_bars(tech.load_h1(H1, p), p); bars[p], arr[p] = b, t_run.arrays(b)
filt = {}
for p in tech.PAIRS:
    b = bars[p]; A = tech.atr(b.h4["high"], b.h4["low"], b.h4["close"], 14)
    pct = (A / b.h4["close"]).rolling(500, min_periods=100).rank(pct=True).to_numpy()
    hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
    ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
    sr = np.full(len(b.h4), np.nan); sr[:-1] = ratio[b.h4_h1_start[1:]]
    filt[p] = ~((pct > 0.80) | (sr > 1.2))
def spec(f, s):
    def mk(name, b):
        c = b.h4["close"]; fa, sl = c.rolling(f).mean(), c.rolling(s).mean()
        up = ((fa > sl) & (fa.shift(1) <= sl.shift(1))).fillna(False).to_numpy() & filt[b.pair]
        dn = ((fa < sl) & (fa.shift(1) >= sl.shift(1))).fillna(False).to_numpy() & filt[b.pair]
        n = len(c)
        return tech.Spec(up, dn, np.full(n, np.inf), np.full(n, -np.inf), 2.5, (fa < sl).fillna(False).to_numpy(),
                         (fa > sl).fillna(False).to_numpy(), 0, 0.0, 0.0)
    return mk
print("\nNeighbouring settings (filters on, gross R/trade, n):")
grid = {}
for f in (30, 40, 50, 60, 70):
    for s in (80, 100, 120, 150, 200):
        if f >= s: continue
        tech.make_spec = spec(f, s)
        tr = pd.concat([t_run.trades_for(p, bars[p], arr[p], "x") for p in tech.PAIRS], ignore_index=True)
        tr = tr[pd.to_datetime(tr.t_entry, utc=True) < "2024-01-01"]
        net = (tr.R_gross - tr.cost_cfd_R - 2 * 0.3 * np.where(tr.pair.str.endswith("JPY"), 0.01, 0.0001) / tr.R)
        grid[(f, s)] = (tr.R_gross.mean(), net.mean(), len(tr))
tab = pd.DataFrame({s: {f: f"{grid[(f, s)][0]:+.3f} / {grid[(f, s)][1]:+.3f}" for f in (30, 40, 50, 60, 70) if (f, s) in grid}
                    for s in (80, 100, 120, 150, 200)})
print("rows = fast SMA, cols = slow SMA; cell = gross / Capital.com net R per trade")
print(tab.to_string())
pos = sum(1 for v in grid.values() if v[1] > 0)
print(f"settings net-positive at Capital.com: {pos} of {len(grid)}")
# random-timing baseline for 50/100
tech.make_spec = spec(50, 100)
real = pd.concat([t_run.trades_for(p, bars[p], arr[p], "x") for p in tech.PAIRS], ignore_index=True)
real = real[pd.to_datetime(real.t_entry, utc=True) < "2024-01-01"]
rng = np.random.default_rng(7); base = []
for _ in range(300):
    tot = cnt = 0
    for p in tech.PAIRS:
        n_p = (real.pair == p).sum(); b = bars[p]; A = arr[p]; c = b.h4["close"]
        fa, sl = c.rolling(50).mean().to_numpy(), c.rolling(100).mean().to_numpy()
        tt = pd.DatetimeIndex(b.h4["t_open"].values).tz_localize("UTC")
        ok = np.flatnonzero(filt[p] & ~np.isnan(sl) & (tt >= "2010-01-01") & (tt < "2023-12-01"))
        ts = rng.choice(ok, n_p).astype(np.int64); ds = np.where(fa[ts] > sl[ts], 1, -1).astype(np.int64)
        ex_l, ex_s = (fa < sl), (fa > sl)
        rr = _rr(ts, ds, 2.5, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"], A["h1s"], A["h1e"], A["mo"], A["mh"], A["ml"],
                 ex_l, ex_s, 0, 0.0, 0.0, 180)
        rr = rr[~np.isnan(rr)]; tot += rr.sum(); cnt += len(rr)
    base.append(tot / cnt)
print(f"\nSMA 50/100 real gross {real.R_gross.mean():+.4f} vs random-timing (enter in trend direction at random bars): "
      f"median {np.median(base):+.4f}, p95 {np.percentile(base, 95):+.4f}, share >= real {np.mean(np.array(base) >= real.R_gross.mean()):.2f}")
