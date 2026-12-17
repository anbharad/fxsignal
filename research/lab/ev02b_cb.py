"""EV02b: central-bank follow-through check, de-duplicated (one decision per bank per day; window from first to last
CB item that day), per bank, per year, longer holds, after costs. usage: python ev02b_cb.py <fx_h1_dir> <cal_csv> OUT"""
import sys, runpy
from pathlib import Path
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "/tmp/ev02_tmp.txt", sys.argv[3]]
OUT = sys.argv[4]
g = runpy.run_path(str(Path(__file__).with_name("ev02_run.py")))
c, S, SI, T, CCY = g["c"], g["S"], g["SI"], g["T"], g["CCY"]
lines = []
def log(s=""):
    print(s, flush=True); lines.append(s)
cb = c[c.high & c.cb].copy()
cb["day"] = cb.utc.dt.tz_convert("Europe/Berlin").dt.date
d = cb.groupby(["Currency", "day"]).agg(t_first=("t", "min"), t_last=("t", "max"), ci=("ci", "first"),
                                        utc=("utc", "min"), items=("Event", "nunique")).reset_index()
d = d[d.t_last + 121 < T]
t0, t1, ci = d.t_first.to_numpy() - 2, d.t_last.to_numpy() + 1, d.ci.to_numpy()
d["win"] = S[t1, ci] - S[t0, ci]
H = (4, 24, 48, 120)
for h in H:
    d[f"f{h}"] = np.sign(d.win) * (S[t1 + h, ci] - S[t1, ci])
log(f"De-duplicated central-bank decision days 2013..2025-03: {len(d)} (was {len(cb)} calendar rows)")
log("Follow-through in the direction of the decision-window move (bp, entry 1-2h after the last CB item):")
def row(e, lab):
    s = [f"  {lab:22} n={len(e):4}"]
    for h in H:
        x = e[f"f{h}"]; s.append(f"{h:3}h {x.mean():+6.2f} (t {x.mean() / (x.std() / np.sqrt(len(x))):+4.1f})")
    yrs = e.f24.groupby(e.utc.dt.year).mean()
    s.append(f"| 24h >0 {(yrs > 0).sum()}/{len(yrs)} yrs, win {np.mean(e.f24 > 0):.0%}")
    log(" ".join(s))
row(d, "ALL banks")
for cc in CCY:
    row(d[d.Currency == cc], cc)
big = d[d.win.abs() > d.win.abs().median()]
row(big, "bigger-half reactions")
row(d[d.win.abs() <= d.win.abs().median()], "smaller-half reactions")
log("  per year, ALL banks, 24h bp: " + ", ".join(f"{y}:{v:+.1f}" for y, v in d.f24.groupby(d.utc.dt.year).mean().items()))
# cost: Capital.com round trip ~4.3 bp + overnight financing ~0.41 bp/day (1.5% p.a.)
log("\nRule: trade with the decision-day move after the window, hold H hours; net of 4.3 bp + 0.41 bp/night")
for h in (24, 48, 120):
    for lab, e in [("all", d), ("bigger half", big)]:
        net = e[f"f{h}"] - 4.3 - 0.41 * (h / 24)
        log(f"  hold {h:3}h {lab:11}: trades {len(e):4} ({len(e) / 12.25:.0f}/yr) gross {e[f'f{h}'].mean():+5.2f} net {net.mean():+5.2f} bp"
            f" | yrs net>0 {(net.groupby(e.utc.dt.year).mean() > 0).sum()}/13 | boot 5% {np.percentile([np.random.default_rng(i).choice(net.to_numpy(), len(net)).mean() for i in range(2000)], 5):+.2f}")
# random-day baseline: same clock windows on random non-CB days, same procedure
rng = np.random.default_rng(7)
bt = []
for _ in range(200):
    tt = rng.integers(200, T - 130, len(d)); cc = rng.integers(0, 6, len(d))
    w = S[tt + 1, cc] - S[tt - 2, cc]
    bt.append((np.sign(w) * (S[tt + 25, cc] - S[tt + 1, cc])).mean())
log(f"\nRandom-hour baseline (same procedure, random times): 24h mean {np.mean(bt):+.2f} bp, 95% range "
    f"[{np.percentile(bt, 2.5):+.2f}, {np.percentile(bt, 97.5):+.2f}]")
Path(OUT).write_text("\n".join(lines))
