"""Exploratory (rulebook parked): T1, T3, T6 exactly as pre-registered (original exits), no filters, 2010-2023.
Adds a EUR 1,500 account simulation: risk 1% of current equity per trade, trades applied in exit order."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech
import t_run

DATA, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rows = []
for p in tech.PAIRS:
    b = tech.build_bars(tech.load_h1(DATA, p), p); A = t_run.arrays(b)
    for s in ("T1", "T3", "T6"):
        rows.append(t_run.trades_for(p, b, A, s))
tr = pd.concat(rows, ignore_index=True)
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True); tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)
tr = tr[tr.t_entry < "2024-01-01"]
tr.to_csv(OUT / "trades.csv.gz", index=False)

def acct(g, col, start=1500.0, risk=0.01):
    g = g.sort_values("t_exit"); eq = start; path = []
    for r in g[col].to_numpy():
        eq *= 1 + risk * r; path.append(eq)
    path = np.array(path); dd = (path / np.maximum.accumulate(np.r_[start, path])[1:] - 1).min() if len(path) else 0
    yrs = 14.0
    return eq, (eq / start) ** (1 / yrs) - 1, dd

def show(name, g):
    w = g.R_gross > 0
    eg, cg, dg = acct(g, "R_gross"); en, cn, dn = acct(g, "R_cfd")
    print(f"{name:10} n {len(g):5} ({len(g)/14:.0f}/yr) win {w.mean():.0%} avgwin {g.R_gross[w].mean():.2f}R avgloss {-g.R_gross[~w].mean():.2f}R "
          f"| R/trade gross {g.R_gross.mean():+.3f} net {g.R_cfd.mean():+.3f} "
          f"| EUR1,500 -> gross {eg:,.0f} ({cg:+.1%}/yr, maxDD {dg:.0%}) net {en:,.0f} ({cn:+.1%}/yr, maxDD {dn:.0%})")
for s in ("T1", "T3", "T6"):
    show(s, tr[tr.strategy == s])
show("ALL 3", tr)
print("\nR per trade by year (gross / net):")
y = tr.assign(yr=tr.t_entry.dt.year).pivot_table(index="yr", columns="strategy", values=["R_gross", "R_cfd"], aggfunc="mean").round(3)
print(y.to_string())
print("\nby pair (gross R/trade):")
print(tr.pivot_table(index="pair", columns="strategy", values="R_gross", aggfunc="mean").round(3).to_string())
