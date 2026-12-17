"""Exploratory: T1 + T3 (original exits, no filters), EUR 10k compounding, risk R% of equity per trade,
at most N positions open at once (extra signals skipped). Reports equity, CAGR, max DD, peak leverage, yearly path.
usage: python tools/tx_run2.py reports/TX/trades.csv.gz RISK MAX_OPEN"""
import sys
import numpy as np, pandas as pd
tr = pd.read_csv(sys.argv[1]); RISK = float(sys.argv[2]); MAXO = int(sys.argv[3]); START = 10000.0
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True); tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)
tr = tr[tr.strategy.isin(["T1", "T3"])]

def sim(g, col):
    ev = pd.concat([pd.DataFrame({"t": g.t_entry, "k": 1, "i": g.index}),
                    pd.DataFrame({"t": g.t_exit, "k": np.where(g.t_exit <= g.t_entry, 2, 0), "i": g.index})]).sort_values(["t", "k"])
    eq = START; open_r = {}; skipped = set(); pts = []; taken = 0; maxlev = 0.0; maxopen = 0
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) >= MAXO: skipped.add(i); continue
            open_r[i] = RISK * eq; taken += 1; maxopen = max(maxopen, len(open_r))
            lev = sum(v * g.at[j, "entry"] / g.at[j, "R"] for j, v in open_r.items()) / eq
            maxlev = max(maxlev, lev)
        elif k == 2:                       # closes in its entry bar: entry (k=1) was processed just before
            if i in open_r:
                eq += open_r.pop(i) * g.at[i, col]; pts.append((t, eq))
        elif i in open_r:
            eq += open_r.pop(i) * g.at[i, col]; pts.append((t, eq))
    c = pd.Series([e for _, e in pts], index=pd.DatetimeIndex([t for t, _ in pts]))
    dd = (c / c.cummax().clip(lower=START) - 1).min()
    return eq, (eq / START) ** (1 / 14) - 1, dd, taken, maxopen, maxlev, c.groupby(c.index.year).last()

print(f"EUR 10,000 start | risk {RISK:.1%} per trade | max {MAXO} open | 2010-2023 | profits compounded\n")
yr = {}
for name, g in [("T1 RSI(2)", tr[tr.strategy == "T1"]), ("T3 MTF MACD", tr[tr.strategy == "T3"]), ("T1 + T3", tr)]:
    for col, lab in (("R_gross", "no costs"), ("R_cfd", "after costs")):
        eq, cg, dd, n, mo, ml, y = sim(g.copy(), col)
        yr[(name, lab)] = y
        print(f"{name:12} {lab:12} EUR {eq:>9,.0f} | {cg:+6.1%}/yr | max DD {dd:5.0%} | trades {n} | max open {mo} | peak leverage {ml:.0f}x")
print("\nYear-end equity:")
print(pd.DataFrame({f"{a} | {b}": v for (a, b), v in yr.items()}).round(0).astype("Int64").to_string())
