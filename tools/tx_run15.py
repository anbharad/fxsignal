"""Exploratory: EUR 10k, risk 1.5% of equity per trade, max 10 open positions, compounding; T1/T3/T6 and all three."""
import sys
import numpy as np, pandas as pd
tr = pd.read_csv(sys.argv[1]); START, RISK, MAXO = 10000.0, 0.015, 10
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True); tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)
tr["notional_per_risk"] = tr.entry / tr.R          # notional per 1 EUR risked (quote-ccy units, ~EUR scale)

def sim(g, col):
    ev = pd.concat([pd.DataFrame({"t": g.t_entry, "k": 1, "i": g.index}),
                    pd.DataFrame({"t": g.t_exit, "k": np.where(g.t_exit <= g.t_entry, 2, 0), "i": g.index})]).sort_values(["t", "k"])
    eq = START; open_r = {}; skipped = set(); pts = []; taken = 0; maxlev = 0.0
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) >= MAXO: skipped.add(i)
            else:
                open_r[i] = RISK * eq; taken += 1
                maxlev = max(maxlev, sum(open_r[j] * g.at[j, "notional_per_risk"] for j in open_r) / eq)
        elif k == 2:
            if i in open_r: eq += open_r.pop(i) * g.at[i, col]
            elif i not in skipped and len(open_r) < MAXO: eq += RISK * eq * g.at[i, col]; taken += 1
            else: continue
            pts.append((t, eq))
        elif i in open_r:
            eq += open_r.pop(i) * g.at[i, col]; pts.append((t, eq))
    c = pd.Series([e for _, e in pts], index=pd.DatetimeIndex([t for t, _ in pts]))
    dd = (c / np.maximum.accumulate(np.r_[START, c.to_numpy()])[1:] - 1).min()
    return eq, (eq / START) ** (1 / 14) - 1, dd, taken, maxlev, c.groupby(c.index.year).last()

yr = {}
for name, g in [("T1 RSI(2)", tr[tr.strategy == "T1"]), ("T3 MTF MACD", tr[tr.strategy == "T3"]),
                ("T6 ADX fade", tr[tr.strategy == "T6"]), ("All three", tr)]:
    g = g.copy()
    eg, cg, dg, ng, lg, yg = sim(g, "R_gross"); en, cn, dn, nn, ln, yn = sim(g, "R_cfd")
    yr[(name, "no costs")] = yg; yr[(name, "after costs")] = yn
    print(f"{name:12} | no costs EUR {eg:>8,.0f} {cg:+6.1%}/yr DD {dg:4.0%} | after costs EUR {en:>8,.0f} {cn:+6.1%}/yr DD {dn:4.0%} | trades {ng} | max lev {lg:.0f}x")
print(pd.DataFrame(yr).round(0).astype(int).to_string())
