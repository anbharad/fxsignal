"""Exploratory (rulebook parked): account simulation for T1/T3/T6 (original exits, no filters), compounding.
Event-driven: each trade risks RISK x realised equity at its entry time; P&L (R x risk EUR) is booked at its exit,
so profits are added back to capital and overlapping trades are sized on the equity known at entry.
usage: python tools/tx_account.py reports/TX/trades.csv.gz START_EUR RISK"""
import sys
import numpy as np, pandas as pd
tr = pd.read_csv(sys.argv[1]); START = float(sys.argv[2]); RISK = float(sys.argv[3])
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True); tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)

def sim(g, col):
    ev = pd.concat([pd.DataFrame({"t": g.t_entry, "k": 1, "i": g.index}), pd.DataFrame({"t": g.t_exit, "k": np.where(g.t_exit <= g.t_entry, 2, 0), "i": g.index})])
    ev = ev.sort_values(["t", "k"])          # exits before entries at the same timestamp
    eq, risk_eur, openn, maxopen, maxlev, curve = START, {}, set(), 0, 0.0, []
    for t, k, i in ev.itertuples(index=False):
        if k == 1 or (k == 2 and i not in openn and i not in risk_eur):
            if k == 2:
                risk_eur[i] = RISK * eq; eq += risk_eur.pop(i) * g.at[i, col]; curve.append((t, eq)); continue
            risk_eur[i] = RISK * eq; openn.add(i); maxopen = max(maxopen, len(openn))
            notional = sum(risk_eur[j] * tr.at[j, "entry"] / tr.at[j, "R"] for j in openn)  # in quote-ccy units ~ EUR scale
            maxlev = max(maxlev, notional / eq)
        else:
            eq += risk_eur.pop(i) * g.at[i, col]; openn.discard(i); curve.append((t, eq))
    c = pd.Series([e for _, e in curve], index=pd.DatetimeIndex([t for t, _ in curve]))
    dd = (c / c.cummax().clip(lower=START) - 1).min()
    yearly = c.groupby(c.index.year).last()
    return eq, dd, maxopen, maxlev, yearly

yrs = 14.0
print(f"Start EUR {START:,.0f}, risk {RISK:.1%} of equity per trade, 2010-2023, profits compounded\n")
out = {}
for name, g in [("T1 RSI(2)", tr[tr.strategy == "T1"]), ("T3 MTF MACD", tr[tr.strategy == "T3"]),
                ("T6 ADX fade", tr[tr.strategy == "T6"]), ("All three", tr)]:
    g = g.copy()
    res = {}
    for col, lab in (("R_gross", "gross"), ("R_cfd", "net")):
        eq, dd, mo, ml, yearly = sim(g, col)
        res[lab] = (eq, dd, yearly)
        print(f"{name:12} {lab:5}: EUR {START:,.0f} -> {eq:>9,.0f} | {(eq/START)**(1/yrs)-1:+6.1%}/yr | max DD {dd:5.0%} | max open {mo} | max lev {ml:.1f}x")
    out[name] = res
print("\nYear-end equity (net, after Capital.com costs):")
print(pd.DataFrame({k: v["net"][2] for k, v in out.items()}).round(0).to_string())
print("\nYear-end equity (gross, no costs):")
print(pd.DataFrame({k: v["gross"][2] for k, v in out.items()}).round(0).to_string())
