"""Exploratory: account-level drawdown protections on the TX trade list (EUR 10k, compounding).
Rules: base risk per trade; max open positions; monthly loss limit (no new trades rest of month once realised
month P&L <= -limit); drawdown brake (risk halved while equity < (1-brake) x peak)."""
import sys
import numpy as np, pandas as pd
tr = pd.read_csv(sys.argv[1]); START = 10000.0
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True); tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)

def sim(g, col, risk=0.01, max_open=99, mlimit=None, brake=None):
    ev = pd.concat([pd.DataFrame({"t": g.t_entry, "k": 1, "i": g.index}),
                    pd.DataFrame({"t": g.t_exit, "k": np.where(g.t_exit <= g.t_entry, 2, 0), "i": g.index})]).sort_values(["t", "k"])
    eq = peak = START; open_r = {}; skipped = set(); curve = []; mkey = None; mstart = START; taken = 0
    def size():
        return risk * (0.5 if brake is not None and eq < peak * (1 - brake) else 1.0) * eq
    def blocked():
        return len(open_r) >= max_open or (mlimit is not None and eq <= mstart * (1 - mlimit))
    for t, k, i in ev.itertuples(index=False):
        mk = (t.year, t.month)
        if mk != mkey: mkey, mstart = mk, eq
        if k == 1:                                   # entry
            if blocked(): skipped.add(i)
            else: open_r[i] = size(); taken += 1
        elif k == 2:                                 # trade that exits in its entry bar: enter + exit now
            if i in open_r:
                eq += open_r.pop(i) * g.at[i, col]
            elif i not in skipped and not blocked():
                eq += size() * g.at[i, col]; taken += 1
            else:
                continue
            peak = max(peak, eq); curve.append(eq)
        else:                                        # exit
            if i in open_r:
                eq += open_r.pop(i) * g.at[i, col]; peak = max(peak, eq); curve.append(eq)
    c = np.array(curve); dd = (c / np.maximum.accumulate(np.r_[START, c])[1:] - 1).min()
    return eq, (eq / START) ** (1 / 14) - 1, dd, taken

setups = [("Baseline 1% risk", dict()),
          ("Risk 0.5%", dict(risk=0.005)),
          ("Max 3 open", dict(max_open=3)),
          ("Monthly loss limit -5%", dict(mlimit=0.05)),
          ("DD brake (half risk below -15%)", dict(brake=0.15)),
          ("All protections (0.5%, 3 open, -5%/mo, brake)", dict(risk=0.005, max_open=3, mlimit=0.05, brake=0.15))]
for name, g in [("T1 RSI(2)", tr[tr.strategy == "T1"]), ("All three", tr)]:
    print(f"\n== {name} ==")
    for lab, kw in setups:
        eg, cg, dg, ng = sim(g, "R_gross", **kw); en, cn, dn, nn = sim(g, "R_cfd", **kw)
        print(f"{lab:46} | no costs EUR {eg:>7,.0f} {cg:+5.1%}/yr DD {dg:4.0%} | after costs EUR {en:>7,.0f} {cn:+5.1%}/yr DD {dn:4.0%} | trades {ng}")
