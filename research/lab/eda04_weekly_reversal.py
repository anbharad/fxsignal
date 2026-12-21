"""EDA04 — 1-week overextension reversal across the 6 currencies, optional COT positioning tilt.
Each Wednesday 12:00 UTC: rank currencies by score, long the weakest-scored, short the strongest via the pair,
hold 120 trading hours (non-overlapping weekly). Costs: Capital.com-like spread per pair, carry from 2Y yield
gap minus 1.5% p.a. admin financing, 7 nights.
usage: python research/lab/eda04_weekly_reversal.py <panel.parquet> <pairs15.parquet> <y2.parquet> <out_csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eda04_common import pip_bp_table  # noqa: E402

PANEL, PAIRS, Y2, OUT = sys.argv[1:5]
P = pd.read_parquet(PANEL, columns=["P_mom512", "V_emadist512", "F_v10_POS", "y_120"])
W = {c: P[c].unstack("ccy") for c in P.columns}
times = W["y_120"].index
reb = times[(times.weekday == 2) & (times.hour == 12) & (times.year >= 2011) & (times.year <= 2023)]
y2 = pd.read_parquet(Y2)
y2.index = pd.to_datetime(y2.index).tz_localize("UTC")
y2 = y2.reindex(times, method="ffill")

# Capital.com-like round-trip cost per pair-year (bp)
sp = pd.read_parquet(PAIRS, columns=["spread_bp"])
pipbp = pip_bp_table()
med = sp.spread_bp.groupby([sp.index.get_level_values("pair"), sp.index.get_level_values("time").year]).median()
cc = np.maximum(1.8 * pipbp.reindex(med.index), 1.5 * med)
pairs = set(med.index.get_level_values(0))


def pair_cost(a, b, yr):
    p = (a + b).lower() if (a + b).lower() in pairs else (b + a).lower()
    return cc.get((p, yr), np.nan)


def zx(s):
    return (s - s.mean()) / s.std()


SCORES = {
    "mom512_reversal": lambda t: -zx(W["P_mom512"].loc[t]),
    "emadist512_reversal": lambda t: -zx(W["V_emadist512"].loc[t]),
    "mom512_rev+COT": lambda t: -zx(W["P_mom512"].loc[t]) + zx(W["F_v10_POS"].loc[t]),
    "momentum_control": lambda t: zx(W["P_mom512"].loc[t]),
}
rows, weekly = [], {}
for name, fn in SCORES.items():
    for k in (1, 2):
        rec = []
        for t in reb:
            s = fn(t).dropna()
            yv = W["y_120"].loc[t]
            if len(s) < 6 or yv.isna().any():
                continue
            order = s.sort_values()
            longs, shorts = order.index[-k:], order.index[:k]  # high score = buy
            r_tot = []
            for L in longs:
                for S in shorts:
                    spot = yv[L] - yv[S]
                    carry = (y2.loc[t, L] - y2.loc[t, S]) * 100 * 7 / 365 if np.isfinite(y2.loc[t, L] - y2.loc[t, S]) else 0.0
                    r_tot.append(spot + carry - 150 * 7 / 365 - pair_cost(L, S, t.year))
            rec.append((t, np.mean(r_tot)))
        x = pd.Series(dict(rec))
        weekly[f"{name}_k{k}"] = x
        by = x.groupby(x.index.year).sum()
        for per, sel in [("2011-2023", x), ("2014-2023", x[x.index.year >= 2014])]:
            if len(sel) == 0:
                continue
            ann = sel.mean() * 52
            vol = sel.std() * np.sqrt(52)
            eq = sel.cumsum()
            rows.append({"strategy": name, "pairs/week": k * k, "period": per, "weeks": len(sel),
                         "hit": (sel > 0).mean(), "avg_bp/wk": sel.mean(), "ann_%": ann / 100, "vol_%": vol / 100,
                         "sharpe": ann / vol if vol else np.nan, "maxDD_%": (eq - eq.cummax()).min() / 100,
                         "yrs+": f"{(sel.groupby(sel.index.year).sum() > 0).sum()}/{sel.index.year.nunique()}"})
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
pd.DataFrame(weekly).to_csv(OUT.replace(".csv", "_weekly.csv"))
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
best = max(weekly, key=lambda c: weekly[c][weekly[c].index.year >= 2014].mean() if weekly[c].notna().any() else -1e9)
print("\nby year (bp, 1x notional):", best)
print(weekly[best].groupby(weekly[best].index.year).sum().round(0).to_string())
