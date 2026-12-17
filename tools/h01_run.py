"""H01 one-shot holdout (research/H01_holdout_preregistration.md). Same code paths as tools/sma_run.py, tools/t_run.py
and tools/tx_brokers.py; runs the identical pipeline on 2010-2023 (reference) and 2024-01-01..2026-12-16 (holdout).
usage: python tools/h01_run.py <combined_h1_dir> OUT_TXT
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech  # noqa: E402
import t_run  # noqa: E402

H1, OUT = sys.argv[1], sys.argv[2]
SMA = {"S1 SMA 50/100": (50, 100), "S2 SMA 50/200": (50, 200)}
TS = {"S4 T1 RSI(2)": "T1", "S5 T3 MTF MACD": "T3", "S6 T6 ADX fade": "T6"}
COMBOS = {"S3 SMA 50/100 + 50/200": ["S1 SMA 50/100", "S2 SMA 50/200"], "S7 T1 + T3": ["S4 T1 RSI(2)", "S5 T3 MTF MACD"]}
_orig_spec, _rs = tech.make_spec, tech.run_strategy


def sma_spec(f, s):
    def mk(name, b):
        c = b.h4["close"]
        fa, sl = c.rolling(f).mean(), c.rolling(s).mean()
        up = (fa > sl) & (fa.shift(1) <= sl.shift(1))
        dn = (fa < sl) & (fa.shift(1) >= sl.shift(1))
        n = len(c)
        return tech.Spec(up.fillna(False).to_numpy(), dn.fillna(False).to_numpy(), np.full(n, np.inf),
                         np.full(n, -np.inf), 2.5, (fa < sl).fillna(False).to_numpy(), (fa > sl).fillna(False).to_numpy(),
                         0, 0.0, 0.0)
    return mk


bars, arr, filt_pct, filt_ratio = {}, {}, {}, {}
for p in tech.PAIRS:
    h = tech.load_h1(H1, p)
    b = tech.build_bars(h, p)
    bars[p], arr[p] = b, t_run.arrays(b)
    A = tech.atr(b.h4["high"], b.h4["low"], b.h4["close"], 14)
    filt_pct[p] = (A / b.h4["close"]).rolling(500, min_periods=100).rank(pct=True).to_numpy()
    hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
    filt_ratio[p] = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
    print(p, "H1", h.index[0].date(), "->", h.index[-1], flush=True)

t_run.START, t_run.END = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2026-12-17", tz="UTC")
rows = []
for name, (f, s) in SMA.items():
    tech.make_spec = sma_spec(f, s)
    tech.run_strategy = lambda *a: _rs(*a, 180)
    for p in tech.PAIRS:
        t = t_run.trades_for(p, bars[p], arr[p], name)
        t["strategy"] = name
        rows.append(t)
tech.run_strategy = _rs
tech.make_spec = _orig_spec
for name, code in TS.items():
    for p in tech.PAIRS:
        t = t_run.trades_for(p, bars[p], arr[p], code)
        t["strategy"] = name
        rows.append(t)
TR = pd.concat(rows, ignore_index=True)
TR["t_entry"] = pd.to_datetime(TR.t_entry, utc=True)
TR["t_exit"] = pd.to_datetime(TR.t_exit, utc=True)
ap, sr = np.full(len(TR), np.nan), np.full(len(TR), np.nan)
for p in tech.PAIRS:
    m = (TR.pair == p).to_numpy()
    ap[m] = filt_pct[p][TR.t.to_numpy()[m]]
    sr[m] = filt_ratio[p][bars[p].h4_h1_start[TR.t.to_numpy()[m] + 1]]
TR["filt_ok"] = ~((ap > 0.80) | (sr > 1.2))
TR["stop_frac"] = TR.R / TR.entry
TR["markup_R"] = 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R
TR["R_capcom"] = TR.R_gross - TR.cost_spread_R - TR.markup_R - TR.cost_fin_R
TR["period"] = np.where(TR.t_entry >= "2024-01-01", "holdout", "dev")
TR.to_csv(Path(OUT).with_suffix(".trades.csv.gz"), index=False)
START, MAXO, RISK = 10000.0, 10, 0.015
rng = np.random.default_rng(2401)


def sim(df, fixed, bp=0.0):
    ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                    pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
    ev = ev.sort_values(["t", "k"])
    eq, open_r, pts = START, {}, []
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = RISK * eq
        elif i in open_r:
            r = open_r.pop(i)
            eq += r * (df.at[i, "R_gross"] - fixed[i]) - (2 * bp * r / df.at[i, "stop_frac"] if bp else 0)
            if eq <= 0:
                return 0.0, -1.0
            pts.append(eq)
    c = np.array(pts)
    return eq, ((c / np.maximum.accumulate(np.r_[START, c])[1:] - 1).min() if len(c) else 0.0)


def boot_p(df):
    g = df.groupby(df.t_entry.dt.to_period("M")).R_capcom.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    ii = rng.integers(0, len(g), (5000, len(g)))
    return float(((s[ii].sum(1) / c[ii].sum(1)) <= 0).mean())


lines = ["H01 one-shot holdout | filters on | EUR 10k, 1.5% risk, max 10 open, compounding",
         "verdict CONFIRMED = Capital.com net R/trade > 0 AND Capital.com account > EUR 10,000 (holdout)"]
groups = {**{k: [k] for k in list(SMA) + list(TS)}, **COMBOS}
for gname, members in groups.items():
    lines.append(f"\n== {gname} ==")
    for per in ("dev", "holdout"):
        allp = TR[TR.strategy.isin(members) & (TR.period == per)]
        g = allp[allp.filt_ok].reset_index(drop=True)
        yrs = 14.0 if per == "dev" else 2.96
        if len(g) == 0:
            lines.append(f"   {per}: no trades")
            continue
        e0, d0 = sim(g, np.zeros(len(g)))
        e1, d1 = sim(g, (g.cost_spread_R + g.markup_R + g.cost_fin_R).to_numpy())
        e2, d2 = sim(g, (0.5 * g.cost_spread_R + g.cost_fin_R / 3).to_numpy(), 0.35e-4)
        cg = lambda e: (max(e, 1) / START) ** (1 / yrs) - 1
        lines.append(f"   {per:7} {'2010-23' if per == 'dev' else '2024-26'}: {len(g)} trades ({len(g) / yrs:.0f}/yr) | "
                     f"win {(g.R_gross > 0).mean():.0%} | gross {g.R_gross.mean():+.3f}R | Capital.com net "
                     f"{g.R_capcom.mean():+.3f}R (p {boot_p(g):.2f}) | unfiltered gross {allp.R_gross.mean():+.3f}R")
        lines.append(f"            EUR 10k -> no costs EUR {e0:,.0f} ({cg(e0):+.1%}/yr, DD {d0:.0%}) | Capital.com "
                     f"EUR {e1:,.0f} ({cg(e1):+.1%}/yr, DD {d1:.0%}) | raw ECN best EUR {e2:,.0f} ({cg(e2):+.1%}/yr)")
        if per == "holdout":
            yr = g.groupby(g.t_entry.dt.year).R_capcom.agg(["count", "mean"]).round(3)
            lines.append(f"            by year (n, Capital.com net R): {yr.to_dict('index')}")
            ok = g.R_capcom.mean() > 0 and e1 > START
            lines.append(f"            VERDICT: {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
Path(OUT).write_text("\n".join(lines))
print("\n".join(lines))
