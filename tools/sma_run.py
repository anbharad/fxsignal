"""Exploratory (rulebook parked): H4 SMA crossover strategies, 6 pairs, 2010-2023.
Entry: fast SMA crosses above (below) slow SMA at H4 close -> long (short) at next open.
Initial stop 2.5 x ATR(14); exit at next open after the opposite cross; max hold 180 H4 bars (~30 trading days).
Filters (as TX): skip entries with ATR percentile > 0.80 or entry spread > 1.2x recent median.
Account: EUR 10k, risk 1.5%, max 10 open, compounding; broker models as tools/tx_brokers.py.
usage: python tools/sma_run.py <h1_dir> OUT_TXT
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
VARIANTS = {"SMA 10/30": (10, 30), "SMA 20/50": (20, 50), "SMA 50/100": (50, 100), "SMA 50/200": (50, 200)}
_rs = tech.run_strategy
tech.run_strategy = lambda *a: _rs(*a, 180)


def sma_spec(name, b):
    f, s = VARIANTS[name]
    c = b.h4["close"]
    fa, sl = c.rolling(f).mean(), c.rolling(s).mean()
    up = (fa > sl) & (fa.shift(1) <= sl.shift(1))
    dn = (fa < sl) & (fa.shift(1) >= sl.shift(1))
    n = len(c)
    return tech.Spec(up.fillna(False).to_numpy(), dn.fillna(False).to_numpy(), np.full(n, np.inf), np.full(n, -np.inf),
                     2.5, (fa < sl).fillna(False).to_numpy(), (fa > sl).fillna(False).to_numpy(), 0, 0.0, 0.0)


tech.make_spec = sma_spec
bars, arr = {}, {}
for p in tech.PAIRS:
    b = tech.build_bars(tech.load_h1(H1, p), p)
    bars[p], arr[p] = b, t_run.arrays(b)
TR = pd.concat([t_run.trades_for(p, bars[p], arr[p], v) for v in VARIANTS for p in tech.PAIRS], ignore_index=True)
TR["t_entry"] = pd.to_datetime(TR.t_entry, utc=True)
TR["t_exit"] = pd.to_datetime(TR.t_exit, utc=True)
TR = TR[TR.t_entry < "2024-01-01"].reset_index(drop=True)
ap, sr = np.full(len(TR), np.nan), np.full(len(TR), np.nan)
for p in tech.PAIRS:
    b = bars[p]
    m = (TR.pair == p).to_numpy()
    A = tech.atr(b.h4["high"], b.h4["low"], b.h4["close"], 14)
    pct = (A / b.h4["close"]).rolling(500, min_periods=100).rank(pct=True).to_numpy()
    ap[m] = pct[TR.t.to_numpy()[m]]
    hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
    ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
    sr[m] = ratio[b.h4_h1_start[TR.t.to_numpy()[m] + 1]]
TR["filt_ok"] = ~((ap > 0.80) | (sr > 1.2))
TR["stop_frac"] = TR.R / TR.entry
TR["markup_R"] = 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R
TR.to_csv(Path(OUT).with_suffix(".trades.csv.gz"), index=False)
START, MAXO, RISK = 10000.0, 10, 0.015


def sim(df, fixed, bp, mn):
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
            eq += r * (df.at[i, "R_gross"] - fixed[i]) - (2 * max(bp * r / df.at[i, "stop_frac"], mn) if (bp or mn) else 0)
            if eq <= 0:
                return 0.0, -1.0
            pts.append(eq)
    c = np.array(pts)
    dd = (c / np.maximum.accumulate(np.r_[START, c])[1:] - 1).min() if len(c) else 0
    return eq, dd


lines = ["H4 SMA crossovers | 6 pairs | 2010-2023 | stop 2.5 ATR, exit on opposite cross, max 30 days"]
for v in VARIANTS:
    g0 = TR[TR.strategy == v]
    g = g0[g0.filt_ok].reset_index(drop=True)
    w = g.R_gross > 0
    sp, fin, mk = g.cost_spread_R.to_numpy(), g.cost_fin_R.to_numpy(), g.markup_R.to_numpy()
    lines.append(f"\n== {v} == all signals: {len(g0)} trades, gross R/trade {g0.R_gross.mean():+.4f} | with filters: "
                 f"{len(g)} trades ({len(g) / 14:.0f}/yr), win {w.mean():.0%}, avg win {g.R_gross[w].mean():.2f}R / "
                 f"loss {-g.R_gross[~w].mean():.2f}R, hold {g.hold_bars.mean() / 6:.1f} days")
    lines.append(f"   gross R/trade {g.R_gross.mean():+.4f} | costs/trade: spread {sp.mean():.3f}R, overnight "
                 f"{fin.mean():.3f}R | Capital.com net {(g.R_gross - sp - mk - fin).mean():+.4f}R")
    lines.append(f"   by period gross: 2010-14 {g[g.t_entry < '2015'].R_gross.mean():+.3f} | 2015-19 "
                 f"{g[(g.t_entry >= '2015') & (g.t_entry < '2020')].R_gross.mean():+.3f} | 2020-23 {g[g.t_entry >= '2020'].R_gross.mean():+.3f}")
    for bn, (fx, bp, mn) in {"No costs": (np.zeros(len(g)), 0, 0), "Capital.com": (sp + mk + fin, 0, 0),
                             "IC Markets / Pepperstone": (sp + fin, 0.35e-4, 0), "IBKR spot": (sp + fin, 0.2e-4, 1.85),
                             "Raw ECN best case": (0.5 * sp + fin / 3, 0.35e-4, 0)}.items():
        eq, dd = sim(g, fx, bp, mn)
        cagr = (max(eq, 1) / START) ** (1 / 14) - 1
        lines.append(f"   EUR 10k -> {bn:26} " + ("wiped out" if eq == 0 else f"EUR {eq:>9,.0f} ({cagr:+.1%}/yr, max DD {dd:.0%})"))
Path(OUT).write_text("\n".join(lines))
print("\n".join(lines))
