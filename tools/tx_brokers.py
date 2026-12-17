"""Exploratory: T1 + T3 (original exits), EUR 10k, 1.5% risk, max 10 open, compounding.
Compares broker cost models and two entry filters fixed before running:
  VOL   skip entry if H4 ATR/price is in the top 20% of its trailing 500-bar distribution (at the signal bar)
  SPR   skip entry if the half-spread at the entry H1 bar > 1.2 x that pair's trailing 720-bar median half-spread
Broker cost models (per side; raw spread = Dukascopy bid/ask, slippage 0.2 pip market / 0.5 pip stops as before):
  Capital.com     raw spread + 0.3 pip markup per side (their published EUR/USD pricing example adds 0.6 pip in total),
                  no commission, overnight fee 1.5% p.a. on notional (0.00411%/day)
  IC/Pepperstone  raw spread + commission 0.35 bp of notional per side (~USD 3.50 per lot), financing 1.5% p.a. (assumed)
  IBKR spot       raw spread + 0.2 bp of trade value per side, minimum USD 2 (~EUR 1.85) per order, financing 1.5% p.a. (assumed)
  Raw ECN best    half the Dukascopy spread+slippage (IC publishes avg EUR/USD raw 0.1 pip), commission 0.35 bp/side,
                  financing 0.5% p.a. (optimistic sensitivity)
usage: python tools/tx_brokers.py <h1_dir> reports/TX/trades.csv.gz OUT_TXT
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fxsignal import tech  # noqa: E402

H1, TRF, OUT = sys.argv[1:4]
START, RISK, MAXO = 10000.0, 0.015, 10
tr = pd.read_csv(TRF)
STRATS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["T1", "T3"]
tr = tr[tr.strategy.isin(STRATS)].reset_index(drop=True)
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True)
tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)

# --- filters: volatility percentile at signal bar, spread at entry
tr["atr_pct"] = np.nan
tr["spr_ratio"] = np.nan
for pair in tr.pair.unique():
    b = tech.build_bars(tech.load_h1(H1, pair), pair)
    h4, h1 = b.h4, b.h1
    A = tech.atr(h4["high"], h4["low"], h4["close"], 14)
    pct = (A / h4["close"]).rolling(500, min_periods=100).rank(pct=True).to_numpy()
    hs = ((h1["a_open"] - h1["b_open"]) / 2)
    med = hs.rolling(720, min_periods=100).median().shift(1)
    ratio = (hs / med).to_numpy()
    m = tr.pair == pair
    tr.loc[m, "atr_pct"] = pct[tr.loc[m, "t"].to_numpy()]
    ej = b.h4_h1_start[tr.loc[m, "t"].to_numpy() + 1]
    tr.loc[m, "spr_ratio"] = ratio[ej]
tr["vol_ok"] = ~(tr.atr_pct > 0.80)
tr["spr_ok"] = ~(tr.spr_ratio > 1.2)
tr["pip"] = np.where(tr.pair.str.endswith("JPY"), 0.01, 0.0001)
tr["stop_frac"] = tr.R / tr.entry                       # stop distance as share of price
spread_R = tr.cost_spread_R.to_numpy()                   # raw spread + slippage, in R
fin_R = tr.cost_fin_R.to_numpy()                         # 1.5% p.a. per night, in R
markup_R = (2 * 0.3 * tr.pip / tr.R).to_numpy()

BROKERS = {
    "No costs": dict(fixed=np.zeros(len(tr)), bp=0.0, mn=0.0),
    "Capital.com": dict(fixed=spread_R + markup_R + fin_R, bp=0.0, mn=0.0),
    "IC Markets / Pepperstone raw": dict(fixed=spread_R + fin_R, bp=0.35e-4, mn=0.0),
    "IBKR spot": dict(fixed=spread_R + fin_R, bp=0.2e-4, mn=1.85),
    "Raw ECN best case": dict(fixed=0.5 * spread_R + fin_R / 3, bp=0.35e-4, mn=0.0),
}


def sim(mask, br):
    g = tr[mask]
    ev = pd.concat([pd.DataFrame({"t": g.t_entry, "k": 1, "i": g.index}),
                    pd.DataFrame({"t": g.t_exit, "k": np.where(g.t_exit <= g.t_entry, 2, 0), "i": g.index})]).sort_values(["t", "k"])
    eq, open_r, pts, n = START, {}, [], 0
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = RISK * eq
                n += 1
        elif i in open_r:
            r_eur = open_r.pop(i)
            notional = r_eur / tr.at[i, "stop_frac"]
            comm = 2 * max(br["bp"] * notional, br["mn"]) if (br["bp"] or br["mn"]) else 0.0
            eq += r_eur * (tr.at[i, "R_gross"] - br["fixed"][i]) - comm
            if eq <= 0:
                eq = 0.0; pts.append((t, eq)); break       # account wiped out
            pts.append((t, eq))
    c = pd.Series([e for _, e in pts], index=pd.DatetimeIndex([t for t, _ in pts]))
    dd = (c / c.cummax().clip(lower=START) - 1).min()
    return eq, (max(eq, 1) / START) ** (1 / 14) - 1, dd, n


FILTERS = {"No filter": np.ones(len(tr), bool), "Volatility filter": tr.vol_ok.to_numpy(),
           "Spread filter": tr.spr_ok.to_numpy(), "Both filters": (tr.vol_ok & tr.spr_ok).to_numpy()}
lines = [f"{' + '.join(STRATS)} | EUR 10,000 | risk 1.5% | max 10 open | 2010-2023 | compounding\n"]
for fn, fm in FILTERS.items():
    g = tr[fm]
    lines.append(f"== {fn}: {fm.sum()} of {len(tr)} trades kept | gross R/trade {g.R_gross.mean():+.4f} | "
                 f"win {(g.R_gross > 0).mean():.0%} ==")
    for bn, br in BROKERS.items():
        eq, cg, dd, n = sim(fm, br)
        lines.append(f"   {bn:30} EUR {eq:>9,.0f} | {cg:+6.1%}/yr | max DD {dd:5.0%}")
# cost per trade by broker (average, in R, at the starting account size)
lines.append("\nAverage cost per trade in R at EUR 10k (T1 / T3):")
for bn, br in BROKERS.items():
    for s in ("T1", "T3"):
        m = tr.strategy == s
        notional = RISK * START / tr.loc[m, "stop_frac"]
        comm = 2 * np.maximum(br["bp"] * notional, br["mn"]) / (RISK * START) if (br["bp"] or br["mn"]) else 0 * notional
        lines.append(f"   {bn:30} {s}: {np.mean(br['fixed'][m.to_numpy()] + comm):.3f}R")
lines.append(f"\nGross R/trade of skipped trades: volatility filter {tr[~tr.vol_ok].R_gross.mean():+.4f} "
             f"({(~tr.vol_ok).sum()}), spread filter {tr[~tr.spr_ok].R_gross.mean():+.4f} ({(~tr.spr_ok).sum()})")
Path(OUT).write_text("\n".join(lines))
print("\n".join(lines))
