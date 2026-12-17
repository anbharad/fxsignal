"""Quick check of the FX rules on the contest assets (BTCUSD, XAUUSD), H4 Berlin bars, 2019-2026.
Strategies: SMA 50/100 crossover (stop 2.5 ATR, exit opposite cross, max 180 bars), RSI(2) pullback T1
(EMA200 filter, stop 3 ATR, exit EMA5, max 30), RSI(2) in SMA trend (combo). Volatility filter (ATR pct > 80 skip).
Costs: spread only (TradingView paper trading: no swaps; commission USD 0.01/order is negligible).
usage: python tools/contest_bt.py <h1_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech  # noqa: E402
import t_run  # noqa: E402

H1 = sys.argv[1]
INST = ["BTCUSD", "XAUUSD"]
tech.USD_LEGS.update({"BTCUSD": 1, "XAUUSD": 1})
t_run.START, t_run.END = pd.Timestamp("2019-06-01", tz="UTC"), pd.Timestamp("2026-12-18", tz="UTC")
_spec, _rs = tech.make_spec, tech.run_strategy


def sma(name, b):
    c = b.h4["close"]
    f, s = c.rolling(50).mean(), c.rolling(100).mean()
    up, dn = (f > s) & (f.shift(1) <= s.shift(1)), (f < s) & (f.shift(1) >= s.shift(1))
    n = len(c)
    return tech.Spec(up.fillna(False).to_numpy(), dn.fillna(False).to_numpy(), np.full(n, np.inf), np.full(n, -np.inf),
                     2.5, (f < s).fillna(False).to_numpy(), (f > s).fillna(False).to_numpy(), 0, 0.0, 0.0)


def combo(name, b):
    c = b.h4["close"]
    f, s = c.rolling(50).mean(), c.rolling(100).mean()
    r2, e5 = tech.rsi(c, 2), tech.ema(c, 5)
    n = len(c)
    return tech.Spec(((f > s) & (r2 < 10)).to_numpy(), ((f < s) & (r2 > 90)).to_numpy(), np.full(n, np.inf),
                     np.full(n, -np.inf), 3.0, (c > e5).to_numpy(), (c < e5).to_numpy(), 0, 0.0, 0.0)


rows = []
for inst in INST:
    b = tech.build_bars(tech.load_h1(H1, inst), inst)
    A = t_run.arrays(b)
    print(inst, b.h1.index[0], "->", b.h1.index[-1], "H4 bars", len(b.h4), flush=True)
    pct = (A["atr4"] / A["c4"])
    pct = pd.Series(pct).rolling(500, min_periods=100).rank(pct=True).to_numpy()
    for name, mk, mh in (("SMA 50/100", sma, 180), ("RSI(2) pullback", None, 30), ("RSI(2) in SMA trend", combo, 30)):
        tech.make_spec = (lambda n_, b_: _spec("T1", b_)) if mk is None else mk
        tech.run_strategy = lambda *a, mh=mh: _rs(*a, mh)
        t = t_run.trades_for(inst, b, A, name)
        t["strategy"] = name
        t["volok"] = ~(pct[t.t.to_numpy()] > 0.80)
        rows.append(t)
T = pd.concat(rows, ignore_index=True)
T["t_entry"] = pd.to_datetime(T.t_entry, utc=True)
T["R_spread"] = T.R_gross - T.cost_spread_R
T = T[T.volok]
print("\nH4, volatility filter on. R per trade: gross | after spread (contest-like) | win | trades/yr")
for (inst, s), g in T.groupby(["pair", "strategy"]):
    a, h = g[g.t_entry < "2024-01-01"], g[g.t_entry >= "2024-01-01"]
    yrs_a, yrs_h = 4.6, 2.96
    print(f"{inst} {s:22} 2019-23: {a.R_gross.mean():+.3f} | {a.R_spread.mean():+.3f} | {(a.R_gross > 0).mean():.0%} | "
          f"{len(a) / yrs_a:4.0f}/yr || 2024-26: {h.R_gross.mean():+.3f} | {h.R_spread.mean():+.3f} | "
          f"{(h.R_gross > 0).mean():.0%} | {len(h) / yrs_h:4.0f}/yr | last 60d: n {len(g[g.t_entry >= '2026-10-18'])}, "
          f"{g[g.t_entry >= '2026-10-18'].R_spread.mean():+.2f}R")
T.to_csv("reports/contest_bt_trades.csv.gz", index=False)
