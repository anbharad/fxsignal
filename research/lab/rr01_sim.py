"""RR01 simulator (research/RR01_trailing_preregistration.md). M15 mid path, real per-pair Capital.com spreads."""
import glob, os, sys
import numpy as np, pandas as pd
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
SPREAD = {"eurusd": 0.7, "audusd": 0.6, "audjpy": 0.6, "usdjpy": 1.4, "eurchf": 1.5, "eurgbp": 2.0, "gbpjpy": 2.3,
          "gbpchf": 2.4, "chfjpy": 2.8, "eurjpy": 3.2, "gbpusd": 5.0, "euraud": 6.6, "usdchf": 6.8, "audchf": 3.0, "gbpaud": 3.0}
CHEAP = ["eurusd", "audusd", "audjpy", "usdjpy"]
FIN = 0.015 / 365
pr = pd.read_parquet(E + "pred_prof04_EVENT.parquet")
F = pd.read_parquet(E + "pairs_full.parquet", columns=["atr_bp"])
pr = pr.join(F, how="inner")
t = pr.index.get_level_values("time")
conf = (pr.p - 0.5).abs()
thr = conf.groupby(t.year).quantile(0.9).shift(1)          # previous calendar year's 90th percentile
pr["thr"] = t.year.map(thr)
sig = pr[(conf >= pr.thr) & pr.thr.notna()].copy()
sig["side"] = np.sign(sig.p - 0.5)
print("signals", len(sig), sig.index.get_level_values("time").year.value_counts().sort_index().to_dict(), flush=True)


def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); m["vol"] = b.volume
    return m[m.vol > 0].dropna()


rows = []
for pair, g in sig.groupby(level="pair"):
    m = load(pair); o, h, l, c = (m[x].to_numpy() for x in ("open", "high", "low", "close")); T = m.index
    pip = 0.01 if "jpy" in pair else 0.0001
    g = g.droplevel("pair").sort_index()
    busy = {v: pd.Timestamp("1970-01-01", tz="UTC") for v in "ABCD"}
    for ts, r in g.iterrows():
        e_i = T.searchsorted(ts)               # first M15 bar opening at/after the H1 close
        if e_i >= len(T) - 300: continue
        entry = o[e_i]; side = r.side
        R = 2 * r.atr_bp / 1e4 * entry
        if not np.isfinite(R) or R <= 0: continue
        for v in "ABCD":
            if ts < busy[v]: continue
            stop = entry - side * R
            tgt = entry + side * {"A": 2, "B": 3, "C": 3, "D": np.inf}[v] * R
            be_done = False; best = entry; ex = None; why = "time"
            last = min(e_i + 288, len(T) - 1)      # 3 days of M15 bars
            for k in range(e_i, last + 1):
                # 1) stop (current level), gap first
                if side > 0:
                    if k > e_i and o[k] <= stop: ex, why = o[k], "stop"
                    elif l[k] <= stop: ex, why = stop, "stop"
                    elif h[k] >= tgt: ex, why = tgt, "target"
                else:
                    if k > e_i and o[k] >= stop: ex, why = o[k], "stop"
                    elif h[k] >= stop: ex, why = stop, "stop"
                    elif l[k] <= tgt: ex, why = tgt, "target"
                if ex is not None: break
                # 2) update breakeven / trailing for the next bar
                fav = (h[k] - entry) if side > 0 else (entry - l[k])
                if v in "CD" and not be_done and fav >= R:
                    stop = entry; be_done = True
                if v == "D" and be_done:
                    best = max(best, c[k]) if side > 0 else min(best, c[k])
                    stop = max(stop, best - 1.5 * R) if side > 0 else min(stop, best + 1.5 * R)
                k_last = k
            if ex is None: ex = c[last]; k = last
            t_exit = T[k] + pd.Timedelta(minutes=15)
            nights = max(0, (t_exit.normalize() - ts.normalize()).days)
            gross = side * (ex - entry)
            cost = SPREAD[pair] * pip + (0.5 * pip if why == "stop" else 0) + nights * FIN * entry
            net = gross - cost
            rows.append({"variant": v, "pair": pair, "t": ts, "side": side, "why": why, "R": net / R, "gross_R": gross / R,
                         "net_pips": net / pip, "risk_pips": R / pip, "t_exit": t_exit})
            busy[v] = t_exit
    print(pair, len(rows), flush=True)
T_ = pd.DataFrame(rows); T_.to_parquet(E + "rr01_trades.parquet")


def summ(g):
    g = g.sort_values("t"); yr = g.t.dt.year; by = g.groupby(yr).R.mean()
    out = {"trades": len(g), "trades/yr": round(len(g) / yr.nunique()), "win%": round((g.R > 0).mean() * 100), "avg R": round(g.R.mean(), 3),
           "gross R": round(g.gross_R.mean(), 3), "t": round(g.R.mean() / g.R.std() * np.sqrt(len(g)), 2), "net pips": round(g.net_pips.mean(), 1),
           "stop pips": round(g.risk_pips.median(), 0), "yrs+": f"{(by > 0).sum()}/{len(by)}"}
    for risk in (0.01, 0.03):
        cap, peak, dd = 10000.0, 10000.0, 0.0
        for x in g.sort_values("t_exit").R:
            cap *= 1 + risk * x; peak = max(peak, cap); dd = min(dd, cap / peak - 1)
        out[f"€10k@{int(risk*100)}%"] = round(cap); out[f"DD@{int(risk*100)}%"] = f"{dd:.0%}"
    return pd.Series(out)


pd.set_option("display.width", 260)
for lab, sel in [("DEV 2015-2023", (T_.t.dt.year <= 2023)), ("CHECK 2024-2025Q1", (T_.t.dt.year >= 2024))]:
    for univ, us in [("all pairs", True), ("4 cheap pairs", T_.pair.isin(CHEAP))]:
        S = T_[sel & us].groupby("variant").apply(summ)
        print(f"\n=== {lab} — {univ}\n", S.to_string())
