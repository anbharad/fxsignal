"""RR02 — Anil's idea: hard 50-pip stop + re-enter when price comes back to the original entry (exploratory, rules fixed
in chat 2026-12-23 before running). Same RR01 signals, trailing variant D logic, real per-pair Capital.com spreads."""
import glob, os
import numpy as np, pandas as pd
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
SPREAD = {"eurusd": 0.7, "audusd": 0.6, "audjpy": 0.6, "usdjpy": 1.4, "eurchf": 1.5, "eurgbp": 2.0, "gbpjpy": 2.3,
          "gbpchf": 2.4, "chfjpy": 2.8, "eurjpy": 3.2, "gbpusd": 5.0, "euraud": 6.6, "usdchf": 6.8, "audchf": 3.0, "gbpaud": 3.0}
CHEAP = ["eurusd", "audusd", "audjpy", "usdjpy"]
FIN = 0.015 / 365; HARD = 50; MAXRE = 2; WIN = 288
pr = pd.read_parquet(E + "pred_prof04_EVENT.parquet").join(pd.read_parquet(E + "pairs_full.parquet", columns=["atr_bp"]), how="inner")
t = pr.index.get_level_values("time"); conf = (pr.p - 0.5).abs()
pr["thr"] = t.year.map(conf.groupby(t.year).quantile(0.9).shift(1))
sig = pr[(conf >= pr.thr) & pr.thr.notna()].copy(); sig["side"] = np.sign(sig.p - 0.5)


def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); m["vol"] = b.volume
    return m[m.vol > 0].dropna()


def run_leg(o, h, l, c, k0, entry, side, R, first_bar_gap_ok):
    """trailing variant D from bar k0; returns (exit_price, why, k_exit)"""
    stop = entry - side * R; be = False; best = entry; last = min(k0 + WIN, len(c) - 1)
    for k in range(k0, last + 1):
        gap_ok = first_bar_gap_ok or k > k0
        if side > 0:
            if gap_ok and o[k] <= stop: return o[k], "stop", k
            if l[k] <= stop: return stop, "stop", k
        else:
            if gap_ok and o[k] >= stop: return o[k], "stop", k
            if h[k] >= stop: return stop, "stop", k
        fav = (h[k] - entry) if side > 0 else (entry - l[k])
        if not be and fav >= R: stop = entry; be = True
        if be:
            best = max(best, c[k]) if side > 0 else min(best, c[k])
            stop = max(stop, best - 1.5 * R) if side > 0 else min(stop, best + 1.5 * R)
    return c[last], "time", last


rows = []
for pair, g in sig.groupby(level="pair"):
    m = load(pair); o, h, l, c = (m[x].to_numpy() for x in ("open", "high", "low", "close")); T = m.index
    pip = 0.01 if "jpy" in pair else 0.0001; spr = SPREAD[pair] * pip
    g = g.droplevel("pair").sort_index(); busy = {v: pd.Timestamp("1970-01-01", tz="UTC") for v in ("BASE", "V1", "V2")}
    for ts, r in g.iterrows():
        e_i = T.searchsorted(ts)
        if e_i >= len(T) - WIN - 5: continue
        entry0 = o[e_i]; side = r.side; Ratr = 2 * r.atr_bp / 1e4 * entry0
        if not np.isfinite(Ratr) or Ratr <= 0: continue
        for v in ("BASE", "V1", "V2"):
            if ts < busy[v]: continue
            R = Ratr if v == "BASE" else min(Ratr, HARD * pip)
            legs = []; k0, entry, first = e_i, entry0, False
            while True:
                ex, why, k = run_leg(o, h, l, c, k0, entry, side, R, first)
                t_in, t_out = T[k0], T[k] + pd.Timedelta(minutes=15)
                nights = max(0, (t_out.normalize() - t_in.normalize()).days)
                net = side * (ex - entry) - spr - (0.5 * pip if why == "stop" else 0) - nights * FIN * entry
                legs.append((net, R, why, t_out))
                if v != "V2" or why != "stop" or len(legs) > MAXRE: break
                # re-entry: price trades back to the ORIGINAL entry within the original window
                kk = k + 1; end = min(e_i + WIN, len(c) - 1); found = None
                while kk <= end:
                    if (side > 0 and h[kk] >= entry0) or (side < 0 and l[kk] <= entry0):
                        found = kk; break
                    kk += 1
                if found is None: break
                gapped = (side > 0 and o[found] > entry0) or (side < 0 and o[found] < entry0)
                entry = o[found] if gapped else entry0
                entry += side * 0.5 * pip                       # stop-order slippage on re-entry
                k0, first = found + 1, True                     # manage from the next bar
                if k0 >= len(c) - 2: break
            for j, (net, Rl, why, t_out) in enumerate(legs):
                rows.append({"variant": v, "pair": pair, "t": ts, "leg": j, "net_pips": net / pip, "R": net / Rl, "risk_pips": Rl / pip,
                             "why": why, "t_exit": t_out, "signal_net_pips": sum(x[0] for x in legs) / pip})
            busy[v] = legs[-1][3]
    print(pair, flush=True)
X = pd.DataFrame(rows); X.to_parquet(E + "rr02_trades.parquet")


def summ(d):
    sigs = d.groupby(["pair", "t"]).agg(pips=("net_pips", "sum"), R=("R", "sum"), legs=("leg", "size"))
    yr = d.t.dt.year; by = d.groupby(yr).R.mean()
    out = {"signals": len(sigs), "legs (trades)": len(d), "re-entries": int((d.leg > 0).sum()), "win% per trade": round((d.R > 0).mean() * 100),
           "avg pips/trade": round(d.net_pips.mean(), 1), "avg pips/signal": round(sigs.pips.mean(), 1),
           "avg R/trade": round(d.R.mean(), 3), "t": round(d.R.mean() / d.R.std() * np.sqrt(len(d)), 2), "median stop pips": round(d.risk_pips.median()),
           "yrs+": f"{(by > 0).sum()}/{len(by)}"}
    for risk in (0.01,):
        cap, peak, dd = 10000.0, 10000.0, 0.0
        for x in d.sort_values("t_exit").R:
            cap *= 1 + risk * x; peak = max(peak, cap); dd = min(dd, cap / peak - 1)
        out["€10k @1%"] = round(cap); out["max DD"] = f"{dd:.0%}"
    return pd.Series(out)


pd.set_option("display.width", 250)
for lab, sel in [("DEV 2015-2023", X.t.dt.year <= 2023), ("CHECK 2024-2025Q1", X.t.dt.year >= 2024)]:
    for univ, us in [("all pairs", True), ("4 cheap pairs", X.pair.isin(CHEAP))]:
        print(f"\n=== {lab} — {univ}\n", X[sel & us].groupby("variant").apply(summ).to_string())
