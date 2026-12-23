"""RR03 part 2 — Anil's idea: don't enter at the signal price, wait for a retracement (limit order, valid 24h).
W0 market entry (RR01 D) | W1 limit 0.5R better | W2 limit 1.0R better | W3 limit at 50% fib of last 4h swing range | W4 at 61.8%.
Stop = same R (2 x H1 ATR) from the fill, trailing as variant D, max hold 3 days from fill. Real per-pair spreads."""
import glob, os
import numpy as np, pandas as pd
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
H1DIRS = [E + "data-h1/out/h1", E + "data-x/out/h1", E + "data-hold/out/h1", E + "data-xh/out/h1"]
SPREAD = {"eurusd": 0.7, "audusd": 0.6, "audjpy": 0.6, "usdjpy": 1.4, "eurchf": 1.5, "eurgbp": 2.0, "gbpjpy": 2.3,
          "gbpchf": 2.4, "chfjpy": 2.8, "eurjpy": 3.2, "gbpusd": 5.0, "euraud": 6.6, "usdchf": 6.8, "audchf": 3.0, "gbpaud": 3.0}
CHEAP = ["eurusd", "audusd", "audjpy", "usdjpy"]
FIN = 0.015 / 365; WIN = 288; WAIT = 96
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


def h4_swings(p):
    fs = sorted(f for d in H1DIRS for f in glob.glob(f"{d}/{p}-h1-bid-20*.csv*") if os.path.getsize(f) > 60)
    df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
    df = df[~df.index.duplicated()].sort_index(); df = df[df.volume > 0]
    r = df.resample("4h", label="right", closed="right").agg({"high": "max", "low": "min", "volume": "sum"}).dropna(); r = r[r.volume > 0]
    h, l = r.high.to_numpy(), r.low.to_numpy(); n = len(h); sh = np.full(n, np.nan); sl = np.full(n, np.nan); ch = cl = np.nan; k = 3
    for i in range(n):
        j = i - k
        if j - k >= 0:
            if h[j] == h[j - k:i + 1].max(): ch = h[j]
            if l[j] == l[j - k:i + 1].min(): cl = l[j]
        sh[i], sl[i] = ch, cl
    return pd.DataFrame({"swh": sh, "swl": sl}, index=r.index)


def manage(o, h, l, c, k0, entry, side, R):
    stop = entry - side * R; be = False; best = entry; last = min(k0 + WIN, len(c) - 1)
    for k in range(k0, last + 1):
        if side > 0:
            if k > k0 and o[k] <= stop: return o[k], "stop", k
            if l[k] <= stop: return stop, "stop", k
        else:
            if k > k0 and o[k] >= stop: return o[k], "stop", k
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
    sw = h4_swings(pair); pip = 0.01 if "jpy" in pair else 0.0001; spr = SPREAD[pair] * pip; hs = spr / 2
    g = g.droplevel("pair").sort_index(); busy = {v: pd.Timestamp("1970-01-01", tz="UTC") for v in ("W0", "W1", "W2", "W3", "W4")}
    swa = sw.reindex(g.index, method="ffill")
    for ts, r in g.iterrows():
        e_i = T.searchsorted(ts)
        if e_i >= len(T) - WIN - WAIT - 5: continue
        p0 = o[e_i]; side = r.side; R = 2 * r.atr_bp / 1e4 * p0
        if not np.isfinite(R) or R <= 0: continue
        H, L = swa.loc[ts, "swh"], swa.loc[ts, "swl"]
        for v in ("W0", "W1", "W2", "W3", "W4"):
            if ts < busy[v]: continue
            if v == "W0":
                fill_k, entry = e_i, p0
            else:
                if v == "W1": lvl = p0 - side * 0.5 * R
                elif v == "W2": lvl = p0 - side * 1.0 * R
                else:
                    if not (np.isfinite(H) and np.isfinite(L) and H > L): continue
                    f = 0.5 if v == "W3" else 0.618
                    lvl = (H - f * (H - L)) if side > 0 else (L + f * (H - L))
                    if side * (p0 - lvl) <= 0: continue        # level not on the retracement side: no order
                fill_k = None
                for k in range(e_i, min(e_i + WAIT, len(c) - 1)):
                    if (side > 0 and l[k] <= lvl - hs) or (side < 0 and h[k] >= lvl + hs):
                        fill_k = k; entry = min(o[k], lvl) if side > 0 else max(o[k], lvl); break
                if fill_k is None:
                    rows.append({"variant": v, "pair": pair, "t": ts, "filled": 0}); continue
            ex, why, k = manage(o, h, l, c, fill_k, entry, side, R)
            t_out = T[k] + pd.Timedelta(minutes=15); nights = max(0, (t_out.normalize() - T[fill_k].normalize()).days)
            net = side * (ex - entry) - spr - (0.5 * pip if why == "stop" else 0) - nights * FIN * entry
            # what the market-entry trade did for the same signal is in W0; also record the improvement in entry price
            rows.append({"variant": v, "pair": pair, "t": ts, "filled": 1, "net_pips": net / pip, "R": net / R, "why": why,
                         "better_entry_pips": side * (p0 - entry) / pip, "t_exit": t_out})
            busy[v] = t_out
    print(pair, flush=True)
X = pd.DataFrame(rows); X.to_parquet(E + "rr03_limit.parquet")


def summ(d):
    f = d[d.filled == 1]; yr = f.t.dt.year; by = f.groupby(yr).R.mean()
    out = {"orders": len(d), "fill rate %": round(d.filled.mean() * 100), "trades": len(f), "avg better entry pips": round(f.better_entry_pips.mean(), 1),
           "win%": round((f.R > 0).mean() * 100), "avg pips": round(f.net_pips.mean(), 1), "avg R": round(f.R.mean(), 3),
           "t": round(f.R.mean() / f.R.std() * np.sqrt(len(f)), 2), "yrs+": f"{(by > 0).sum()}/{len(by)}"}
    cap, peak, dd = 10000.0, 10000.0, 0.0
    for x in f.sort_values("t_exit").R:
        cap *= 1 + 0.01 * x; peak = max(peak, cap); dd = min(dd, cap / peak - 1)
    out["€10k @1%"] = round(cap); out["max DD"] = f"{dd:.0%}"
    return pd.Series(out)


pd.set_option("display.width", 250)
for lab, sel in [("DEV 2015-2023", X.t.dt.year <= 2023), ("CHECK 2024-2025Q1", X.t.dt.year >= 2024)]:
    for univ, us in [("all pairs", True), ("4 cheap pairs", X.pair.isin(CHEAP))]:
        print(f"\n=== {lab} — {univ}\n", X[sel & us].groupby("variant").apply(summ).to_string())
