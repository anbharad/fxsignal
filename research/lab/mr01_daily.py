"""MR01 — daily mean reversion, ONE trade at a time, strict stop (rules fixed before running, see docstring in chat 2026-12-23).
Each day at 22:00 UTC: stretch = (close - SMA20) / ATR14 (daily, mid). Pick the pair with the largest |stretch| > 2.
Fade it at the close. V1: stop 1 ATR, exit next close. V2: stop 0.5 ATR, exit next close.
V3: stop 1 ATR, target = SMA20 at entry or 1 ATR (nearer), max 5 days. Stops/targets checked on H1 mid path,
stop first if both in one hour. Cost: max(1.8 pip, 1.5x spread) round trip + 0.5 pip on stop exits + 1.5% p.a. per night.
Random baseline: same entry days, random pair + direction, same exit logic, 300 draws.
"""
import glob, os, sys
import numpy as np, pandas as pd
DIRS = ["/home/claude/eda/data-h1/out/h1", "/home/claude/eda/data-x/out/h1", "/home/claude/eda/data-hold/out/h1", "/home/claude/eda/data-xh/out/h1"]
PAIRS = ["eurusd","gbpusd","usdjpy","usdchf","eurchf","euraud","audusd","eurgbp","eurjpy","gbpjpy","gbpchf","gbpaud","chfjpy","audjpy","audchf"]
END = pd.Timestamp("2026-12-17", tz="UTC")

def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for d in DIRS for f in glob.glob(f"{d}/{p}-h1-{side}-20[0-2][0-9].csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs])
        df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    h = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]})
    h["spr"] = a.close - b.close; h["vol"] = b.volume
    return h[(h.vol > 0) & (h.index < END)].dropna()

H = {p: load(p) for p in PAIRS}
# daily bars ending 22:00 UTC
D = {}
for p, h in H.items():
    k = (h.index - pd.Timedelta(hours=22) - pd.Timedelta(seconds=1)).floor("D") + pd.Timedelta(days=1, hours=22)
    d = h.groupby(k).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                         spr=("spr", "median"), n=("close", "size"))
    d = d[d.n >= 12]
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["sma"] = d.close.rolling(20).mean()
    d["z"] = (d.close - d.sma) / d.atr
    D[p] = d
days = sorted(set().union(*[set(d.index) for d in D.values()]))
days = [x for x in days if x >= pd.Timestamp("2010-01-01", tz="UTC")]
Z = pd.DataFrame({p: D[p].z for p in PAIRS}).reindex(days)
pip = {p: (0.01 if "jpy" in p else 0.0001) for p in PAIRS}

def sim(p, t0, side, variant, rng=None):
    d = D[p]; h = H[p]
    if t0 not in d.index: return None
    r = d.loc[t0]; e = r.close; atr = r.atr
    cost_bp = max(1.8 * pip[p], 1.5 * r.spr) / e * 1e4
    k = 0.5 if variant == "V2" else 1.0
    stop = e - side * k * atr
    maxd = 5 if variant == "V3" else 1
    tgt = None
    if variant == "V3":
        dist = min(abs(r.sma - e), atr); tgt = e + side * dist
    di = d.index.get_loc(t0)
    if di + maxd >= len(d): return None
    t_end = d.index[di + maxd]
    path = h[(h.index > t0) & (h.index <= t_end)]
    exit_px, why, t_exit = None, "time", t_end
    for ts, b in path.iterrows():
        hit_stop = (b.low <= stop) if side > 0 else (b.high >= stop)
        hit_tgt = tgt is not None and ((b.high >= tgt) if side > 0 else (b.low <= tgt))
        if hit_stop:
            gap = (b.open < stop) if side > 0 else (b.open > stop)
            exit_px = b.open if gap else stop; why = "stop"; t_exit = ts; break
        if hit_tgt:
            exit_px = tgt; why = "target"; t_exit = ts; break
    if exit_px is None: exit_px = d.loc[t_end].close
    gross = side * np.log(exit_px / e) * 1e4
    slip = 0.5 * pip[p] / e * 1e4 if why == "stop" else 0.0
    nights = max(1, (t_exit.normalize() - t0.normalize()).days)
    net = gross - cost_bp - slip - nights * 150 / 365
    R = k * atr / e * 1e4
    return {"pair": p, "t0": t0, "side": side, "why": why, "gross_bp": gross, "net_bp": net, "R_bp": R, "net_R": net / R, "t_exit": t_exit}

def run(variant, start, end, random=False, rng=None):
    out = []; busy = pd.Timestamp("1970-01-01", tz="UTC")
    for t0 in Z.index:
        if t0 < start or t0 >= end or t0 < busy: continue
        z = Z.loc[t0].dropna()
        if z.empty or z.abs().max() <= 2: continue
        if random:
            p = rng.choice(z.index); side = rng.choice([-1, 1])
        else:
            p = z.abs().idxmax(); side = -int(np.sign(z[p]))
        res = sim(p, t0, side, variant)
        if res:
            out.append(res)
            busy = res["t_exit"]  # one trade at a time: next entry only at a daily close at/after the exit
    return pd.DataFrame(out)

def summ(T, label):
    if T.empty: return {"set": label, "trades": 0}
    yrs = T.t0.dt.year; by = T.groupby(yrs).net_bp.mean()
    eq = {}
    for risk in (0.01, 0.02):
        cap = 1500.0
        for x in T.net_R: cap *= (1 + risk * x)
        eq[f"€1500@{int(risk*100)}%"] = round(cap)
    return {"set": label, "trades": len(T), "trades/yr": round(len(T) / yrs.nunique(), 0), "hit": round((T.net_bp > 0).mean(), 3),
            "stopped": round((T.why == "stop").mean(), 2), "gross_bp": round(T.gross_bp.mean(), 2), "net_bp": round(T.net_bp.mean(), 2),
            "net_R": round(T.net_R.mean(), 3), "t": round(T.net_bp.mean() / T.net_bp.std() * np.sqrt(len(T)), 2),
            "yrs+": f"{(by > 0).sum()}/{len(by)}", **eq}

rows = []; rand = {}
S0, S1, S2 = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"), END
for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["V1", "V2", "V3"]):
    for lab, a, b in [("2010-23", S0, S1), ("2024-26", S1, S2)]:
        T = run(v, a, b); T.to_csv(f"/home/claude/eda/mr01_{v}_{lab}.csv", index=False)
        rows.append({"variant": v, **summ(T, lab)})
    rng = np.random.default_rng(0)
    g = [run(v, S0, S1, True, rng).gross_bp.mean() for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300)]
    rand[v] = np.percentile(g, [50, 95])
R = pd.DataFrame(rows); pd.set_option("display.width", 250); print(R.to_string(index=False))
print("\nrandom pair/direction, same days and exits, 2010-23 gross bp/trade (median, p95):", {k: np.round(v, 2).tolist() for k, v in rand.items()})
R.to_csv("/home/claude/eda/mr01_summary.csv", index=False)
