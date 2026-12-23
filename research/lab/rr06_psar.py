"""RR06 — Parabolic SAR (H1, 0.02/0.02/0.2) at the reversal point.
A) Trades that went >= 30 pips against (RR01 variant D): did the SAR flip our way at the reversal? how often did it flip falsely?
B) Rule test on ALL RR01 signals: wait for the H1 SAR to flip our way (within 24h), enter at that bar's close.
   B1 exit = SAR stop (trailing, stop-and-exit); B2 = fixed stop 2xATR (signal's risk) + 2R target. Max hold 72h.
   Control: the same SAR entries on every SAR flip in the data, no model ("SAR alone")."""
import glob, os
import numpy as np, pandas as pd
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"; OUT = "/home/claude/tb/results/rr06/"; os.makedirs(OUT, exist_ok=True)
SPREAD = {"eurusd": 0.7, "audusd": 0.6, "audjpy": 0.6, "usdjpy": 1.4, "eurchf": 1.5, "eurgbp": 2.0, "gbpjpy": 2.3,
          "gbpchf": 2.4, "chfjpy": 2.8, "eurjpy": 3.2, "gbpusd": 5.0, "euraud": 6.6, "usdchf": 6.8, "audchf": 3.0, "gbpaud": 3.0}
T = pd.read_parquet(E + "rr01_D_with_mae.parquet").reset_index(drop=True)


def load_h1(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); m["vol"] = b.volume
    m = m[m.vol > 0].dropna()
    h = m.resample("1h", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return h


def psar(hi, lo, af0=0.02, step=0.02, amax=0.2):
    n = len(hi); sar = np.empty(n); tr = np.empty(n, dtype=np.int8)   # sar[k] = stop level valid DURING bar k; tr[k] = trend after bar k
    up = True; ep = hi[0]; s = lo[0]; af = af0; sar[0] = s; tr[0] = 1
    for k in range(1, n):
        s = s + af * (ep - s)
        if up:
            s = min(s, lo[k - 1], lo[k - 2] if k > 1 else lo[k - 1])
            sar[k] = s
            if lo[k] <= s: up = False; s = ep; ep = lo[k]; af = af0
            elif hi[k] > ep: ep = hi[k]; af = min(af + step, amax)
        else:
            s = max(s, hi[k - 1], hi[k - 2] if k > 1 else hi[k - 1])
            sar[k] = s
            if hi[k] >= s: up = True; s = ep; ep = hi[k]; af = af0
            elif lo[k] < ep: ep = lo[k]; af = min(af + step, amax)
        tr[k] = 1 if up else -1
    return sar, tr


def sim(o, h, l, c, sar, f, side, stop_dist, mode, cost, maxh=72):
    """enter at close of bar f; B1: exit when price touches sar[k] (k>f); B2: fixed stop/2R target. returns net pips (price units)."""
    e = c[f]; n = len(c)
    if mode == "B2": st = e - side * stop_dist; tg = e + side * 2 * stop_dist
    for k in range(f + 1, min(f + 1 + maxh, n)):
        if mode == "B1":
            lvl = sar[k]
            if (side > 0 and l[k] <= lvl) or (side < 0 and h[k] >= lvl):
                x = min(o[k], lvl) if side > 0 else max(o[k], lvl); return side * (x - e) - cost, k - f
        else:
            if (side > 0 and l[k] <= st) or (side < 0 and h[k] >= st):
                x = min(o[k], st) if side > 0 else max(o[k], st); return side * (x - e) - cost, k - f
            if (side > 0 and h[k] >= tg) or (side < 0 and l[k] <= tg): return side * (tg - e) - cost, k - f
    k = min(f + maxh, n - 1); return side * (c[k] - e) - cost, k - f


A, B, C = [], [], []
for p, g in T.groupby("pair"):
    H = load_h1(p); hi, lo, o, cl = (H[x].to_numpy() for x in ("high", "low", "open", "close")); TT = H.index
    pip = 0.01 if "jpy" in p else 0.0001; cost = (SPREAD[p] + 0.5) * pip
    sar, tr = psar(hi, lo)
    atr = pd.Series(np.maximum(hi - lo, np.maximum(abs(hi - np.r_[cl[0], cl[:-1]]), abs(lo - np.r_[cl[0], cl[:-1]])))).rolling(14).mean().to_numpy()
    flip_up = np.r_[False, (tr[1:] == 1) & (tr[:-1] == -1)]; flip_dn = np.r_[False, (tr[1:] == -1) & (tr[:-1] == 1)]
    for i, r in g.iterrows():
        sd = int(r.side); a = TT.searchsorted(r.t) - 1          # last completed H1 bar before entry (entry is at its close)
        if a < 20: continue
        fl = flip_up if sd > 0 else flip_dn
        # ---- A) reversal-point study for trades >= 30 pips against
        if r.mae_pips >= 30:
            b = TT.searchsorted(r.t_exit, side="right") - 1
            seg_lo = lo[a + 1:b + 1] if sd > 0 else -hi[a + 1:b + 1]
            if len(seg_lo):
                kr = a + 1 + int(np.argmin(seg_lo))                 # H1 bar of the worst price
                fk = [k for k in range(a + 1, b + 1) if fl[k]]
                before = [k for k in fk if k < kr]; after = [k for k in fk if k >= kr]
                first_after = after[0] if after else None
                A.append({"pair": p, "came_back": int(r.R > 0), "sar_with_us_at_entry": int(tr[a] == sd),
                          "flips_our_way_before_reversal": len(before), "flip_after_reversal": int(first_after is not None),
                          "hours_rev_to_flip": (first_after - kr) if first_after is not None else np.nan,
                          "pips_from_extreme_to_flip_close": (sd * (cl[first_after] - (lo[kr] if sd > 0 else hi[kr])) / pip) if first_after is not None else np.nan,
                          "R": r.R, "net_pips": r.net_pips})
        # ---- B) rule: wait for flip our way within 24h (if SAR already with us at signal -> 'already' bucket, enter now)
        if tr[a] == sd: f, bucket = a, "SAR already with us -> enter now"
        else:
            ks = [k for k in range(a + 1, min(a + 25, len(tr))) if fl[k]]
            if not ks: B.append({"pair": p, "year": r.t.year, "bucket": "no flip in 24h -> skip", "base_pips": r.net_pips}); continue
            f, bucket = ks[0], "waited for SAR flip"
        stop_dist = r.risk_pips * pip
        r1, h1 = sim(o, hi, lo, cl, sar, f, sd, stop_dist, "B1", cost); r2, _ = sim(o, hi, lo, cl, sar, f, sd, stop_dist, "B2", cost)
        B.append({"pair": p, "year": r.t.year, "bucket": bucket, "base_pips": r.net_pips, "B1_pips": r1 / pip, "B1_hours": h1,
                  "B2_pips": r2 / pip, "risk_pips": r.risk_pips, "wait_h": f - a})
    # ---- control: every SAR flip in 2014-2026, both directions, no model
    for k in np.where(flip_up | flip_dn)[0]:
        if TT[k].year < 2014 or k < 20 or np.isnan(atr[k]): continue
        sd = 1 if flip_up[k] else -1
        r1, _ = sim(o, hi, lo, cl, sar, k, sd, 2 * atr[k], "B1", cost); r2, _ = sim(o, hi, lo, cl, sar, k, sd, 2 * atr[k], "B2", cost)
        C.append({"pair": p, "year": TT[k].year, "B1_pips": r1 / pip, "B2_pips": r2 / pip, "risk_pips": 2 * atr[k] / pip})
    print(p, flush=True)

A, B, C = pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(C)
for n_, d in (("A", A), ("B", B), ("C", C)): d.to_parquet(OUT + f"rr06_{n_}.parquet")
pd.set_option("display.width", 220)
print("\n=== A) trades >= 30 pips against: SAR at the reversal ===")
ga = A.groupby("came_back").agg(n=("R", "size"), sar_with_us_at_entry=("sar_with_us_at_entry", "mean"),
                                any_false_flip_before_rev=("flips_our_way_before_reversal", lambda x: (x > 0).mean()),
                                avg_false_flips=("flips_our_way_before_reversal", "mean"), flip_after_rev=("flip_after_reversal", "mean"),
                                med_hours_to_flip=("hours_rev_to_flip", "median"), med_pips_given_up=("pips_from_extreme_to_flip_close", "median"))
print(ga.round(2).to_string())
print("\n=== B) rule on all RR01 signals (net pips per trade, costs in) ===")
B["period"] = np.where(B.year <= 2023, "2014-2023", "2024-2026")
gb = B.groupby(["period", "bucket"]).agg(n=("base_pips", "size"), base=("base_pips", "mean"), B1_SAR_exit=("B1_pips", "mean"),
                                        B2_2R=("B2_pips", "mean"), med_wait_h=("wait_h", "median"))
print(gb.round(1).to_string())
w = B[B.bucket == "waited for SAR flip"]
print("\nyears positive (waited, B1 / B2):", (w.groupby("year").B1_pips.mean() > 0).sum(), "/", (w.groupby("year").B2_pips.mean() > 0).sum(), "of", w.year.nunique())
for col in ("B1_pips", "B2_pips"):
    x = w[col]; print(f"waited {col}: mean {x.mean():.2f} pips, t {x.mean() / x.std() * np.sqrt(len(x)):.2f}, win {(x > 0).mean():.0%}")
print("\n=== C) control: every H1 SAR flip, no model ===")
C["period"] = np.where(C.year <= 2023, "2014-2023", "2024-2026")
print(C.groupby("period").agg(n=("B1_pips", "size"), B1_SAR_exit=("B1_pips", "mean"), B2_2R=("B2_pips", "mean")).round(2).to_string())
