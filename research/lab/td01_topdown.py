"""TD01 — top-down 4h/2h bias -> M15 BOS entry -> M15 swing stop -> 4h swing target (research/TD01_topdown_preregistration.md).
usage: python research/lab/td01_topdown.py <featureset: BASE|ALL> <start> <end> <out_prefix> [n_random]
"""
import glob, os, sys, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); from eda04_common import kept_features
warnings.filterwarnings("ignore")
E = "/home/claude/eda/"
FS, START, END, OUTP = sys.argv[1], pd.Timestamp(sys.argv[2], tz="UTC"), pd.Timestamp(sys.argv[3], tz="UTC"), sys.argv[4]
NRAND = int(sys.argv[5]) if len(sys.argv) > 5 else 0
M15DIR = os.environ.get("M15DIR", E + "data-m15/out/m15")
H1DIRS = [E + "data-h1/out/h1", E + "data-x/out/h1", E + "data-hold/out/h1", E + "data-xh/out/h1"]
PAIRS = ["eurusd", "gbpusd", "usdjpy", "usdchf", "eurchf", "euraud", "audusd", "eurgbp", "eurjpy", "gbpjpy", "gbpchf", "gbpaud", "chfjpy", "audjpy", "audchf"]
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)
FIN = 150 / 365


# ---------- 1) bias model: yearly walk-forward, predictions on every H1 bar
def predictions():
    cache = Path(E + f"td01_pred_{FS}.parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    P = pd.read_parquet(E + "pairs_full.parquet")
    base = [f for f in kept_features(P, E + "out3_15/features_dropped.csv") if not f.startswith("cs_F_")]
    N = pd.read_parquet(E + "feat8.parquet")
    cols = base + (list(N.columns) if FS == "ALL" else [])
    X = P[base].astype("float32")
    if FS == "ALL":
        X = X.join(N.astype("float32"))
    pairs = sorted(P.index.get_level_values("pair").unique())
    X["pair_id"] = pd.Categorical(P.index.get_level_values("pair"), categories=pairs).codes
    t = P.index.get_level_values("time"); pos = P.groupby(level="pair").cumcount().to_numpy()
    grid = (pos % 4 == 0) & P.y_4.notna().to_numpy() & (P.y_4.to_numpy() != 0)
    out = pd.Series(np.nan, index=P.index)
    for yr in range(2014, 2027):
        s = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        tr = grid & (t < s - pd.Timedelta(hours=5)) & (t >= pd.Timestamp("2010-03-01", tz="UTC")); te = t.year == yr
        m = lgb.LGBMClassifier(**PARAMS).fit(X.loc[tr, cols + ["pair_id"]], (P.y_4[tr] > 0).astype(int), categorical_feature=["pair_id"])
        out[te] = m.predict_proba(X.loc[te, cols + ["pair_id"]])[:, 1]
        print("bias model", yr, flush=True)
    keep = pd.DataFrame({"p": out}).join(P[["atr_bp", "spread_bp", "h4_smc_trend"]]).join(N[["h2_premdisc"]])
    keep.to_parquet(cache)
    return keep


# ---------- price data
def load_m15(pair):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15DIR}/{pair}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs])
        df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(minutes=15)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); m["vol"] = b.volume
    return m[(m.vol > 0)].dropna()


def load_h1_close(pair):
    fs = sorted(f for d in H1DIRS for f in glob.glob(f"{d}/{pair}-h1-bid-20*.csv*") if os.path.getsize(f) > 60)
    df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
    df = df[~df.index.duplicated()].sort_index(); return df[df.volume > 0]


def fractal_known(h, l, k):
    """swing high/low levels known at each bar (a swing at j is confirmed at j+k)."""
    n = len(h); sh = np.full(n, np.nan); sl = np.full(n, np.nan); ch = cl = np.nan
    for t in range(n):
        j = t - k
        if j - k >= 0:
            if h[j] == h[j - k:t + 1].max(): ch = h[j]
            if l[j] == l[j - k:t + 1].min(): cl = l[j]
        sh[t], sl[t] = ch, cl
    return sh, sl


def h4_levels(pair):
    h1 = load_h1_close(pair)
    r = h1.resample("4h", label="right", closed="right").agg({"high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    r = r[r.volume > 0]
    sh, sl = fractal_known(r.high.to_numpy(), r.low.to_numpy(), 3)
    return pd.DataFrame({"h4_swh": sh, "h4_swl": sl}, index=r.index), h1.close


CACHE = {}


def run_pair(pair, B, rng=None):
    if pair not in CACHE:
        m = load_m15(pair)
        o, h, l, c = (m[x].to_numpy() for x in ["open", "high", "low", "close"])
        sh, sl = fractal_known(h, l, 2)
        CACHE[pair] = (o, h, l, c, sh, sl, m.index, *h4_levels(pair))
    o, h, l, c, sh, sl, times, L4, h1c = CACHE[pair]
    pip = 0.01 if "jpy" in pair else 0.0001
    b = B.xs(pair, level="pair")
    b = b[(b.index >= START) & (b.index < END) & (b.index.hour % 2 == 0)]
    lv = L4.reindex(b.index, method="ffill"); px = h1c.reindex(b.index, method="ffill")
    trades = []; busy = pd.Timestamp("1970-01-01", tz="UTC")
    for T, r in b.iterrows():
        if T < busy or not np.isfinite(r.p): continue
        if rng is None:
            side = 1 if (r.p >= 0.55 and r.h4_smc_trend == 1 and r.h2_premdisc < 0.5) else \
                  -1 if (r.p <= 0.45 and r.h4_smc_trend == -1 and r.h2_premdisc > 0.5) else 0
        else:
            side = r.side_rand
        if side == 0: continue
        i0 = times.searchsorted(T, side="right"); i1 = times.searchsorted(T + pd.Timedelta(hours=2), side="right")
        trig = None
        for j in range(i0, min(i1, len(c) - 1)):
            lvl = sh[j - 1] if side > 0 else sl[j - 1]
            if np.isfinite(lvl) and ((side > 0 and c[j] > lvl) or (side < 0 and c[j] < lvl)):
                trig = j; break
        if trig is None: continue
        e_i = trig + 1; entry = o[e_i]; t_entry = times[e_i] - pd.Timedelta(minutes=15)
        stop = (sl[trig] - 0.5 * pip) if side > 0 else (sh[trig] + 0.5 * pip)
        risk = side * (entry - stop)
        atr_px = r.atr_bp / 1e4 * px[T]
        if not np.isfinite(risk) or risk < 0.3 * atr_px or risk > 1.5 * atr_px: continue
        cost_px = max(1.8 * pip, 1.5 * r.spread_bp / 1e4 * px[T])
        res = {}
        for v in ("A", "B", "C"):
            tgt = None; maxbars = 96
            if v == "A":
                lvl4 = lv.loc[T, "h4_swh"] if side > 0 else lv.loc[T, "h4_swl"]
                if not np.isfinite(lvl4) or side * (lvl4 - entry) <= 0: res[v] = None; continue
                rr = side * (lvl4 - entry) / risk
                if rr < 1.5: res[v] = None; continue
                tgt = entry + side * min(rr, 4.0) * risk
            elif v == "B":
                tgt = entry + side * 2 * risk
            else:
                maxbars = 16
            ex, why, k_exit = None, "time", min(e_i + maxbars - 1, len(c) - 1)
            for k in range(e_i, min(e_i + maxbars, len(c))):
                if side > 0:
                    if o[k] <= stop: ex, why = o[k], "stop"
                    elif l[k] <= stop: ex, why = stop, "stop"
                    elif tgt is not None and h[k] >= tgt: ex, why = tgt, "target"
                else:
                    if o[k] >= stop: ex, why = o[k], "stop"
                    elif h[k] >= stop: ex, why = stop, "stop"
                    elif tgt is not None and l[k] <= tgt: ex, why = tgt, "target"
                if ex is not None: k_exit = k; break
            if ex is None: ex = c[k_exit]
            t_exit = times[k_exit]
            nights = sum(1 for d in pd.date_range(t_entry.floor("D") + pd.Timedelta(hours=22), t_exit, freq="D") if t_entry < d <= t_exit)
            gross_px = side * (ex - entry)
            net_px = gross_px - cost_px - (0.5 * pip if why == "stop" else 0) - nights * FIN / 1e4 * entry
            res[v] = {"R": net_px / risk, "net_pips": net_px / pip, "gross_pips": gross_px / pip, "risk_pips": risk / pip,
                      "why": why, "t_exit": t_exit}
        if all(x is None for x in res.values()): continue
        for v, x in res.items():
            if x is not None:
                trades.append({"variant": v, "pair": pair, "t_entry": t_entry, "side": side, **x})
        ex_times = [x["t_exit"] for x in res.values() if x is not None]
        busy = max(ex_times)
    return trades


def summarize(T):
    rows = []
    for v, g in T.groupby("variant"):
        g = g.sort_values("t_entry"); yr = g.t_entry.dt.year
        cov = (g.t_entry >= "2020-02-15") & (g.t_entry <= "2020-06-30")
        eq = {}
        for risk in (0.01, 0.03):
            cap, peak, mdd = 10000.0, 10000.0, 0.0
            for x in g.R:
                cap *= 1 + risk * x; peak = max(peak, cap); mdd = min(mdd, cap / peak - 1)
            eq[f"€10k@{int(risk * 100)}%"] = round(cap); eq[f"DD@{int(risk * 100)}%"] = f"{mdd:.0%}"
        by = g.groupby(yr).R.mean()
        rows.append({"variant": v, "trades": len(g), "trades/yr": round(len(g) / max(yr.nunique(), 1)), "win": round((g.R > 0).mean(), 3),
                     "stop%": round((g.why == "stop").mean(), 2), "target%": round((g.why == "target").mean(), 2),
                     "avg_R": round(g.R.mean(), 3), "t": round(g.R.mean() / g.R.std() * np.sqrt(len(g)), 2),
                     "net_pips": round(g.net_pips.mean(), 1), "risk_pips": round(g.risk_pips.median(), 1),
                     "yrs+": f"{(by > 0).sum()}/{len(by)}", "avg_R_exCOVID": round(g.R[~cov].mean(), 3), **eq})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    B = predictions()
    allt = []
    for p in PAIRS:
        tr = run_pair(p, B); allt += tr; print(p, len(tr), flush=True)
    T = pd.DataFrame(allt); T.to_csv(f"{OUTP}_trades.csv", index=False)
    S = summarize(T); pd.set_option("display.width", 250); print(S.to_string(index=False)); S.to_csv(f"{OUTP}_summary.csv", index=False)
    if NRAND:
        rng = np.random.default_rng(0); means = {v: [] for v in "ABC"}
        Bsub = B[(B.index.get_level_values("time") >= START) & (B.index.get_level_values("time") < END)]
        for d in range(NRAND):
            Br = Bsub.copy()
            real = ((Br.p >= 0.55) & (Br.h4_smc_trend == 1) & (Br.h2_premdisc < 0.5)) | ((Br.p <= 0.45) & (Br.h4_smc_trend == -1) & (Br.h2_premdisc > 0.5))
            Br["side_rand"] = np.where(real, rng.choice([-1, 1], size=len(Br)), 0)  # same bias times, random direction
            R = pd.DataFrame(sum((run_pair(p, Br, rng=rng) for p in PAIRS), []))
            for v in "ABC":
                if len(R) and (R.variant == v).any(): means[v].append(R[R.variant == v].R.mean())
            print("random draw", d, {v: round(np.mean(x), 3) for v, x in means.items() if x}, flush=True)
        print("random p95 avg_R:", {v: round(np.percentile(x, 95), 3) for v, x in means.items() if x})
