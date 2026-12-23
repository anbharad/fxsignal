"""EDA08 — extra feature families (causal; all values known at the H1 bar close):
SMA (H1/H4/D1 distances, golden-cross state), support/resistance (daily pivots, prior day/week high-low, round numbers),
Fibonacci retracement of the last confirmed H4 and D1 swing leg, candle patterns (H1/H2/H4), 2h timeframe indicators + SMC,
risk sentiment (VIX, S&P 500, gold, DXY, US Treasuries moves from the EDA02 panel).
usage: python research/lab/eda08_features.py <out.parquet> <panel.parquet> <h1_dir> [<h1_dir> ...]   env CUTOFF
"""
import glob, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")
OUT, PANEL, DIRS = sys.argv[1], sys.argv[2], sys.argv[3:]
CUT = pd.Timestamp(os.environ.get("CUTOFF", "2026-12-17"), tz="UTC")


def load(pair):
    sides = {}
    for side in ("bid", "ask"):
        fs = [f for d in DIRS for f in glob.glob(f"{d}/{pair}-h1-{side}-20[0-2][0-9].csv*") if os.path.getsize(f) > 60]
        if not fs:
            return None
        df = pd.concat([pd.read_csv(f) for f in sorted(fs)])
        df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
        sides[side] = df[~df.index.duplicated()].sort_index().drop(columns="timestamp")
    b, a = sides["bid"], sides["ask"].reindex(sides["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]})
    m["volume"] = b["volume"]
    return m[(m.volume > 0) & (m.index < CUT) & (m.high >= m.low)].dropna()


def atr(m, n=14):
    tr = pd.concat([m.high - m.low, (m.high - m.close.shift()).abs(), (m.low - m.close.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def resample(m, rule):
    r = m.resample(rule, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return r[r.volume > 0]


def to_h1(g, idx, last_ok):
    g = g[g.index <= last_ok]
    return g.reindex(idx, method="ffill")


def candles(m, pre):
    o, h, l, c = m.open, m.high, m.low, m.close
    rng = (h - l).replace(0, np.nan); body = (c - o).abs()
    up, dn = h - np.maximum(o, c), np.minimum(o, c) - l
    po, pc, ph, pl = o.shift(), c.shift(), h.shift(), l.shift()
    f = pd.DataFrame(index=m.index)
    f["engulf"] = np.where((c > o) & (pc < po) & (c >= po) & (o <= pc), 1, np.where((c < o) & (pc > po) & (c <= po) & (o >= pc), -1, 0))
    f["hammer"] = np.where((dn >= 2 * body) & (up <= 0.3 * rng) & (body > 0), 1, 0) - np.where((up >= 2 * body) & (dn <= 0.3 * rng) & (body > 0), 1, 0)
    f["doji"] = (body <= 0.1 * rng).astype(int)
    f["inside"] = ((h <= ph) & (l >= pl)).astype(int)
    f["outside"] = ((h > ph) & (l < pl)).astype(int)
    b2o, b2c = o.shift(2), c.shift(2)
    small1 = (pc - po).abs() <= 0.3 * (b2c - b2o).abs()
    f["star"] = np.where((b2c < b2o) & small1 & (c > o) & (c > (b2o + b2c) / 2), 1,
                         np.where((b2c > b2o) & small1 & (c < o) & (c < (b2o + b2c) / 2), -1, 0))
    f["three"] = np.where((c > o) & (pc > po) & (b2c > b2o) & (c > pc) & (pc > b2c), 1,
                          np.where((c < o) & (pc < po) & (b2c < b2o) & (c < pc) & (pc < b2c), -1, 0))
    f["marubozu"] = np.where((body >= 0.9 * rng) & (c > o), 1, np.where((body >= 0.9 * rng) & (c < o), -1, 0))
    return f.add_prefix(pre)


def swings(m, k=3):
    """last confirmed swing high/low and their times (fractal k; known k bars later)."""
    h, l = m.high.to_numpy(), m.low.to_numpy(); n = len(h)
    sh, sl, tsh, tsl = (np.full(n, np.nan) for _ in range(4))
    cur_h = cur_l = np.nan; t_h = t_l = np.nan
    for t in range(n):
        j = t - k
        if j - k >= 0:
            if h[j] == h[j - k:t + 1].max(): cur_h, t_h = h[j], j
            if l[j] == l[j - k:t + 1].min(): cur_l, t_l = l[j], j
        sh[t], sl[t], tsh[t], tsl[t] = cur_h, cur_l, t_h, t_l
    return sh, sl, tsh, tsl


def fib(m, a, pre):
    sh, sl, tsh, tsl = swings(m)
    c = m.close.to_numpy(); rng = sh - sl
    upleg = tsh > tsl  # low then high = up leg, retracement measured down from the high
    retr = np.where(upleg, (sh - c) / rng, (c - sl) / rng)
    levels = np.array([0.236, 0.382, 0.5, 0.618, 0.786])
    d = np.abs(retr[:, None] - levels[None, :]) * rng[:, None] / a.to_numpy()[:, None]
    f = pd.DataFrame(index=m.index)
    f["retr"] = np.where(rng > 0, retr, np.nan)
    f["legdir"] = np.where(upleg, 1, -1)
    f["dist_near_fib_atr"] = np.nanmin(d, axis=1)
    f["golden"] = ((retr >= 0.5) & (retr <= 0.618)).astype(int) * f["legdir"]
    f["leg_atr"] = rng / a.to_numpy()
    return f.add_prefix(pre)


def build(pair):
    m = load(pair)
    if m is None or len(m) < 5000:
        return None
    a1 = atr(m); c = m.close
    F = pd.DataFrame(index=m.index)
    # --- SMA
    for n in (20, 50, 100, 200):
        F[f"sma{n}_atr"] = (c - c.rolling(n).mean()) / a1
    F["sma20_slope_atr"] = c.rolling(20).mean().diff(5) / a1
    last = m.index[-1]
    for rule, pre in (("4h", "h4_"), ("1D", "d1_")):
        r = resample(m, rule); ar = atr(r)
        g = pd.DataFrame(index=r.index)
        for n in (20, 50, 100, 200):
            g[f"sma{n}_atr"] = (r.close - r.close.rolling(n).mean()) / ar
        g["golden_cross"] = np.sign(r.close.rolling(50).mean() - r.close.rolling(200).mean())
        x = g["golden_cross"]; g["bars_since_cross"] = x.groupby((x != x.shift()).cumsum()).cumcount().clip(upper=500)
        g = pd.concat([g, candles(r, "cdl_"), fib(r, ar, "fib_")], axis=1)
        F = F.join(to_h1(g.add_prefix(pre), m.index, last))
    # --- 2h timeframe: indicators + candles + SMC-lite
    r2 = resample(m, "2h"); a2 = atr(r2)
    g2 = pd.DataFrame(index=r2.index)
    from ta.trend import ADXIndicator, macd_diff
    from ta.momentum import rsi
    g2["rsi14"] = rsi(r2.close, 14); adx = ADXIndicator(r2.high, r2.low, r2.close, 14)
    g2["adx"], g2["di_diff"] = adx.adx(), adx.adx_pos() - adx.adx_neg()
    g2["macd_hist_atr"] = macd_diff(r2.close) / a2
    g2["ema20_atr"] = (r2.close - r2.close.ewm(span=20, adjust=False).mean()) / a2
    g2["ret1_bp"] = np.log(r2.close).diff() * 1e4
    sh, sl, _, _ = swings(r2)
    g2["dist_swh_atr"], g2["dist_swl_atr"] = (sh - r2.close) / a2, (r2.close - sl) / a2
    g2["premdisc"] = (r2.close - sl) / (sh - sl)
    g2 = pd.concat([g2, candles(r2, "cdl_")], axis=1)
    F = F.join(to_h1(g2.add_prefix("h2_"), m.index, last))
    F = F.join(candles(m, "h1cdl_"))
    # --- support / resistance
    d = resample(m, "1D")
    piv = pd.DataFrame(index=d.index)
    P = (d.high + d.low + d.close) / 3
    piv["P"], piv["R1"], piv["S1"] = P, 2 * P - d.low, 2 * P - d.high
    piv["R2"], piv["S2"] = P + (d.high - d.low), P - (d.high - d.low)
    piv["PDH"], piv["PDL"] = d.high, d.low
    # FX week ends Friday 22:00 UTC. (pandas "W-FRI" resample puts the WHOLE Friday into the bin labelled Fri 00:00,
    # which leaked Friday's future high/low - fixed 2026-12-23.)
    t = m.index; dow = t.weekday
    wk_end = t.normalize() + pd.to_timedelta((4 - dow) % 7, unit="D") + pd.Timedelta(hours=22)
    wk_end = wk_end.where(wk_end >= t, wk_end + pd.Timedelta(days=7))
    w = m.groupby(wk_end).agg(high=("high", "max"), low=("low", "min"))
    pw = pd.DataFrame({"PWH": w.high, "PWL": w.low}, index=w.index)  # indexed by week-end time: known from then on
    piv = to_h1(piv, m.index, last); pw = to_h1(pw, m.index, last)
    for k in ["P", "R1", "S1", "R2", "S2", "PDH", "PDL"]:
        F[f"sr_{k}_atr"] = (c - piv[k]) / a1
    for k in ["PWH", "PWL"]:
        F[f"sr_{k}_atr"] = (c - pw[k]) / a1
    lv = piv[["P", "R1", "S1", "R2", "S2", "PDH", "PDL"]].join(pw)
    F["sr_nearest_atr"] = (lv.sub(c, axis=0).abs().min(axis=1)) / a1
    pip = 0.01 if "jpy" in pair else 0.0001
    big = 100 * pip; half = 50 * pip
    F["round00_dist_atr"] = ((c / big - np.round(c / big)) * big).abs() / a1
    F["round50_dist_atr"] = ((c / half - np.round(c / half)) * half).abs() / a1
    F["pair"] = pair
    return F.astype({k: "float32" for k in F.columns if k != "pair"})


panel = pd.read_parquet(PANEL)
drv = [c for c in panel.columns if c.startswith("D_") and any(s in c for s in ("volidxusd", "usa500idxusd", "xauusd", "dollaridxusd", "ustbondtrusd"))]
R = panel[drv].groupby(level="time").first()  # driver moves are the same for every currency
R = R[R.index < CUT].add_prefix("risk_")
pairs = sorted({os.path.basename(f).split("-")[0] for d in DIRS for f in glob.glob(f"{d}/*-h1-bid-*")})
parts = []
for p in pairs:
    F = build(p)
    if F is None:
        continue
    F = F.join(R.reindex(F.index))
    parts.append(F); print(p, F.shape, flush=True)
out = pd.concat(parts); out.index.name = "time"
out = out.set_index("pair", append=True)
out = out[out.index.get_level_values("time") >= pd.Timestamp("2010-01-01", tz="UTC")]
out.to_parquet(OUT); print("rows", len(out), "new features", out.shape[1])
