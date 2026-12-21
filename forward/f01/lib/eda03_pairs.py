"""EDA03 — pair-level prediction features (exploratory, no gates).
Technical indicators (ta), tick volume, spread, Smart-Money-Concept structure, H4/D1 context,
and currency-strength differentials from the EDA02 panel. All features use data up to the bar close only.

usage: python research/lab/eda03_pairs.py <out_parquet> <eda02_panel.parquet> <h1_dir> [<h1_dir> ...]
env CUTOFF=YYYY-MM-DD truncates input (leak test).
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import ta

warnings.filterwarnings("ignore")
OUT, PANEL, DIRS = sys.argv[1], sys.argv[2], sys.argv[3:]
CUT = pd.Timestamp(os.environ.get("CUTOFF", "2024-01-01"), tz="UTC")
CCY = ["usd", "eur", "jpy", "gbp", "chf", "aud"]
HZ = [1, 4, 24]


def load(pair):
    sides = {}
    for side in ("bid", "ask"):
        fs = []
        for d in DIRS:
            fs += [f for f in glob.glob(f"{d}/{pair}-h1-{side}-20[0-2][0-9].csv*") if os.path.getsize(f) > 60]
        if not fs:
            return None
        df = pd.concat([pd.read_csv(f) for f in sorted(fs)])
        df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)  # bar close
        sides[side] = df[~df.index.duplicated()].sort_index().drop(columns="timestamp")
    b, a = sides["bid"], sides["ask"].reindex(sides["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]})
    m["volume"] = b["volume"]
    m["spread_bp"] = (a["close"] - b["close"]) / m["close"] * 1e4
    m = m[(m.volume > 0) & (m.index < CUT) & (m.high >= m.low)].dropna()
    return m


def indicators(m, pre=""):
    o, h, l, c, v = m.open, m.high, m.low, m.close, m.volume
    f = pd.DataFrame(index=m.index)
    atr = ta.volatility.average_true_range(h, l, c, 14)
    adx = ta.trend.ADXIndicator(h, l, c, 14)
    f["adx"] = adx.adx()
    f["di_diff"] = adx.adx_pos() - adx.adx_neg()
    f["adx_slope5"] = f["adx"].diff(5)
    f["rsi14"] = ta.momentum.rsi(c, 14)
    f["rsi7"] = ta.momentum.rsi(c, 7)
    f["macd_hist_atr"] = ta.trend.macd_diff(c) / atr
    st = ta.momentum.StochasticOscillator(h, l, c, 14, 3)
    f["stoch_k"], f["stoch_d"] = st.stoch(), st.stoch_signal()
    f["cci20"] = ta.trend.cci(h, l, c, 20)
    f["willr"] = ta.momentum.williams_r(h, l, c, 14)
    bb = ta.volatility.BollingerBands(c, 20, 2)
    f["bb_pct"], f["bb_width"] = bb.bollinger_pband(), bb.bollinger_wband()
    f["atr_bp"] = atr / c * 1e4
    f["atr_ratio"] = atr / ta.volatility.average_true_range(h, l, c, 100)
    kc = ta.volatility.KeltnerChannel(h, l, c, 20, 10)
    f["kc_pct"] = kc.keltner_channel_pband()
    for n in (20, 55):
        hi, lo = h.rolling(n).max(), l.rolling(n).min()
        f[f"donch{n}"] = (c - lo) / (hi - lo)
    ar = ta.trend.AroonIndicator(h, l, 25)
    f["aroon_osc"] = ar.aroon_indicator()
    ich = ta.trend.IchimokuIndicator(h, l, 9, 26, 52, visual=False)
    f["ichi_conv_atr"] = (c - ich.ichimoku_conversion_line()) / atr
    f["ichi_base_atr"] = (c - ich.ichimoku_base_line()) / atr
    f["ichi_cloud_atr"] = (c - pd.concat([ich.ichimoku_a(), ich.ichimoku_b()], axis=1).mean(axis=1)) / atr
    for n in (20, 50, 200):
        f[f"ema{n}_atr"] = (c - c.ewm(span=n, adjust=False).mean()) / atr
    lr = np.log(c)
    for n in (1, 4, 24, 120):
        f[f"ret{n}_bp"] = (lr - lr.shift(n)) * 1e4
    f["ret24_z"] = f["ret24_bp"] / (f["ret1_bp"].rolling(500).std() * np.sqrt(24))
    f["body_atr"] = (c - o) / atr
    f["upwick_atr"] = (h - np.maximum(o, c)) / atr
    f["dnwick_atr"] = (np.minimum(o, c) - l) / atr
    # tick volume
    f["vol_z100"] = (v - v.rolling(100).mean()) / v.rolling(100).std()
    f["vol_ratio24_240"] = v.rolling(24).mean() / v.rolling(240).mean()
    obv = ta.volume.on_balance_volume(c, v)
    f["obv_slope24"] = obv.diff(24) / v.rolling(24).sum()
    f["mfi14"] = ta.volume.money_flow_index(h, l, c, v, 14)
    f["cmf20"] = ta.volume.chaikin_money_flow(h, l, c, v, 20)
    f["vwap_dist_atr"] = (c - (c * v).rolling(24).sum() / v.rolling(24).sum()) / atr
    return f.add_prefix(pre), atr


def smc(m, atr, k=3, pre="smc_"):
    """Causal SMC: a k-bar fractal swing at t-k is only known at bar t."""
    h, l, c, o = m.high.to_numpy(), m.low.to_numpy(), m.close.to_numpy(), m.open.to_numpy()
    a = atr.to_numpy()
    n = len(c)
    out = {x: np.full(n, np.nan) for x in [
        "dist_swh_atr", "dist_swl_atr", "premdisc", "trend", "bars_since_bos", "choch_recent",
        "sweep_bull", "sweep_bear", "eqh", "eql", "dist_bull_fvg_atr", "dist_bear_fvg_atr", "n_open_fvg_bull",
        "n_open_fvg_bear", "fvg_new", "in_bull_ob", "in_bear_ob", "dist_bull_ob_atr", "dist_bear_ob_atr"]}
    swh = swl = np.nan
    prev_swh = prev_swl = np.nan
    trend, last_bos, last_choch = 0, -10**9, -10**9
    bull_fvg, bear_fvg = [], []  # [top, bottom]
    bull_ob = bear_ob = None
    for t in range(n):
        j = t - k
        if j - k >= 0:
            if h[j] == h[j - k:t + 1].max():
                prev_swh, swh = swh, h[j]
            if l[j] == l[j - k:t + 1].min():
                prev_swl, swl = swl, l[j]
        if t >= 2:  # FVG known at close of t
            if l[t] > h[t - 2]:
                bull_fvg.append([l[t], h[t - 2]]); out["fvg_new"][t] = 1
            elif h[t] < l[t - 2]:
                bear_fvg.append([l[t - 2], h[t]]); out["fvg_new"][t] = -1
            else:
                out["fvg_new"][t] = 0
        bull_fvg = [z for z in bull_fvg if l[t] > z[1]][-30:]  # filled when price trades through the bottom
        bear_fvg = [z for z in bear_fvg if h[t] < z[0]][-30:]
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        # structure breaks
        if np.isfinite(swh) and c[t] > swh and (t == 0 or c[t - 1] <= swh):
            if trend == -1:
                last_choch = t
            trend, last_bos = 1, t
            for i in range(t - 1, max(t - 11, -1), -1):
                if c[i] < o[i]:
                    bull_ob = (h[i], l[i]); break
        if np.isfinite(swl) and c[t] < swl and (t == 0 or c[t - 1] >= swl):
            if trend == 1:
                last_choch = t
            trend, last_bos = -1, t
            for i in range(t - 1, max(t - 11, -1), -1):
                if c[i] > o[i]:
                    bear_ob = (h[i], l[i]); break
        out["trend"][t] = trend
        out["bars_since_bos"][t] = min(t - last_bos, 500)
        out["choch_recent"][t] = float(t - last_choch <= 24)
        if np.isfinite(swh):
            out["dist_swh_atr"][t] = (swh - c[t]) / a[t]
            out["sweep_bear"][t] = float(h[t] > swh and c[t] < swh)
            out["eqh"][t] = float(np.isfinite(prev_swh) and abs(swh - prev_swh) < 0.1 * a[t])
        if np.isfinite(swl):
            out["dist_swl_atr"][t] = (c[t] - swl) / a[t]
            out["sweep_bull"][t] = float(l[t] < swl and c[t] > swl)
            out["eql"][t] = float(np.isfinite(prev_swl) and abs(swl - prev_swl) < 0.1 * a[t])
        if np.isfinite(swh) and np.isfinite(swl) and swh > swl:
            out["premdisc"][t] = (c[t] - swl) / (swh - swl)
        below = [z[0] for z in bull_fvg if z[0] <= c[t]]
        above = [z[1] for z in bear_fvg if z[1] >= c[t]]
        out["dist_bull_fvg_atr"][t] = (c[t] - max(below)) / a[t] if below else 10
        out["dist_bear_fvg_atr"][t] = (min(above) - c[t]) / a[t] if above else 10
        out["n_open_fvg_bull"][t], out["n_open_fvg_bear"][t] = len(bull_fvg), len(bear_fvg)
        if bull_ob:
            out["in_bull_ob"][t] = float(bull_ob[1] <= c[t] <= bull_ob[0])
            out["dist_bull_ob_atr"][t] = (c[t] - bull_ob[0]) / a[t]
        if bear_ob:
            out["in_bear_ob"][t] = float(bear_ob[1] <= c[t] <= bear_ob[0])
            out["dist_bear_ob_atr"][t] = (bear_ob[1] - c[t]) / a[t]
    return pd.DataFrame(out, index=m.index).add_prefix(pre)


def htf(m, rule, pre):
    r = m.resample(rule, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    r = r[r.volume > 0]
    f, atr = indicators(r)
    keep = ["adx", "di_diff", "rsi14", "macd_hist_atr", "bb_pct", "donch20", "ema20_atr", "ema50_atr", "aroon_osc",
            "ichi_cloud_atr", "ret1_bp", "atr_ratio", "vol_z100"]
    s = smc(r, atr)[["smc_trend", "smc_premdisc", "smc_dist_swh_atr", "smc_dist_swl_atr", "smc_choch_recent"]]
    g = pd.concat([f[keep], s], axis=1).add_prefix(pre)
    g = g[g.index <= m.index[-1]]  # last HTF bar must be complete
    return g.reindex(m.index, method="ffill")


def build_pair(pair):
    m = load(pair)
    if m is None or len(m) < 5000:
        return None
    f, atr = indicators(m)
    F = pd.concat([f, smc(m, atr), htf(m, "4h", "h4_"), htf(m, "1D", "d1_")], axis=1)
    F["spread_bp"] = m["spread_bp"]
    F["spread_z"] = (m.spread_bp - m.spread_bp.rolling(500).median()) / m.spread_bp.rolling(500).std()
    F["hour"], F["wday"] = m.index.hour, m.index.weekday
    lr = np.log(m.close)
    for hz in HZ:
        F[f"y_{hz}"] = (lr.shift(-hz) - lr) * 1e4
    F["pair"] = pair
    return F


panel = pd.read_parquet(PANEL)
sfeat = ["P_mom32", "P_mom128", "P_mom512", "V_emadist512", "X_rank512", "R_resid24", "F_v10_POS", "F_y2rel", "F_v10_CB"]
S = panel[sfeat].unstack("ccy")
S = S[S.index < CUT]
pairs = sorted({os.path.basename(f).split("-")[0] for d in DIRS for f in glob.glob(f"{d}/*-h1-bid-*")})
parts = []
for p in pairs:
    F = build_pair(p)
    if F is None:
        continue
    b, q = p[:3], p[3:]
    for s in sfeat:
        F[f"cs_{s}"] = (S[(s, b.upper())] - S[(s, q.upper())]).reindex(F.index)
    parts.append(F)
    print(p, len(F), flush=True)
out = pd.concat(parts)
out.index.name = "time"
out = out.set_index("pair", append=True)
out = out[out.index.get_level_values("time") >= pd.Timestamp("2010-01-01", tz="UTC")]
out.to_parquet(OUT)
print("rows", len(out), "features", sum(not c.startswith("y_") for c in out.columns))
