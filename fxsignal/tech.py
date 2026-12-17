"""T-track: pure technical H4 swing strategies T1-T6 (see research/T_technical_preregistration.md).

Bars: H1 Dukascopy bid/ask -> H4 Berlin-time bins; D1 days end 23:00 Berlin.
Signals on H4 close t, entry at open t+1 (mid). Stops/targets on the H1 mid path, stop checked first.
Costs are applied afterwards on the same trade list (gross / futures / CFD).
"""
from __future__ import annotations

import glob
import gzip
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

TZ = "Europe/Berlin"
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURCHF", "EURAUD"]
USD_LEGS = {"EURUSD": 1, "GBPUSD": 1, "USDJPY": 1, "USDCHF": 1, "EURCHF": 2, "EURAUD": 2}
MAX_HOLD = 30


def pip(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001


# ----------------------------------------------------------------------------- data
def _read_side(data_dir: str, pair: str, side: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{data_dir}/{pair.lower()}-h1-{side}-*.csv*"))
    if not files:
        raise FileNotFoundError(f"{pair} {side}")
    parts = []
    for f in files:
        raw = gzip.open(f, "rb").read() if f.endswith(".gz") else open(f, "rb").read()
        parts.append(pd.read_csv(io.BytesIO(raw)))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df.index = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df[["open", "high", "low", "close"] + (["volume"] if "volume" in df else [])]


def load_h1(data_dir: str, pair: str) -> pd.DataFrame:
    b = _read_side(data_dir, pair, "bid").add_prefix("b_")
    a = _read_side(data_dir, pair, "ask").add_prefix("a_")
    df = b.join(a, how="inner")
    if "b_volume" in df:
        df = df[df["b_volume"] > 0]
    df = df[(df["a_close"] >= df["b_close"]) & (df["a_open"] >= df["b_open"])]
    for k in ("open", "high", "low", "close"):
        df["m_" + k] = (df["b_" + k] + df["a_" + k]) / 2
    df["local"] = df.index.tz_convert(TZ)
    return df


@dataclass
class Bars:
    pair: str
    h1: pd.DataFrame
    h4: pd.DataFrame
    d1: pd.DataFrame
    h4_h1_start: np.ndarray
    h4_h1_end: np.ndarray   # exclusive


def build_bars(h1: pd.DataFrame, pair: str) -> Bars:
    loc = h1["local"]
    naive = loc.dt.tz_localize(None)
    key4 = naive.dt.floor("D") + pd.to_timedelta((naive.dt.hour // 4) * 4, unit="h")
    h1 = h1.assign(k4=key4.values)
    g = h1.groupby("k4", sort=True)
    h4 = pd.DataFrame({
        "open": g["m_open"].first(), "high": g["m_high"].max(), "low": g["m_low"].min(), "close": g["m_close"].last(),
        "t_open": g.apply(lambda x: x.index[0]),
    })
    # D1: day ends 23:00 Berlin -> label by (local + 1h).date
    dkey = (naive + pd.Timedelta(hours=1)).dt.floor("D")
    h1 = h1.assign(dk=dkey.values)
    gd = h1.groupby("dk", sort=True)
    d1 = pd.DataFrame({"open": gd["m_open"].first(), "high": gd["m_high"].max(),
                       "low": gd["m_low"].min(), "close": gd["m_close"].last()})
    d1 = d1[d1.index.dayofweek < 5]          # Sunday-evening stubs fold into nothing tradable
    # map H4 -> H1 ranges
    k = h1["k4"].values
    starts = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
    ends = np.r_[starts[1:], len(k)]
    # day label of each H4 bar (by bar start)
    h4["dk"] = (pd.DatetimeIndex(h4.index) + pd.Timedelta(hours=1)).floor("D")
    return Bars(pair, h1, h4, d1, starts.astype(np.int64), ends.astype(np.int64))


# ----------------------------------------------------------------------------- indicators
def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14):
    return wilder(true_range(h, l, c), n)


def adx(h, l, c, n=14):
    upm, dnm = h.diff(), -l.diff()
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0)
    ndm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    tr = wilder(true_range(h, l, c), n)
    pdi = 100 * wilder(pd.Series(pdm, index=h.index), n) / tr
    ndi = 100 * wilder(pd.Series(ndm, index=h.index), n) / tr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    return wilder(dx, n)


def bollinger(c, n=20, k=2.0):
    m = c.rolling(n).mean()
    s = c.rolling(n).std(ddof=0)
    return m, m + k * s, m - k * s


def floor_pivots(d1: pd.DataFrame) -> pd.DataFrame:
    P = (d1["high"] + d1["low"] + d1["close"]) / 3
    return pd.DataFrame({"P": P, "S1": 2 * P - d1["high"], "S2": P - (d1["high"] - d1["low"]),
                         "R1": 2 * P - d1["low"], "R2": P + (d1["high"] - d1["low"])})


# ----------------------------------------------------------------------------- strategy specs
@dataclass
class Spec:
    entry_long: np.ndarray
    entry_short: np.ndarray
    abs_long: np.ndarray      # absolute stop level candidate (inf if unused)
    abs_short: np.ndarray     # (-inf if unused)
    k_stop: float             # stop = min(abs, entry - k*ATR) for longs
    exit_long: np.ndarray     # close-based exit flags
    exit_short: np.ndarray
    trail_mode: int           # 0 none, 1 chandelier from start, 2 after +1R
    k_trail: float
    target_r: float           # 0 = none


def make_spec(name: str, b: Bars) -> Spec:
    h4 = b.h4
    o, h, l, c = h4["open"], h4["high"], h4["low"], h4["close"]
    A = atr(h, l, c, 14)
    n = len(h4)
    F = np.zeros(n, bool)
    INF, NINF = np.full(n, np.inf), np.full(n, -np.inf)
    if name == "T1":
        e200, e5, r2 = ema(c, 200), ema(c, 5), rsi(c, 2)
        return Spec(((c > e200) & (r2 < 10)).values, ((c < e200) & (r2 > 90)).values, INF, NINF, 3.0,
                    (c > e5).values, (c < e5).values, 0, 0.0, 0.0)
    if name == "T2":
        m, up, lo = bollinger(c)
        bw = (up - lo) / m
        thr = bw.shift(1).rolling(250).quantile(0.10)
        sq = bw.shift(1) <= thr
        return Spec((sq & (c > up)).values, (sq & (c < lo)).values, INF, NINF, 1.5,
                    (c < m).values, (c > m).values, 1, 3.0, 0.0)
    if name == "T3":
        dc = b.d1["close"]
        de50, de200 = ema(dc, 50), ema(dc, 200)
        bull_d = ((de50 > de200) & (dc > de50)).shift(1)       # previous completed D1
        bear_d = ((de50 < de200) & (dc < de50)).shift(1)
        bull = h4["dk"].map(bull_d).fillna(False).astype(bool).values
        bear = h4["dk"].map(bear_d).fillna(False).astype(bool).values
        e20 = ema(c, 20)
        touch_l = (l <= e20).rolling(5).max().fillna(0).astype(bool)
        touch_s = (h >= e20).rolling(5).max().fillna(0).astype(bool)
        macd = ema(c, 12) - ema(c, 26)
        hist = macd - ema(macd, 9)
        up_x = (hist > 0) & (hist.shift(1) <= 0)
        dn_x = (hist < 0) & (hist.shift(1) >= 0)
        return Spec(bull & (touch_l & up_x).values, bear & (touch_s & dn_x).values,
                    l.rolling(5).min().values, h.rolling(5).max().values, 1.5,
                    F, F, 2, 2.0, 2.0)
    if name == "T4":
        ten = (h.rolling(9).max() + l.rolling(9).min()) / 2
        kij = (h.rolling(26).max() + l.rolling(26).min()) / 2
        spa_now = (ten + kij) / 2
        spb_now = (h.rolling(52).max() + l.rolling(52).min()) / 2
        spa, spb = spa_now.shift(26), spb_now.shift(26)                 # cloud at t
        top, bot = np.maximum(spa, spb), np.minimum(spa, spb)
        xl = (ten > kij) & (ten.shift(1) <= kij.shift(1))
        xs = (ten < kij) & (ten.shift(1) >= kij.shift(1))
        L = (c > top) & xl & (c > c.shift(26)) & (spa_now > spb_now)
        S = (c < bot) & xs & (c < c.shift(26)) & (spa_now < spb_now)
        return Spec(L.values, S.values, (kij - 1.5 * A).values, (kij + 1.5 * A).values, 0.0,
                    (c < kij).values, (c > kij).values, 0, 0.0, 0.0)
    if name == "T5":
        pv = floor_pivots(b.d1).shift(1)                               # previous completed D1
        d1 = b.d1
        wk = d1.index.to_period("W")
        wlo = d1["low"].groupby(wk).min().shift(1)
        whi = d1["high"].groupby(wk).max().shift(1)
        dk = h4["dk"]
        S1, S2 = dk.map(pv["S1"]).values, dk.map(pv["S2"]).values
        R1, R2 = dk.map(pv["R1"]).values, dk.map(pv["R2"]).values
        wkey = pd.DatetimeIndex(dk).to_period("W")
        WL = pd.Series(wkey).map(wlo).values
        WH = pd.Series(wkey).map(whi).values
        rng = (h - l).values
        ov, cv, hv, lv = o.values, c.values, h.values, l.values
        with np.errstate(invalid="ignore"):
            lw = np.minimum(ov, cv) - lv
            uw = hv - np.maximum(ov, cv)
            pin_l = (rng > 0) & (lw >= 2 / 3 * rng) & (cv >= lv + 2 / 3 * rng)
            pin_s = (rng > 0) & (uw >= 2 / 3 * rng) & (cv <= hv - 2 / 3 * rng)
            tl = np.zeros(n, bool)
            ts = np.zeros(n, bool)
            for lev in (S1, S2, WL):
                tl |= (lv <= lev) & (lev < cv)
            for lev in (R1, R2, WH):
                ts |= (hv >= lev) & (lev > cv)
        return Spec(pin_l & tl, pin_s & ts, (l - 0.2 * A).values, (h + 0.2 * A).values, 0.0,
                    F, F, 0, 0.0, 2.0)
    if name == "T6":
        m, up, lo = bollinger(c)
        ax, r14 = adx(h, l, c, 14), rsi(c, 14)
        return Spec(((ax < 20) & (c < lo) & (r14 < 30)).values, ((ax < 20) & (c > up) & (r14 > 70)).values,
                    INF, NINF, 2.0, (c >= m).values, (c <= m).values, 0, 0.0, 0.0)
    raise ValueError(name)


# ----------------------------------------------------------------------------- simulation kernel
@njit(cache=True)
def sim_trade(t, d, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
              stop_abs, k_stop, ex_flag, trail_mode, k_trail, target_r, fixed_k, max_hold=30):
    """Simulate one trade from signal bar t, direction d (+1/-1).
    fixed_k > 0 -> random baseline: stop = entry -/+ fixed_k*ATR[t], abs level ignored.
    Returns (ok, exit_bar, exit_h1, entry, stop0, fill, etype). etype 0 stop, 1 target, 2 close-exit, 3 max hold, 4 data end."""
    n = len(o4)
    if t + 1 >= n:
        return False, 0, 0, 0.0, 0.0, 0.0, 4
    a = atr4[t]
    if not (a > 0):
        return False, 0, 0, 0.0, 0.0, 0.0, 4
    e = o4[t + 1]
    if fixed_k > 0:
        stop = e - d * fixed_k * a
    else:
        if d == 1:
            stop = min(stop_abs, e - k_stop * a)
        else:
            stop = max(stop_abs, e + k_stop * a)
    R = (e - stop) * d
    if not (R > 1e-12):
        return False, 0, 0, 0.0, 0.0, 0.0, 4
    stop0 = stop
    tgt = e + d * target_r * R if target_r > 0 else np.nan
    ext = e                      # best price since entry (high for long, low for short)
    reached = False
    for x in range(t + 1, n):
        if x - (t + 1) >= max_hold:
            return True, x, h1s[x], e, stop0, o4[x], 3
        for j in range(h1s[x], h1e[x]):
            if d == 1:
                if ml[j] <= stop:
                    f = mo[j] if mo[j] < stop else stop
                    return True, x, j, e, stop0, f, 0
                if target_r > 0 and mh[j] >= tgt:
                    f = mo[j] if mo[j] > tgt else tgt
                    return True, x, j, e, stop0, f, 1
            else:
                if mh[j] >= stop:
                    f = mo[j] if mo[j] > stop else stop
                    return True, x, j, e, stop0, f, 0
                if target_r > 0 and ml[j] <= tgt:
                    f = mo[j] if mo[j] < tgt else tgt
                    return True, x, j, e, stop0, f, 1
        # bar close x
        if d == 1:
            ext = max(ext, h4h[x])
        else:
            ext = min(ext, l4l[x])
        if (ext - e) * d >= R:
            reached = True
        if trail_mode == 1 or (trail_mode == 2 and reached):
            ns = ext - d * k_trail * atr4[x]
            if d == 1:
                stop = max(stop, ns)
            else:
                stop = min(stop, ns)
        if ex_flag[x]:
            if x + 1 < n:
                return True, x + 1, h1s[x + 1], e, stop0, o4[x + 1], 2
            return False, 0, 0, 0.0, 0.0, 0.0, 4
    return False, 0, 0, 0.0, 0.0, 0.0, 4


@njit(cache=True)
def run_strategy(t0, t1, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
                 el, es, abl, abs_, k_stop, xl, xs, trail_mode, k_trail, target_r, max_hold=30):
    out = np.zeros((20000, 8))
    m = 0
    t = t0
    while t < t1:
        d = 0
        if el[t] and not es[t]:
            d = 1
        elif es[t] and not el[t]:
            d = -1
        if d != 0:
            if d == 1:
                ok, xb, xj, e, s0, f, et = sim_trade(t, 1, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
                                                     abl[t], k_stop, xl, trail_mode, k_trail, target_r, 0.0, max_hold)
            else:
                ok, xb, xj, e, s0, f, et = sim_trade(t, -1, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
                                                     abs_[t], k_stop, xs, trail_mode, k_trail, target_r, 0.0, max_hold)
            if ok:
                out[m, 0] = t; out[m, 1] = d; out[m, 2] = xb; out[m, 3] = xj
                out[m, 4] = e; out[m, 5] = s0; out[m, 6] = f; out[m, 7] = et
                m += 1
                t = xb            # flat from the exit bar on
                continue
        t += 1
    return out[:m]


@njit(cache=True)
def run_random(ts, ds, fixed_k, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
               xl, xs, trail_mode, k_trail, target_r, max_hold=30):
    """Gross R for given random signal bars/directions (no position blocking)."""
    r = np.full(len(ts), np.nan)
    for i in range(len(ts)):
        t, d = ts[i], ds[i]
        ex = xl if d == 1 else xs
        ok, xb, xj, e, s0, f, et = sim_trade(t, d, o4, h4h, l4l, c4, atr4, h1s, h1e, mo, mh, ml,
                                             0.0, 0.0, ex, trail_mode, k_trail, target_r, fixed_k, max_hold)
        if ok:
            r[i] = (f - e) * d / ((e - s0) * d)
    return r
