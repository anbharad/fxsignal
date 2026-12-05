"""R01 Dahlquist-Hasseltoft economic momentum + R02 De Zwart fundamental model (6 currencies).

Implements research/R01_preregistration.md exactly. Monthly frequency, month-end timestamps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FOREIGN = ["EUR", "GBP", "JPY", "CHF", "AUD"]
PAIR = {"EUR": ("eurusd", False), "GBP": ("gbpusd", False), "AUD": ("audusd", False),
        "JPY": ("usdjpy", True), "CHF": ("usdchf", True)}
VARS = ["short", "spread", "rate10y", "cpi", "tb", "ip", "retail", "invunemp"]
RATE_VARS = {"short", "spread", "rate10y"}
LOG_VARS = {"cpi", "ip", "retail", "invunemp"}
H_CHG = range(1, 61)
H_TT = range(24, 61)


# ---------------------------------------------------------------- data shaping
def to_month_end(s: pd.Series, quarterly: bool) -> pd.Series:
    """FRED dates obs at period start. Monthly -> that month's end; quarterly -> last month of the quarter."""
    s = s.dropna().copy()
    idx = s.index.to_period("M")
    if quarterly:
        idx = idx + 2
    s.index = idx.to_timestamp("M")
    return s.groupby(level=0).last()


def lagged_monthly(s: pd.Series, lag: int, months: pd.DatetimeIndex) -> pd.Series:
    """Value known at month-end t = latest obs dated <= t - lag months, forward-filled."""
    s = s.copy()
    s.index = (s.index.to_period("M") + lag).to_timestamp("M")
    return s.reindex(months.union(s.index)).ffill().reindex(months)


def build_panel(raw: dict, months: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """raw[(ccy, var)] = (series at FRED dates, quarterly flag). Returns var -> DataFrame[months x ccy] of
    the transformed variable as known at each month-end (log for LOG_VARS, unemployment inverted)."""
    out = {v: pd.DataFrame(index=months, columns=FOREIGN, dtype=float) for v in VARS}
    for c in FOREIGN:
        def get(v, lag):
            s, q = raw[(c, v)]
            return lagged_monthly(to_month_end(s, q), lag, months)
        short = get("short3m", 0)
        r10 = get("rate10y", 0)
        out["short"][c] = short
        out["rate10y"][c] = r10
        out["spread"][c] = short - r10
        out["cpi"][c] = np.log(get("cpi", 3))
        ex, im = get("exports", 3), get("imports", 3)
        out["tb"][c] = (ex - im) / (ex + im)
        out["ip"][c] = np.log(get("ip", 3))
        out["retail"][c] = np.log(get("retail", 3))
        out["invunemp"][c] = -np.log(get("unemp", 3))
    return out


# ---------------------------------------------------------------- trend signals
def nw_tstat(y: np.ndarray, lags: int) -> float:
    n = len(y)
    if n < 10 or np.isnan(y).any():
        return np.nan
    x = np.arange(n, dtype=float)
    x -= x.mean()
    sxx = (x * x).sum()
    b = (x * (y - y.mean())).sum() / sxx
    e = (y - y.mean()) - b * x
    u = x * e
    s = (u * u).sum()
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        s += 2 * w * (u[L:] * u[:-L]).sum()
    if s <= 0:
        return np.nan
    se = np.sqrt(s) / sxx
    return b / se if se > 0 else np.nan


def signals(panel: dict[str, pd.DataFrame]) -> dict[tuple, pd.DataFrame]:
    """(var, measure, h) -> DataFrame[months x ccy] of z."""
    sig = {}
    for v in VARS:
        X = panel[v]
        if v == "short":
            vol = X.diff().rolling(36, min_periods=24).std().clip(lower=0.01)
        for h in H_CHG:
            d = X - X.shift(h)
            if v == "short":
                d = d / vol
            sig[(v, "chg", h)] = d
        arr = X.to_numpy()
        for h in H_TT:
            lags = int(np.floor(h ** (1 / 3)))
            z = np.full(arr.shape, np.nan)
            for t in range(h, arr.shape[0]):
                for j in range(arr.shape[1]):
                    z[t, j] = nw_tstat(arr[t - h:t + 1, j], lags)
            sig[(v, "tt", h)] = pd.DataFrame(z, index=X.index, columns=X.columns)
    return sig


def rank_weights(z: pd.DataFrame) -> pd.DataFrame:
    """w = k*(rank - mean rank), $1 long/$1 short; rows with < 2 valid currencies -> NaN."""
    r = z.rank(axis=1, method="average")
    dm = r.sub(r.mean(axis=1), axis=0)
    k = 1.0 / dm.clip(lower=0).sum(axis=1).replace(0, np.nan)
    w = dm.mul(k, axis=0).fillna(0.0)
    w[z.notna().sum(axis=1) < 2] = np.nan
    return w


# ---------------------------------------------------------------- returns
def monthly_fx(fx_daily: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (spot USD per foreign at month-end, median full spread in return units per ccy)."""
    spot, spr = {}, {}
    for c, (p, inv) in PAIR.items():
        d = fx_daily[p]
        mid = (d["bid"] + d["ask"]) / 2
        m = mid.groupby(mid.index.to_period("M")).last()
        m.index = m.index.to_timestamp("M")
        spot[c] = 1 / m if inv else m
        spr[c] = float(((d["ask"] - d["bid"]) / mid).median())
    return pd.DataFrame(spot), pd.Series(spr)


def excess_returns(spot: pd.DataFrame, short: pd.DataFrame, us_short: pd.Series) -> pd.DataFrame:
    """R_{c,t+1} indexed at t+1. Rates in percent p.a."""
    F = spot * (1 + us_short.reindex(spot.index).to_numpy()[:, None] / 1200) / (1 + short.reindex(spot.index) / 1200)
    return (spot - F.shift(1)) / F.shift(1)


# ---------------------------------------------------------------- aggregation
def sub_returns(weights: dict, R: pd.DataFrame) -> pd.DataFrame:
    """Each sub-strategy's return at t+1 from weights at t."""
    cols = {}
    for k, w in weights.items():
        cols[k] = (w.shift(1) * R).sum(axis=1, min_count=2)
    return pd.DataFrame(cols)


def aggregate(weights: dict, subret: pd.DataFrame, keys: list, target=0.05):
    """Inverse 36m-vol weights (>=24 obs), sum to 1, then scale by target / past realised vol of the
    unscaled aggregate. Returns (final currency weights at t, gross return series at t+1)."""
    sr = subret[keys]
    vol = sr.rolling(36, min_periods=24).std().shift(0)  # vol known at t uses returns up to t
    inv = (1 / vol).replace([np.inf, -np.inf], np.nan)
    a = inv.div(inv.sum(axis=1), axis=0)
    months = sr.index
    agg_w = pd.DataFrame(0.0, index=months, columns=FOREIGN)
    for k in keys:
        w = weights[k].reindex(months).fillna(0.0)
        agg_w = agg_w.add(w.mul(a[k].fillna(0.0), axis=0))
    valid = a.notna().any(axis=1)
    agg_w[~valid] = np.nan
    return agg_w


def vol_scale(agg_w: pd.DataFrame, R: pd.DataFrame, target=0.05) -> pd.DataFrame:
    raw = (agg_w.shift(1) * R).sum(axis=1, min_count=1)
    rv = raw.rolling(36, min_periods=24).std() * np.sqrt(12)
    return agg_w.mul(target / rv, axis=0)


def pnl(W: pd.DataFrame, R: pd.DataFrame, half_spread: pd.Series | float = 0.0, fee_pa: float = 0.0) -> pd.Series:
    """Net monthly return at t+1 of weights W set at t."""
    gross = (W.shift(1) * R).sum(axis=1, min_count=1)
    dW = W.fillna(0.0).diff().abs()
    if isinstance(half_spread, pd.Series):
        tc = dW.mul(half_spread, axis=1).sum(axis=1)
    else:
        tc = dW.sum(axis=1) * half_spread
    fee = W.shift(1).abs().sum(axis=1) * fee_pa / 12
    out = gross - tc.shift(1).fillna(0.0) - fee
    return out[gross.notna()]


# ---------------------------------------------------------------- De Zwart
def dezwart_signals(raw: dict, raw_us: dict, months: pd.DatetimeIndex, parts: bool = False):
    def known(s, q, lag):
        return lagged_monthly(to_month_end(s, q), lag, months)

    def real_rate(short_s, cpi_s, cpi_q):
        cpi = known(cpi_s, cpi_q, 0)
        infl = (cpi.shift(6) / cpi.shift(18) - 1) * 100  # 12m inflation over t-18..t-6
        return short_s - infl

    us_short = known(*raw_us["short3m"], 0)
    us_rr = real_rate(us_short, *raw_us["cpi"])
    gdp_us = known(*raw_us["gdp"], 6)
    g_us = (gdp_us / gdp_us.shift(12) - 1) * 100
    sig = pd.DataFrame(index=months, columns=FOREIGN, dtype=float)
    rids, gss = sig.copy(), sig.copy()
    for c in FOREIGN:
        sh = known(*raw[(c, "short3m")], 0)
        rr = real_rate(sh, *raw[(c, "cpi")])
        gdp = known(*raw[(c, "gdp")], 6)
        g = (gdp / gdp.shift(12) - 1) * 100
        rid = np.sign(rr - us_rr)
        gs = np.sign(g - g_us)
        sig[c] = ((rid + gs) / 2).where(rid.notna() & gs.notna())
        rids[c], gss[c] = rid, gs
    return (sig, rids, gss) if parts else sig


# ---------------------------------------------------------------- metrics
def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 12:
        return {"n": len(r)}
    ann = r.mean() * 12
    vol = r.std() * np.sqrt(12)
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    return {"n": len(r), "ann": ann, "vol": vol, "sharpe": ann / vol if vol > 0 else np.nan, "maxdd": dd,
            "dd_over_vol": -dd / vol if vol > 0 else np.nan}


def block_boot_p(r: pd.Series, block=12, n=5000, seed=7) -> float:
    """One-sided p-value for Sharpe > 0 (centred bootstrap)."""
    r = r.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    T = len(r)
    sh = r.mean() / r.std()
    rc = r - r.mean()
    nb = int(np.ceil(T / block))
    cnt = 0
    for _ in range(n):
        idx = (rng.integers(0, T - block + 1, nb)[:, None] + np.arange(block)).ravel()[:T]
        x = rc[idx]
        if x.mean() / x.std() >= sh:
            cnt += 1
    return (cnt + 1) / (n + 1)
