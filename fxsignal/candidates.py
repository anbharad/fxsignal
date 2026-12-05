"""v12 entry candidates C1–C3, exactly as pre-registered in research/v12_candidates_preregistration.md.

Research replay only (dev 2021–2023). Every decision at a signal candle's close uses only candles closed by then:
EMAs/ATRs are causal series read at the signal candle (M15) or at the last H1/D1 closed before it.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .candles import resample_ny, with_close_time
from .indicators import adr, atr_wilder
from .params import P, pip_size
from .replay import resample, simulate
from .timeutil import berlin_dt

PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "EUR/CHF", "EUR/AUD"]
HARD_EXIT = "17:30"
R_TARGET = 2.0


class PairCtx:
    """Precomputed causal series for one pair."""

    def __init__(self, m5: pd.DataFrame):
        self.m5 = m5
        self.m15 = with_close_time(resample(m5, "15min"), "M15")
        h1 = resample(m5, "1h")
        self.h1 = with_close_time(h1, "H1")
        self.d1 = resample_ny(h1, "D1")
        self.atr15 = atr_wilder(self.m15)
        self.atr1h = atr_wilder(self.h1)
        self.adr20 = adr(self.d1)
        c15, c1h = self.m15["close"], self.h1["close"]
        self.e20_15, self.e50_15 = c15.ewm(span=20, adjust=False).mean(), c15.ewm(span=50, adjust=False).mean()
        self.e20_1h, self.e50_1h = c1h.ewm(span=20, adjust=False).mean(), c1h.ewm(span=50, adjust=False).mean()
        loc = m5.index.tz_convert("Europe/Berlin")
        self.m5_day = pd.Index(loc.date)
        self.m5_hhmm = loc.strftime("%H:%M")
        self._spread_cache: dict = {}
        sp = (m5["ask_open"] - m5["bid_open"])
        inwin = (self.m5_hhmm >= "09:00") & (self.m5_hhmm < "17:30")
        self.daily_spreads = sp[inwin].groupby(self.m5_day[inwin]).apply(lambda x: x.to_numpy())

    def h1_asof(self, t, series):
        """Value of an H1 series at the last H1 candle closed at or before t."""
        k = self.h1["close_time"].searchsorted(t, side="right") - 1
        return float(series.iloc[k]) if k >= 0 else np.nan

    def adr_asof(self, t):
        k = self.d1["close_time"].searchsorted(t, side="right") - 1
        return float(self.adr20.iloc[k]) if k >= 0 else np.nan

    def median_spread(self, d: date):
        if d not in self._spread_cache:
            prior = [x for x in self.daily_spreads.index if x < d][-20:]
            self._spread_cache[d] = float(np.median(np.concatenate([self.daily_spreads[x] for x in prior]))) \
                if len(prior) == 20 else None
        return self._spread_cache[d]

    def m5_range(self, d: date, start: str, end: str):
        sel = self.m5[(self.m5_day == d) & (self.m5_hhmm >= start) & (self.m5_hhmm < end)]
        return (float(sel["high"].max()), float(sel["low"].min()), len(sel)) if len(sel) else (None, None, 0)

    def m15_closing(self, d: date, start: str, end: str) -> pd.DataFrame:
        a, b = berlin_dt(d, start), berlin_dt(d, end)
        ct = self.m15["close_time"]
        return self.m15[(ct >= a) & (ct <= b)]


def _trade(ctx: PairCtx, pair: str, cand: str, d: date, direction: int, sig_close: pd.Timestamp, sl: float) -> dict:
    """Common entry, filters and simulation. Returns one row (taken or skipped with a reason)."""
    row = {"candidate": cand, "pair": pair, "date": d, "direction": direction, "signal_time": sig_close,
           "order_time": sig_close, "sl": sl, "skip": None}
    m5 = ctx.m5
    if sig_close not in m5.index:
        row["skip"] = "NO_NEXT_M5"
        return row
    bar = m5.loc[sig_close]
    slip = P["P32_slippage_pips"].get(pair, 0.5) * pip_size(pair)
    spread = float(bar["ask_open"] - bar["bid_open"])
    med = ctx.median_spread(d)
    if med is None or spread > 2 * med:
        row["skip"] = "SPREAD"
        return row
    entry = float(bar["ask_open"] + slip) if direction > 0 else float(bar["bid_open"] - slip)
    risk = (entry - sl) * direction
    a1h = ctx.h1_asof(sig_close, ctx.atr1h)
    if not np.isfinite(a1h) or risk < 0.3 * a1h or risk > 2.0 * a1h:
        row.update(skip="STOP_SANITY", risk_atr_h1=risk / a1h if a1h else None)
        return row
    tp = entry + direction * R_TARGET * risk
    tr = simulate(m5, direction, sig_close, sl, tp, berlin_dt(d, HARD_EXIT), slip)
    if tr is None:
        row["skip"] = "SIM"
        return row
    row.update(tp=tp, spread=spread, slip_px=slip, risk_atr_h1=risk / a1h, stop_pips=risk / pip_size(pair), **tr)
    return row


def _ok(allowed, direction):
    return allowed is None or allowed == direction


def c1_asian_breakout(ctx: PairCtx, pair: str, d: date, allowed: int | None = None):
    hi, lo, n = ctx.m5_range(d, "01:00", "09:00")
    if n < 50:
        return None
    a = ctx.adr_asof(berlin_dt(d, "09:00"))
    if not np.isfinite(a) or (hi - lo) > 0.8 * a:
        return {"candidate": "C1", "pair": pair, "date": d, "direction": 0, "skip": "RANGE_TOO_WIDE"}
    mid = (hi + lo) / 2
    for _, c in ctx.m15_closing(d, "09:15", "12:00").iterrows():
        if c["close"] > hi and _ok(allowed, 1):
            return _trade(ctx, pair, "C1", d, 1, c["close_time"], mid)
        if c["close"] < lo and _ok(allowed, -1):
            return _trade(ctx, pair, "C1", d, -1, c["close_time"], mid)
    return None


def c2_trend_pullback(ctx: PairCtx, pair: str, d: date, allowed: int | None = None):
    w = ctx.m15_closing(d, "09:15", "17:00")
    m15 = ctx.m15
    for t_open, c in w.iterrows():
        i = m15.index.get_loc(t_open)
        if i < 1:
            continue
        p = m15.iloc[i - 1]
        e20p, e50p = ctx.e20_15.iloc[i - 1], ctx.e50_15.iloc[i - 1]
        t = c["close_time"]
        hc, h20, h50 = ctx.h1_asof(t, ctx.h1["close"]), ctx.h1_asof(t, ctx.e20_1h), ctx.h1_asof(t, ctx.e50_1h)
        a15 = float(ctx.atr15.iloc[i])
        if _ok(allowed, 1) and hc > h50 and h20 > h50 and p["low"] <= e20p and p["close"] > e50p and c["close"] > p["high"]:
            return _trade(ctx, pair, "C2", d, 1, t, float(p["low"]) - 0.1 * a15)
        if _ok(allowed, -1) and hc < h50 and h20 < h50 and p["high"] >= e20p and p["close"] < e50p and c["close"] < p["low"]:
            return _trade(ctx, pair, "C2", d, -1, t, float(p["high"]) + 0.1 * a15)
    return None


def c3_ny_sweep(ctx: PairCtx, pair: str, d: date, allowed: int | None = None):
    hi, lo, n = ctx.m5_range(d, "09:00", "14:30")
    if n < 30:
        return None
    m15 = ctx.m15
    for t_open, c in ctx.m15_closing(d, "14:45", "17:00").iterrows():
        a15 = float(ctx.atr15.iloc[m15.index.get_loc(t_open)])
        up = c["high"] > hi and c["close"] < hi
        dn = c["low"] < lo and c["close"] > lo
        if allowed is not None and up and dn:
            continue
        up, dn = up and _ok(allowed, -1), dn and _ok(allowed, 1)
        if up and dn:
            continue                      # outside bar sweeping both sides: ambiguous, skipped (documented)
        if up:
            return _trade(ctx, pair, "C3", d, -1, c["close_time"], float(c["high"]) + 0.1 * a15)
        if dn:
            return _trade(ctx, pair, "C3", d, 1, c["close_time"], float(c["low"]) - 0.1 * a15)
    return None


CANDIDATES = {"C1": c1_asian_breakout, "C2": c2_trend_pullback, "C3": c3_ny_sweep}


def run(m5_by_pair: dict[str, pd.DataFrame], start: str, end: str) -> pd.DataFrame:
    days = [x.date() for x in pd.bdate_range(start, end)]
    rows = []
    for pair, m5 in m5_by_pair.items():
        ctx = PairCtx(m5)
        for d in days:
            if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
                continue
            for name, fn in CANDIDATES.items():
                r = fn(ctx, pair, d)
                if r:
                    rows.append(r)
    return pd.DataFrame(rows)


def run_picks(m5_by_pair: dict[str, pd.DataFrame], picks: list[tuple]) -> pd.DataFrame:
    """picks: (date, pair, direction). Runs C1-C3 restricted to that direction. Returns rows (skips included)."""
    rows = []
    by_pair: dict[str, list] = {}
    for d, p, di in picks:
        by_pair.setdefault(p, []).append((d, di))
    for pair, lst in by_pair.items():
        ctx = PairCtx(m5_by_pair[pair])
        for d, di in lst:
            if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
                continue
            for name, fn in CANDIDATES.items():
                r = fn(ctx, pair, d, allowed=di)
                if r:
                    r["allowed"] = di
                    rows.append(r)
    return pd.DataFrame(rows)
