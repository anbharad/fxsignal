"""Liquidity pools (§9A) and target objectives (§12A).

All functions work in LONG space. For SHORT the caller passes mirrored frames (candles.mirror), so
"sell-side pool" = lows of the mirrored data = highs of the real data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from .indicators import Swing, atr_asof, atr_wilder, swings
from .params import P
from .timeutil import berlin_dt


@dataclass(frozen=True)
class Level:
    kind: str                 # PDL, ASIAN, PWL, H1_SWING, EQUAL, LONDON, H4_SWING (low-side names in long space)
    price: float
    formed_at: pd.Timestamp   # first time the level is known


@dataclass
class DayFrames:
    """Frames for one pair, already mirrored for SHORT. Index = open time UTC, with close_time column."""
    m5: pd.DataFrame
    m15: pd.DataFrame
    h1: pd.DataFrame
    h4: pd.DataFrame
    d1: pd.DataFrame
    w1: pd.DataFrame

    def __post_init__(self):
        self.atr_m5 = atr_wilder(self.m5)
        self.atr_m15 = atr_wilder(self.m15)
        self.atr_h1 = atr_wilder(self.h1)
        self.sw_m15 = swings(self.m15)
        self.sw_h1 = swings(self.h1)
        self.sw_h4 = swings(self.h4)


def _session_extreme(m15: pd.DataFrame, d: date, start: str, end: str, side: str):
    a, b = berlin_dt(d, start), berlin_dt(d, end)
    s = m15[(m15.index >= a) & (m15.index < b)]
    if s.empty:
        return None
    return float(s["low"].min() if side == "low" else s["high"].max()), b


def _trading_day_start(f: DayFrames, t: pd.Timestamp, n_days: int) -> pd.Timestamp:
    """Open time of the NY day that is n_days-1 days before the day containing t (so n_days incl. current)."""
    opens = f.d1.index[f.d1.index <= t]
    if len(opens) == 0:
        return t - pd.Timedelta(days=n_days)
    # current (possibly incomplete) day is the last open <= t
    k = max(0, len(opens) - n_days)
    return opens[k]


def _equal_levels(sw: list[Swing], kind: str, tol: float, t: pd.Timestamp, since: pd.Timestamp) -> list[Level]:
    cand = [s for s in sw if s.kind == kind and s.confirmed_at <= t and s.candle_time >= since]
    out = []
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if abs(cand[i].price - cand[j].price) <= tol:
                px = min(cand[i].price, cand[j].price) if kind == "low" else max(cand[i].price, cand[j].price)
                out.append(Level("EQUAL", px, max(cand[i].confirmed_at, cand[j].confirmed_at)))
    return out


def sell_side_pools(f: DayFrames, d: date, t: pd.Timestamp) -> list[Level]:
    """Candidate sell-side pools known at time t (breach candle open). Eligibility (untouched) checked separately."""
    pools: list[Level] = []
    days = f.d1[f.d1["close_time"] <= t]
    if len(days):
        pools.append(Level("PDL", float(days["low"].iloc[-1]), days["close_time"].iloc[-1]))
    weeks = f.w1[f.w1["close_time"] <= t]
    if len(weeks):
        pools.append(Level("PWL", float(weeks["low"].iloc[-1]), weeks["close_time"].iloc[-1]))
    asian = _session_extreme(f.m15, d, "01:00", "08:00", "low")
    if asian and asian[1] <= t:
        pools.append(Level("ASIAN", asian[0], asian[1]))
    for s in f.sw_h1:
        if s.kind == "low" and s.confirmed_at <= t and s.candle_time >= t - pd.Timedelta(hours=24):
            pools.append(Level("H1_SWING", s.price, s.confirmed_at))
    tol = P["P05_equal_level_tol_atr_h1"] * atr_asof(f.h1, t, f.atr_h1)
    since = _trading_day_start(f, t, P["P33_obj_h1_days"])  # open decision: equal-level lookback = 5 trading days
    pools += _equal_levels(f.sw_h1, "low", tol, t, since)
    return pools


def untouched_low(m15: pd.DataFrame, lvl: Level, until: pd.Timestamp) -> bool:
    """Pool not traded through between formation and `until` (breach candle open)."""
    s = m15[(m15.index >= lvl.formed_at) & (m15["close_time"] <= until)]
    return s.empty or float(s["low"].min()) >= lvl.price


def untouched_high(frame: pd.DataFrame, lvl: Level, until: pd.Timestamp) -> bool:
    s = frame[(frame.index >= lvl.formed_at) & (frame["close_time"] <= until)]
    return s.empty or float(s["high"].max()) <= lvl.price


def objectives(f: DayFrames, d: date, t: pd.Timestamp, after_13: bool) -> list[Level]:
    """Buy-side H1+ objectives known at t (BOS close), long space. Unswept check applied by caller."""
    out: list[Level] = []
    days = f.d1[f.d1["close_time"] <= t]
    if len(days):
        out.append(Level("PDH", float(days["high"].iloc[-1]), days["close_time"].iloc[-1]))
    weeks = f.w1[f.w1["close_time"] <= t]
    if len(weeks):
        out.append(Level("PWH", float(weeks["high"].iloc[-1]), weeks["close_time"].iloc[-1]))
    asian = _session_extreme(f.m15, d, "01:00", "08:00", "high")
    if asian and asian[1] <= t:
        out.append(Level("ASIAN_HIGH", asian[0], asian[1]))
    if after_13:
        ldn = _session_extreme(f.m15, d, "08:00", "13:00", "high")
        if ldn and ldn[1] <= t:
            out.append(Level("LONDON_HIGH", ldn[0], ldn[1]))
    since_h1 = _trading_day_start(f, t, P["P33_obj_h1_days"])
    since_h4 = _trading_day_start(f, t, P["P33_obj_h4_days"])
    for s in f.sw_h1:
        if s.kind == "high" and s.confirmed_at <= t and s.candle_time >= since_h1:
            out.append(Level("H1_SWING_HIGH", s.price, s.confirmed_at))
    for s in f.sw_h4:
        if s.kind == "high" and s.confirmed_at <= t and s.candle_time >= since_h4:
            out.append(Level("H4_SWING_HIGH", s.price, s.confirmed_at))
    tol = P["P05_equal_level_tol_atr_h1"] * atr_asof(f.h1, t, f.atr_h1)
    out += [Level("EQUAL_HIGHS", l.price, l.formed_at) for l in _equal_levels(f.sw_h1, "high", tol, t, since_h1)]
    return out


def nearest_objective(f: DayFrames, d: date, t: pd.Timestamp, ref_price: float, after_13: bool) -> Level | None:
    """Nearest unswept objective strictly above ref_price, registered at t (spec §12A)."""
    kinds = P.get("X_objective_kinds")       # research-only override (Phase 0A variants); None = spec §12A
    cands = [o for o in objectives(f, d, t, after_13)
             if o.price > ref_price and untouched_high(f.m15, o, t) and (kinds is None or o.kind in kinds)]
    return min(cands, key=lambda o: o.price) if cands else None
