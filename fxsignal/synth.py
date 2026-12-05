"""Deterministic synthetic market for tests: a quiet range-bound background plus a scripted LS-FVG day.

Scenario (EUR/USD, Tue 10 Feb 2026, Berlin = UTC+1):
- background mid between 1.0990 and 1.1010
- Monday spike to 1.1080 -> PDH / H1 swing high objective
- Asian low 1.0987 at 03:00 Berlin
- M15 swing high 1.1012 at 13:00 (BOS level)
- 14:00 M15 sweeps the Asian low (low 1.0985) and closes back above
- 14:15 M15 displacement candle closes 1.1016 > 1.1012 (BOS)
- 14:30 M15 low 1.1004 > 14:00 high 1.0999 -> FVG [1.0999, 1.1004]
- 14:45/14:50 M5 retest, 14:55 M5 confirmation -> order 15:00
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fxsignal.timeutil import BERLIN

HALF_SPREAD = 0.00004
DAY = pd.Timestamp("2026-02-10")


def background(start="2026-01-01", end="2026-02-11", seed=7, center=1.1000, lo=1.0990, hi=1.1010) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    idx = idx[idx.dayofweek < 5]
    n = len(idx)
    k = np.arange(n)
    close = center + 0.0008 * np.sin(2 * np.pi * k / 24) + rng.normal(0, 0.00015, n)
    close = np.clip(close, lo + 0.0002, hi - 0.0002)
    opn = np.r_[center, close[:-1]]
    high = np.minimum(np.maximum(opn, close) + rng.uniform(0, 0.0002, n), hi)
    low = np.maximum(np.minimum(opn, close) - rng.uniform(0, 0.0002, n), lo)
    df = pd.DataFrame({"open": opn, "high": high, "low": low, "close": close}, index=idx)
    df.index.name = "open_time"
    return df


def put(df: pd.DataFrame, berlin_time: str, o, h, l, c, day=DAY):
    t = pd.Timestamp(f"{day.date()} {berlin_time}", tz=BERLIN).tz_convert("UTC")
    df.loc[t, ["open", "high", "low", "close"]] = [o, h, l, c]


SCRIPT = [
    # 13:00 M15 swing high 1.1012
    ("13:00", 1.1000, 1.1006, 1.0999, 1.1005), ("13:05", 1.1005, 1.1012, 1.1004, 1.1008), ("13:10", 1.1008, 1.1009, 1.1002, 1.1003),
    # 13:15-13:55 quiet below 1.1010
    ("13:15", 1.1003, 1.1006, 1.1000, 1.1002), ("13:20", 1.1002, 1.1005, 1.0999, 1.1001), ("13:25", 1.1001, 1.1004, 1.0998, 1.1000),
    ("13:30", 1.1000, 1.1003, 1.0997, 1.0999), ("13:35", 1.0999, 1.1002, 1.0996, 1.0998), ("13:40", 1.0998, 1.1001, 1.0995, 1.0998),
    ("13:45", 1.0998, 1.1001, 1.0996, 1.0999), ("13:50", 1.0999, 1.1002, 1.0997, 1.1000), ("13:55", 1.1000, 1.1001, 1.0997, 1.0998),
    # 14:00 sweep of Asian low 1.0987
    ("14:00", 1.0998, 1.0999, 1.0990, 1.0991), ("14:05", 1.0991, 1.0993, 1.0985, 1.0988), ("14:10", 1.0988, 1.0995, 1.0987, 1.0993),
    # 14:15 displacement + BOS
    ("14:15", 1.0993, 1.1003, 1.0992, 1.1002), ("14:20", 1.1002, 1.1012, 1.1001, 1.1011), ("14:25", 1.1011, 1.1018, 1.1010, 1.1016),
    # 14:30 c3 of FVG
    ("14:30", 1.1016, 1.1020, 1.1012, 1.1014), ("14:35", 1.1014, 1.1017, 1.1006, 1.1008), ("14:40", 1.1008, 1.1012, 1.1004, 1.1011),
    # retest + confirmation
    ("14:45", 1.1011, 1.1012, 1.1003, 1.1005), ("14:50", 1.1005, 1.1007, 1.1001, 1.1006), ("14:55", 1.1006, 1.1010, 1.1005, 1.1009),
    ("15:00", 1.1009, 1.1010, 1.1006, 1.1008),
]


def shifted(script, hours: int):
    out = []
    for t, *v in script:
        h, m = map(int, t.split(":"))
        out.append((f"{h + hours:02d}:{m:02d}", *v))
    return out


def scenario(script=SCRIPT, spike=1.1080, asian_low=1.0987, end="2026-02-11",
             guard_from="15:05", guard_low=1.1001, extra=()) -> pd.DataFrame:
    df = background(end=end)
    # Monday spike (PDH / H1 swing high objective)
    put(df, "16:05", 1.1005, spike, 1.1003, 1.1006, day=pd.Timestamp("2026-02-09"))
    # Asian low
    put(df, "03:00", 1.0995, 1.0996, asian_low, 1.0994)
    for row in script:
        put(df, *row)
    # keep the rest of the test day after 15:05 inside the range but above the FVG (no invalidation)
    t0 = pd.Timestamp(f"{DAY.date()} {guard_from}", tz=BERLIN).tz_convert("UTC")
    t1 = pd.Timestamp(f"{DAY.date()} 23:55", tz=BERLIN).tz_convert("UTC")
    m = (df.index >= t0) & (df.index <= t1)
    for col in ("low", "open", "close"):
        df.loc[m, col] = df.loc[m, col].clip(lower=guard_low)
    df.loc[m, "high"] = df.loc[m, ["high", "open", "close"]].max(axis=1)
    for row in extra:
        put(df, *row)
    df["bid_open"] = df["open"] - HALF_SPREAD
    df["ask_open"] = df["open"] + HALF_SPREAD
    return df


def agg(m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    g = m5.resample(rule, label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()})
    if "bid_open" in m5:
        out["bid_open"], out["ask_open"] = g["bid_open"].first(), g["ask_open"].first()
    return out.dropna(subset=["open"])


def reflect(df: pd.DataFrame, axis: float = 2.2) -> pd.DataFrame:
    """Mirror a market around `axis` to build the SHORT version of a LONG scenario."""
    out = df.copy()
    out["open"], out["close"] = axis - df["open"], axis - df["close"]
    out["high"], out["low"] = axis - df["low"], axis - df["high"]
    if "bid_open" in df:
        out["bid_open"], out["ask_open"] = axis - df["ask_open"], axis - df["bid_open"]
    return out


# ---------------------------------------------------------------- demo market for the app (no API key needed)

DEMO_CENTERS = {"GBP/USD": (1.2700, 0.0002), "AUD/USD": (0.6600, 0.0001), "USD/JPY": (150.00, -0.02),
                "USD/CHF": (0.8800, -0.0001), "EUR/CHF": (0.9700, 0.0), "EUR/AUD": (1.6600, 0.0)}


def demo_data():
    """EUR/USD = the scripted LS-FVG day; other pairs = range-bound backgrounds with a mild USD-weak drift."""
    from fxsignal.signal import PairData
    out = {}
    m5 = scenario()
    out["EUR/USD"] = PairData(m5, agg(m5, "15min"), agg(m5, "1h"))
    for i, (pair, (c, drift)) in enumerate(DEMO_CENTERS.items()):
        width = c * 0.0009
        bg = background(seed=11 + i, center=c, lo=c - width, hi=c + width)
        steps = np.arange(len(bg)) / 288.0
        for col in ("open", "high", "low", "close"):
            bg[col] = bg[col] + drift * steps
        bg["bid_open"], bg["ask_open"] = bg["open"] - c * 0.00004, bg["open"] + c * 0.00004
        out[pair] = PairData(bg, agg(bg, "15min"), agg(bg, "1h"))
    return out
