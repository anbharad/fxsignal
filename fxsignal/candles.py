"""Candle frames.

Convention: DataFrame indexed by candle OPEN time (UTC, tz-aware), columns open/high/low/close (mid)
and close_time. Optional bid_open/ask_open for spread at the open. A candle is known only at close_time.
"""
from __future__ import annotations

import pandas as pd

from .timeutil import ny_key_to_utc, ny_shift_key

DUR = {"M5": pd.Timedelta(minutes=5), "M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1)}
OHLC = ["open", "high", "low", "close"]


def with_close_time(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    out = df.copy()
    out["close_time"] = out.index + DUR[tf]
    return out


def closed_before(df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Candles whose close_time <= t (information available at t)."""
    return df[df["close_time"] <= t]


def resample_ny(h1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Aggregate H1 into H4, D1 or W1 aligned to New York 17:00 (spec §5, §24B)."""
    key = ny_shift_key(h1.index)
    if tf == "H4":
        k = key.floor("4h")
        span = pd.Timedelta(hours=4)
    elif tf == "D1":
        k = key.floor("D")
        span = pd.Timedelta(days=1)
    elif tf == "W1":
        k = (key.floor("D") - pd.to_timedelta(key.dayofweek, unit="D"))  # Monday 00:00 shifted = Sunday 17:00 NY
        span = pd.Timedelta(days=7)
    else:
        raise ValueError(tf)
    g = h1[OHLC].groupby(k)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(),
        "low": g["low"].min(), "close": g["close"].last(),
    })
    out["bucket"] = out.index
    out.index = [ny_key_to_utc(b) for b in out.index]
    out.index = pd.DatetimeIndex(out.index, name="open_time")
    if tf == "W1":
        # forex week ends Friday 17:00 NY
        out["close_time"] = [ny_key_to_utc(b + pd.Timedelta(days=5)) for b in out["bucket"]]
    else:
        out["close_time"] = [ny_key_to_utc(b + span) for b in out["bucket"]]
    return out.drop(columns="bucket")


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Price mirror for SHORT logic: p -> -p, high<->low, bid<->ask. Short rules are then the long rules."""
    out = df.copy()
    out["open"], out["close"] = -df["open"], -df["close"]
    out["high"], out["low"] = -df["low"], -df["high"]
    if "bid_open" in df and "ask_open" in df:
        out["bid_open"], out["ask_open"] = -df["ask_open"], -df["bid_open"]
    return out
