"""ATR (Wilder), ADR, fractal swings (spec §9A, P01–P03)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .params import P


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr_wilder(df: pd.DataFrame, n: int = P["P02_atr_period"]) -> pd.Series:
    """ATR value AT each candle (including it). First value = mean of first n TR, then (13*prev + TR)/14."""
    tr = true_range(df).to_numpy()
    out = np.full(len(tr), np.nan)
    if len(tr) >= n:
        out[n - 1] = tr[:n].mean()
        for i in range(n, len(tr)):
            out[i] = ((n - 1) * out[i - 1] + tr[i]) / n
    return pd.Series(out, index=df.index)


def atr_before(df: pd.DataFrame, i: int, atr: pd.Series | None = None) -> float:
    """ATR from the last candle closed BEFORE candle i (spec P02)."""
    a = atr if atr is not None else atr_wilder(df)
    return float(a.iloc[i - 1]) if i >= 1 else float("nan")


def atr_asof(df: pd.DataFrame, t: pd.Timestamp, atr: pd.Series | None = None) -> float:
    """ATR of the last candle with close_time <= t."""
    a = atr if atr is not None else atr_wilder(df)
    m = df["close_time"] <= t
    if not m.any():
        return float("nan")
    return float(a[m].iloc[-1])


def adr(d1: pd.DataFrame, n: int = P["P03_adr_days"]) -> pd.Series:
    """ADR at each D1 = mean range of the last n completed days INCLUDING this one."""
    return (d1["high"] - d1["low"]).rolling(n).mean()


@dataclass(frozen=True)
class Swing:
    kind: str            # "high" | "low"
    price: float
    candle_time: pd.Timestamp   # open time of swing candle
    confirmed_at: pd.Timestamp  # close time of 2nd right-hand candle


def swings(df: pd.DataFrame, k: int = P["P01_fractal_k"]) -> list[Swing]:
    """Strict fractals: high > k candles each side (low < ...). Confirmed at close of k-th right candle."""
    h, lo = df["high"].to_numpy(), df["low"].to_numpy()
    ct = df["close_time"].to_numpy()
    idx = df.index
    out: list[Swing] = []
    for i in range(k, len(df) - k):
        win_h = np.r_[h[i - k:i], h[i + 1:i + k + 1]]
        win_l = np.r_[lo[i - k:i], lo[i + 1:i + k + 1]]
        conf = pd.Timestamp(ct[i + k]).tz_localize("UTC") if pd.Timestamp(ct[i + k]).tzinfo is None else pd.Timestamp(ct[i + k])
        if h[i] > win_h.max():
            out.append(Swing("high", float(h[i]), idx[i], conf))
        if lo[i] < win_l.min():
            out.append(Swing("low", float(lo[i]), idx[i], conf))
    return out


def confirmed_by(sw: list[Swing], t: pd.Timestamp, kind: str | None = None) -> list[Swing]:
    return [s for s in sw if s.confirmed_at <= t and (kind is None or s.kind == kind)]
