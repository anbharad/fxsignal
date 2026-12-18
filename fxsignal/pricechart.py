"""Price charts for one pair (display only): candles over time, each day's path by hour, average move by weekday x hour.

All times in Berlin. Pip size 0.01 for JPY pairs, 0.0001 otherwise. Input: H1 candles indexed by open time (UTC)
with open/high/low/close (Capital.com mid prices).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BERLIN = "Europe/Berlin"
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def pip(pair: str) -> float:
    return 0.01 if "JPY" in pair else 0.0001


def _local(h1: pd.DataFrame) -> pd.DataFrame:
    d = h1[["open", "high", "low", "close"]].astype(float).dropna().copy()
    d.index = d.index.tz_convert(BERLIN)
    return d[~d.index.duplicated(keep="last")].sort_index()


def candles(h1: pd.DataFrame, pair: str, days: int = 5) -> go.Figure:
    d = _local(h1)
    if not len(d):
        return go.Figure()
    tdays = [x for x in pd.unique(d.index.normalize()) if pd.Timestamp(x).dayofweek < 5][-days:]
    d = d[d.index >= tdays[0]]
    fig = go.Figure(go.Candlestick(x=d.index, open=d.open, high=d.high, low=d.low, close=d.close, name=pair,
                                   increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
    for day in tdays:
        fig.add_vline(x=day, line_width=1, line_dash="dot", line_color="#999")
        fig.add_annotation(x=day, y=1.02, yref="paper", text=pd.Timestamp(day).strftime("%a %d %b"), showarrow=False,
                           xanchor="left", font=dict(size=11, color="#666"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False,
                      yaxis_title=pair, xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


def daily_paths(h1: pd.DataFrame, pair: str, days: int = 5) -> tuple[go.Figure, pd.DataFrame]:
    """Each Berlin calendar day as a line: pips from that day's first open, x = Berlin hour (candle close hour)."""
    d = _local(h1)
    out = []
    fig = go.Figure()
    p = pip(pair)
    groups = [(k, g) for k, g in d.groupby(d.index.normalize()) if k.dayofweek < 5 or len(g) > 3]
    for k, g in groups[-days:]:
        y = (g.close - g.open.iloc[0]) / p
        x = g.index.hour + 1                                   # close hour of each H1 candle
        last = k == groups[-1][0]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=k.strftime("%a %d %b"),
                                 line=dict(width=3.5 if last else 1.6), marker=dict(size=4)))
        out.append({"day": k.strftime("%a %d %b"), "open": g.open.iloc[0], "high": g.high.max(), "low": g.low.min(),
                    "close": g.close.iloc[-1], "change (pips)": (g.close.iloc[-1] - g.open.iloc[0]) / p,
                    "range (pips)": (g.high.max() - g.low.min()) / p,
                    "high at": g.high.idxmax().strftime("%H:00"), "low at": g.low.idxmin().strftime("%H:00")})
    fig.add_hline(y=0, line_width=1, line_color="#999")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(title="Berlin hour", dtick=2, range=[0, 24]),
                      yaxis_title="pips from day open", legend=dict(orientation="h", y=-0.2))
    return fig, pd.DataFrame(out)


def hour_weekday_heatmap(h1: pd.DataFrame, pair: str) -> tuple[go.Figure, int]:
    """Average absolute H1 move (|close - open|, pips) by weekday x Berlin hour over the loaded history."""
    d = _local(h1)
    d = d[d.index.dayofweek < 5]
    mv = (d.close - d.open).abs() / pip(pair)
    t = mv.groupby([d.index.dayofweek, d.index.hour]).mean().unstack()
    t = t.reindex(index=range(5), columns=range(24))
    days = int(d.index.normalize().nunique())
    fig = go.Figure(go.Heatmap(z=t.values, x=[f"{h:02d}" for h in range(24)], y=WD[:5], colorscale="YlOrRd",
                               colorbar=dict(title="pips"), hovertemplate="%{y} %{x}:00 · %{z:.1f} pips<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Berlin hour (candle open)",
                      yaxis=dict(autorange="reversed"))
    return fig, days
