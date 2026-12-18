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
                      yaxis_title=pair,
                      xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%H:%M",
                                 dtick=(2 if days <= 1 else 3 if days <= 2 else 6 if days <= 7 else 12) * 3600 * 1000,
                                 tickangle=0, title="Berlin time (hour)"))
    return fig


def daily_paths(h1: pd.DataFrame, pair: str, days: int = 5) -> tuple[go.Figure, pd.DataFrame]:
    """Each Berlin calendar day as a line: pips from that day's first open, x = Berlin hour (candle close hour)."""
    d = _local(h1)
    out = []
    fig = go.Figure()
    p = pip(pair)
    groups = [(k, g) for k, g in d.groupby(d.index.normalize()) if k.dayofweek < 5 or len(g) > 3]
    ends = []
    for k, g in groups[-days:]:
        y = (g.close - g.open.iloc[0]) / p
        x = g.index.hour + 1                                   # close hour of each H1 candle
        last = k == groups[-1][0]
        name = k.strftime("%a %d %b") + (" (today)" if last else "")
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name, line=dict(width=3.5 if last else 1.6),
                                 marker=dict(size=4), hovertemplate=name + " · %{x}:00 · %{y:+.1f} pips<extra></extra>"))
        ends.append([float(x[-1]), float(y.iloc[-1]), k.strftime("%a %d %b")])
        out.append({"day": k.strftime("%a %d %b"), "open": g.open.iloc[0], "high": g.high.max(), "low": g.low.min(),
                    "close": g.close.iloc[-1], "change (pips)": (g.close.iloc[-1] - g.open.iloc[0]) / p,
                    "range (pips)": (g.high.max() - g.low.min()) / p,
                    "high at": g.high.idxmax().strftime("%H:00"), "low at": g.low.idxmin().strftime("%H:00")})
    if ends:                                            # spread labels that would overlap (min gap ~6% of the y range)
        ys = [e[1] for e in ends]
        gap = max(1.0, 0.06 * (max(ys) - min(ys) + 1))
        for e in sorted(ends, key=lambda e: e[1]):
            prev = [o for o in ends if o is not e and abs(o[0] - e[0]) < 3 and o[1] <= e[1] and o[1] > e[1] - gap]
            if prev:
                e[1] = max(o[1] for o in prev) + gap
        for xe, ye, lab in ends:
            fig.add_annotation(x=xe, y=ye, text=lab, showarrow=False, xanchor="left", xshift=6, font=dict(size=11))
    fig.add_hline(y=0, line_width=1, line_color="#999")
    fig.update_layout(height=430, margin=dict(l=10, r=70, t=40, b=10),
                      xaxis=dict(title="Berlin hour (candle close)", dtick=1, range=[0, 25.5],
                                 tickvals=list(range(0, 25)), ticktext=[f"{h:02d}" for h in range(0, 25)]),
                      yaxis_title="pips from day open", legend=dict(orientation="h", y=1.12, x=0))
    return fig, pd.DataFrame(out)


def hour_weekday_heatmap(h1: pd.DataFrame, pair: str) -> tuple[go.Figure, int]:
    """Average absolute H1 move (|close - open|, pips) by weekday x Berlin hour over the loaded history."""
    d = _local(h1)
    d = d[d.index.dayofweek < 5]
    mv = (d.close - d.open).abs() / pip(pair)
    t = mv.groupby([d.index.dayofweek, d.index.hour]).mean().unstack()
    t = t.reindex(index=range(5), columns=range(24))
    days = int(d.index.normalize().nunique())
    hrs = [f"{h:02d}" for h in range(24)]
    zmax = float(np.nanmax(t.values)) if np.isfinite(t.values).any() else 1.0
    fig = go.Figure(go.Heatmap(
        z=t.values, x=hrs, y=WD[:5], colorscale="YlOrRd", zmin=0, zmax=zmax,
        text=[["" if not np.isfinite(v) else f"{v:.0f}" for v in row] for row in t.values], texttemplate="%{text}",
        textfont=dict(size=10),
        colorbar=dict(title=dict(text="avg move<br>per hour<br>(pips)"), tickvals=[0, zmax / 2, zmax],
                      ticktext=["0 · quiet", f"{zmax / 2:.0f} · normal", f"{zmax:.0f} · busiest"]),
        hovertemplate="%{y} %{x}:00–%{x}:59 Berlin · average move %{z:.1f} pips<extra></extra>"))
    # main trading sessions in Berlin time (winter; one hour earlier in summer for London/New York)
    for name, a, b, col in (("Tokyo", 1, 10, "#7c3aed"), ("London", 9, 18, "#2563eb"), ("New York", 14, 23, "#059669")):
        y0 = {"Tokyo": 1.05, "London": 1.19, "New York": 1.33}[name]
        fig.add_shape(type="line", xref="x", yref="paper", x0=hrs[a], x1=hrs[min(b, 23)], y0=y0, y1=y0,
                      line=dict(color=col, width=5))
        fig.add_annotation(xref="x", yref="paper", x=hrs[(a + min(b, 23)) // 2], y=y0, yanchor="bottom", yshift=4,
                           text=f"{name} {a:02d}:00–{b:02d}:00", showarrow=False, font=dict(size=10, color=col))
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=110, b=10),
                      xaxis=dict(title="Berlin hour (candle open)", tickmode="array", tickvals=hrs, ticktext=hrs),
                      yaxis=dict(autorange="reversed"))
    return fig, days
