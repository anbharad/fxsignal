"""Upcoming economic events from the free Forex Factory weekly JSON feed (schedule, forecast, previous).

The free feed carries no released 'actual' values. Used for display (event warnings) only. Parsing is defensive:
a feed without the expected keys is reported as SCHEMA_CHANGED, never guessed.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import requests

URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CCY = {"USD", "EUR", "GBP", "JPY", "CHF", "AUD"}
NEED = {"title", "country", "date", "impact"}


def parse(items) -> tuple[pd.DataFrame, str]:
    """-> (events with time_utc, currency, impact, event, forecast, previous), status"""
    if not isinstance(items, list):
        return pd.DataFrame(), "SCHEMA_CHANGED (not a list)"
    rows = []
    for it in items:
        if not isinstance(it, dict) or not NEED <= set(it):
            return pd.DataFrame(), f"SCHEMA_CHANGED (missing {sorted(NEED - set(it) if isinstance(it, dict) else NEED)})"
        if str(it["country"]).upper() not in CCY:
            continue
        try:
            t = pd.Timestamp(it["date"])
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        except Exception:
            continue
        rows.append({"time_utc": t, "currency": str(it["country"]).upper(), "impact": str(it["impact"]),
                     "event": str(it["title"]), "forecast": it.get("forecast") or "", "previous": it.get("previous") or ""})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("time_utc").reset_index(drop=True)
    return df, "FRESH"


def fetch(timeout: int = 15) -> tuple[pd.DataFrame, str]:
    try:
        r = requests.get(URL, timeout=timeout, headers={"User-Agent": "fxsignal-display/0.4 (personal, hourly)"})
        if r.status_code == 429:
            return pd.DataFrame(), "SOURCE_ERROR (rate limited, retry later)"
        r.raise_for_status()
        return parse(r.json())
    except ValueError:
        return pd.DataFrame(), "SCHEMA_CHANGED (not JSON)"
    except Exception as e:
        return pd.DataFrame(), f"SOURCE_ERROR ({type(e).__name__})"


def upcoming(df: pd.DataFrame, now: pd.Timestamp, hours: int = 24, impacts=("High",)) -> pd.DataFrame:
    if df is None or not len(df):
        return pd.DataFrame()
    m = (df.time_utc >= now) & (df.time_utc <= now + pd.Timedelta(hours=hours)) & df.impact.isin(impacts)
    return df[m]


def next_event_by_ccy(df: pd.DataFrame, now: pd.Timestamp, hours: int = 4) -> dict:
    u = upcoming(df, now, hours)
    out = {}
    for c, g in (u.groupby("currency") if len(u) else []):
        e = g.iloc[0]
        out[c] = f"{e.event} {e.time_utc.tz_convert('Europe/Berlin'):%H:%M}"
    return out
