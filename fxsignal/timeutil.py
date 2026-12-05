"""Time conventions. UTC is authoritative; Berlin is display/rule time; D1/H4/W1 boundaries are New York 17:00."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

UTC = ZoneInfo("UTC")
BERLIN = ZoneInfo("Europe/Berlin")
NY = ZoneInfo("America/New_York")


def berlin_dt(d: date, hhmm: str) -> pd.Timestamp:
    """Berlin wall-clock time on date d, returned as a UTC timestamp."""
    h, m = map(int, hhmm.split(":"))
    return pd.Timestamp(datetime.combine(d, time(h, m)), tz=BERLIN).tz_convert(UTC)


def to_berlin(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert(BERLIN)


def berlin_date(ts: pd.Timestamp) -> date:
    return ts.tz_convert(BERLIN).date()


def ny_shift_key(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """NY wall time + 7h, tz-naive. NY 17:00 maps to 00:00, so flooring gives NY-17:00-aligned buckets."""
    return idx.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)


def ny_key_to_utc(key: pd.Timestamp) -> pd.Timestamp:
    """Inverse of ny_shift_key for a bucket boundary."""
    return pd.Timestamp(key - pd.Timedelta(hours=7)).tz_localize(NY).tz_convert(UTC)


def last_completed_ny_day_close(now: pd.Timestamp) -> pd.Timestamp:
    """UTC timestamp of the most recent NY 17:00 at or before now."""
    ny_now = now.tz_convert(NY)
    cand = ny_now.normalize() + pd.Timedelta(hours=17)
    if cand > ny_now:
        cand -= pd.Timedelta(days=1)
    return cand.tz_convert(UTC)


def utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)
