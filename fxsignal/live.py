"""Fetch and cache candles from Capital.com for on-demand evaluation."""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from .connectors.capital import CapitalClient
from .signal import PairData

NEEDED = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF", "EUR/CHF", "EUR/AUD"]
HISTORY = {"M5": pd.Timedelta(days=32), "M15": pd.Timedelta(days=12), "H1": pd.Timedelta(days=130)}


def _cached(client: CapitalClient, pair: str, tf: str, now: pd.Timestamp, cache_dir: Path) -> pd.DataFrame:
    f = cache_dir / f"{pair.replace('/', '')}_{tf}.pkl"
    start = now - HISTORY[tf]
    old = pickle.loads(f.read_bytes()) if f.exists() else None
    if old is not None and len(old):
        old = old[old.index >= start]
        # re-fetch the last cached candle too (it may have been incomplete when stored)
        fetch_from = old.index[-1] if len(old) else start
    else:
        fetch_from = start
    new = client.candles(pair, tf, fetch_from, now)
    df = new if old is None or not len(old) else pd.concat([old[old.index < fetch_from], new])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(df))
    return df


def load_live(client: CapitalClient, now: pd.Timestamp, cache_dir: str | Path = ".cache") -> dict[str, PairData]:
    cache = Path(cache_dir)
    out = {}
    for pair in NEEDED:
        out[pair] = PairData(*(_cached(client, pair, tf, now, cache) for tf in ("M5", "M15", "H1")))
    return out
