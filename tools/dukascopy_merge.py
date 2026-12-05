"""Merge dukascopy-node bid and ask M5 CSVs into one parquet per pair (same schema as the live Capital.com
candles: mid OHLC + bid/ask OHLC, index = candle open time UTC). Flat zero-volume candles are dropped.

Usage: python tools/dukascopy_merge.py <raw_dir> <out_dir> <PAIR e.g. EURUSD> [tf: m5|h1]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def load(path: Path, side: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.rename(columns={c: f"{side}_{c}" for c in df.columns})


def main(raw: str, out: str, pair: str, tf: str = "m5") -> None:
    raw_dir, out_dir = Path(raw), Path(out)
    bid = pd.concat([load(p, "bid") for p in sorted(raw_dir.glob(f"{pair.lower()}-{tf}-bid-*.csv"))])
    ask = pd.concat([load(p, "ask") for p in sorted(raw_dir.glob(f"{pair.lower()}-{tf}-ask-*.csv"))])
    df = bid.join(ask, how="inner")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    flat = (df["bid_volume"] <= 0) & (df["bid_high"] == df["bid_low"])
    df = df[~flat]
    for k in ("open", "high", "low", "close"):
        df[k] = (df[f"bid_{k}"] + df[f"ask_{k}"]) / 2
    df["volume"] = df["bid_volume"]
    df = df[["open", "high", "low", "close", "bid_open", "bid_high", "bid_low", "bid_close",
             "ask_open", "ask_high", "ask_low", "ask_close", "volume"]].astype("float64")
    df.index.name = "open_time"
    bad = (df["ask_open"] < df["bid_open"]).sum()
    print(f"{pair}: {len(df)} {tf.upper()} candles {df.index[0]} -> {df.index[-1]}, flats dropped {int(flat.sum())}, "
          f"crossed quotes {int(bad)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for yr, part in df.groupby(df.index.year):
        part.to_parquet(out_dir / f"{pair}_{tf.upper()}_{yr}.parquet", compression="zstd")


if __name__ == "__main__":
    main(*sys.argv[1:5])
