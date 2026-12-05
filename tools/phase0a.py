"""Run Phase 0A over the dev period and save setups + daily gates.

Usage: python tools/phase0a.py <m5_dir> <out_dir> [start] [end] [pairs comma-separated]
Dev period per spec: 2021-01-01 .. 2023-12-31 (2020 Sep-Dec is warm-up only).
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import replay  # noqa: E402

HIST = None


def _init(m5_dir):
    global HIST
    HIST = replay.load_all(m5_dir)


def _pair_job(args):
    pair, days = args
    rows = []
    t = time.time()
    for k, d in enumerate(days):
        for direction in (1, -1):
            try:
                rows += replay.run_one(pair, d, direction, HIST)
            except Exception as e:  # noqa: BLE001 — record, never silently drop a day
                rows.append({"pair": pair, "date": d, "direction": direction, "state": "ERROR",
                             "code": type(e).__name__, "reason": str(e)[:200]})
        if k % 50 == 0:
            print(f"{pair} {d} {k}/{len(days)} {time.time() - t:.0f}s", flush=True)
    return rows


def _gates_job(days):
    out = []
    for d in days:
        try:
            for (p, direction), v in replay.daily_gates(d, HIST).items():
                out.append({"pair": p, "date": d, "direction": direction, **v})
        except Exception as e:  # noqa: BLE001
            out.append({"pair": "ALL", "date": d, "direction": 0, "error": f"{type(e).__name__}: {e}"[:200]})
    return out


def main(m5_dir, out_dir, start="2021-01-01", end="2023-12-31", pairs=None):
    days = replay.trading_days(start, end)
    pairs = pairs.split(",") if pairs else replay.ENGINE_PAIRS
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(2, initializer=_init, initargs=(m5_dir,)) as pool:
        half = len(days) // 2
        gates = sum(pool.map(_gates_job, [days[:half], days[half:]]), [])
        pd.DataFrame(gates).to_parquet(out / "gates.parquet")
        print("gates done", flush=True)
        rows = sum(pool.map(_pair_job, [(p, days) for p in pairs]), [])
    df = pd.DataFrame(rows)
    df.to_parquet(out / "setups.parquet")
    print(df["state"].value_counts())


if __name__ == "__main__":
    main(*sys.argv[1:])
