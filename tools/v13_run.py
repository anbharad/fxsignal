"""Run v13 rate-differential swing (pre-registered). Usage: python tools/v13_run.py <m5_dir> <yields.parquet> <out_dir> [start] [end]"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import replay, swing  # noqa: E402

if __name__ == "__main__":
    m5_dir, yp, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    start, end = (sys.argv[4:6] + ["2021-01-01", "2023-12-31"][len(sys.argv[4:6]):])[:2]
    t = swing.run({p: replay.load_m5(m5_dir, p) for p in swing.PAIRS}, pd.read_parquet(yp), start, end)
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "v13_trades.parquet")
    print(len(t), "trades, expectancy", round(t["r"].mean(), 3))
