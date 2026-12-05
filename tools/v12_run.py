"""Run v12 candidates C1–C3 on the dev period (pre-registered rules). Usage: python tools/v12_run.py <m5_dir> <out_dir>"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import candidates, replay  # noqa: E402

M5 = None


def job(pair):
    m5 = replay.load_m5(M5, pair)
    return candidates.run({pair: m5}, "2021-01-01", "2023-12-31")


if __name__ == "__main__":
    M5, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with Pool(2) as p:
        df = pd.concat(p.map(job, candidates.PAIRS), ignore_index=True)
    df.to_parquet(out / "v12_trades.parquet")
    print(df.groupby(["candidate", "skip"], dropna=False).size())
