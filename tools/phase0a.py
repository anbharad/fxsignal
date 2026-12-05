"""Run Phase 0A (technical-only replay) for one research variant and save setups (+ optionally daily gates).

Examples:
  python tools/phase0a.py --m5 data/m5 --out out --variant A --pairs EUR/USD
  python tools/phase0a.py --m5 data/m5 --out out --gates-only
Dev period per spec: 2021-01-01 .. 2023-12-31 (Sep–Dec 2020 is warm-up only). Never point this at 2024+ data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import replay, variants  # noqa: E402

HIST = None


def _init(m5_dir, variant):
    global HIST
    variants.apply(variant)
    HIST = replay.load_all(m5_dir)


def _pair_job(args):
    pair, days = args
    rows, t = [], time.time()
    for k, d in enumerate(days):
        for direction in (1, -1):
            try:
                rows += replay.run_one(pair, d, direction, HIST)
            except Exception as e:  # noqa: BLE001 — record, never silently drop a day
                rows.append({"pair": pair, "date": d, "direction": direction, "state": "ERROR",
                             "code": type(e).__name__, "reason": str(e)[:200]})
        if k % 100 == 0:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--variant", default="A", choices=sorted(variants.VARIANTS))
    ap.add_argument("--pairs", default=",".join(replay.ENGINE_PAIRS))
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if pd.Timestamp(a.end) >= pd.Timestamp("2024-01-01"):
        sys.exit("refusing: 2024+ is the untouched out-of-sample period")
    days = replay.trading_days(a.start, a.end)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = variants.apply(a.variant)
    pairs = a.pairs.split(",")
    with Pool(min(a.workers, max(1, len(pairs))) if not a.gates_only else a.workers,
              initializer=_init, initargs=(a.m5, a.variant)) as pool:
        if a.gates_only:
            chunks = [days[i::a.workers] for i in range(a.workers)]
            pd.DataFrame(sum(pool.map(_gates_job, chunks), [])).to_parquet(out / "gates.parquet")
            print("gates done")
            return
        rows = sum(pool.map(_pair_job, [(p, days) for p in pairs]), [])
    df = pd.DataFrame(rows)
    df["variant"] = a.variant
    tag = f"{a.variant}_{'-'.join(p.replace('/', '') for p in pairs)}"
    df.to_parquet(out / f"setups_{tag}.parquet")
    (out / f"config_{tag}.json").write_text(json.dumps(cfg, indent=1))
    print(df["state"].value_counts().to_string())


if __name__ == "__main__":
    main()
