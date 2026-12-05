"""Phase 0B step 1: rebuild the daily macro plan for every trading day. Usage:
python tools/v15_plan.py <m5_dir> <macro_dir> <out.pkl> <start> <end> [workers]"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import macro_replay as mr, replay  # noqa: E402

G = {}


def init(m5_dir, macro_dir):
    M = Path(macro_dir)
    y = pd.read_parquet("/home/claude/fxpre/y2/yields_2y.parquet").combine_first(pd.read_parquet("/home/claude/fxmacro/y2/yields_2y.parquet"))
    G["mh"] = mr.MacroHistory(y, pd.read_parquet(M / "policy_rates.parquet"), pd.read_parquet(M / "cpi_yoy.parquet"),
                              pd.read_parquet(M / "vix.parquet")["vix"], pd.read_parquet(M / "cot_net.parquet"))
    G["hist"] = replay.load_all(m5_dir)


def job(days):
    out = []
    for d in days:
        try:
            out.append(mr.plan_day(d, G["hist"], G["mh"]))
        except Exception as e:  # noqa: BLE001
            out.append({"date": d, "error": f"{type(e).__name__}: {e}"[:200], "picks": []})
    return out


if __name__ == "__main__":
    m5, macro, outp, a, b = sys.argv[1:6]
    w = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    days = replay.trading_days(a, b)
    chunks = [days[i::w * 4] for i in range(w * 4)]
    with Pool(w, initializer=init, initargs=(m5, macro)) as p:
        res = sorted(sum(p.map(job, chunks), []), key=lambda r: r["date"])
    pickle.dump(res, open(outp, "wb"))
    n = sum(len(r["picks"]) for r in res)
    print(len(res), "days,", n, "picks,", sum(1 for r in res if "error" in r), "errors")
