"""Fetch every official macro source from GitHub's servers and save a backup copy for the app.

usage: python tools/macro_cache.py            (writes data/macro_cache.json)

The Streamlit app uses this copy only when its own live fetch of a source fails (fxsignal/macrodata.run), and only if
the copy is less than 36 hours old. Freshness/stale rules still apply to the copied data.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fxsignal import macrodata as M  # noqa: E402

KIND = {"2Y": "y2", "CPI": "cpi", "COT": "cot", "VIX": "vix"}


def main() -> dict:
    M.USE_CACHE = False                          # never re-save an old copy
    M.BLS_KEY = os.environ.get("BLS_KEY") or None
    mb = M.build(pd.Timestamp.now(tz="UTC"), ROOT / "data")
    out, failed = {}, []
    for f in mb.fetches:
        if f.ok and f.series is not None and len(f.series):
            out[f.name] = M.cache_entry(f, KIND.get(f.name.split(" ")[0]))
        else:
            failed.append(f"{f.name}: {f.status}")
    p = ROOT / "data" / "macro_cache.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    for k, v in old.items():                     # keep the last good copy of a source that failed this time
        out.setdefault(k, v)
    p.write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"saved {len(out)} series; failed this run: {failed or 'none'}")
    return out


if __name__ == "__main__":
    main()
