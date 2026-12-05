import os, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, ".")
from fxsignal import macrodata
macrodata.BLS_KEY = os.environ.get("BLS_KEY") or None
mb = macrodata.build(pd.Timestamp.now(tz="UTC"), Path("data"))
for r in mb.audit:
    print(f"AUD {r['ccy']:4} {r['factor']:7} {r['status']:14} use={r['use']} {str(r.get('source'))[:30]:30} {str(r.get('note'))[:70]}")
