"""Exploration: which OECD SDMX series exist for the 6 economies (printed to the job log)."""
import io
import sys

import pandas as pd
import requests

H = {"User-Agent": "fxsignal research (github anbharad/fxsignal)"}
AREAS = ["USA", "EA20", "GBR", "JPN", "CHE", "AUS"]
FLOWS = {
    "KEI": "OECD.SDD.STES,DSD_KEI@DF_KEI,4.0",
    "STES_FIN": "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0",
    "QNA_GDP": "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD,1.1",
    "IMTS": "OECD.SDD.TPS,DSD_IMTS@DF_IMTS,1.0",
}
for name, flow in FLOWS.items():
    for a in AREAS:
        url = f"https://sdmx.oecd.org/public/rest/data/{flow}/{a}..?startPeriod=2023-01&format=csvfilewithlabels"
        try:
            r = requests.get(url, headers=H, timeout=60)
            if r.status_code != 200:
                url2 = f"https://sdmx.oecd.org/public/rest/data/{flow}/{a}?startPeriod=2023-01&format=csvfilewithlabels"
                r = requests.get(url2, headers=H, timeout=60)
            print(f"== {name} {a}: HTTP {r.status_code} {len(r.content)} bytes")
            if r.status_code == 200 and len(r.content) > 100:
                df = pd.read_csv(io.StringIO(r.text))
                cols = [c for c in df.columns if c.isupper() and c not in ("OBS_VALUE", "TIME_PERIOD", "DATAFLOW", "STRUCTURE", "STRUCTURE_ID", "ACTION")]
                print("   columns:", list(df.columns)[:30])
                keycols = [c for c in df.columns if df[c].nunique() < 60 and c not in ("OBS_VALUE",)]
                for c in keycols:
                    vals = df[c].dropna().astype(str).unique()
                    if 1 < len(vals) < 60:
                        print(f"   {c}: {list(vals)[:40]}")
            else:
                print("   ", r.text[:300].replace("\n", " "))
        except Exception as e:
            print(f"== {name} {a}: {type(e).__name__} {e}")
        if a == "USA" and name != "KEI":
            pass
sys.stdout.flush()
