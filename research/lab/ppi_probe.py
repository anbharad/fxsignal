"""Probe DBnomics for PPI series for US, EA, GB, JP, CH, AU (IMF IFS + others). Saves monthly/quarterly series."""
import json, os, time
import pandas as pd, requests
H = {"User-Agent": "fxsignal research"}
os.makedirs("out/ppi", exist_ok=True)
found = []
def grab(provider, dataset, dims, tag):
    url = f"https://api.db.nomics.world/v22/series/{provider}/{dataset}"
    try:
        r = requests.get(url, params={"dimensions": json.dumps(dims), "observations": 1, "limit": 200}, headers=H, timeout=90)
        docs = r.json().get("series", {}).get("docs", [])
    except Exception as e:
        print(f"ERR {tag} {e}", flush=True); return
    print(f"Q {tag}: HTTP {r.status_code} {len(docs)} series", flush=True)
    for d in docs:
        per = pd.Series(d.get("period", [])); val = pd.to_numeric(pd.Series(d.get("value", [])), errors="coerce")
        s = pd.DataFrame({"period": per, "value": val}).dropna()
        if s.empty: continue
        code = f"{provider}_{dataset}_{d['series_code']}".replace(".", "_").replace("/", "_")
        s.to_csv(f"out/ppi/{code}.csv", index=False)
        found.append({"code": code, "start": s.period.iloc[0], "end": s.period.iloc[-1], "n": len(s), "name": d.get("series_name", "")[:100]})
        print(f"   {code:60} {s.period.iloc[0]}..{s.period.iloc[-1]} n={len(s)} {d.get('series_name','')[:70]}", flush=True)
    time.sleep(1)
areas = ["US", "U2", "GB", "JP", "CH", "AU"]
grab("IMF", "IFS", {"REF_AREA": areas, "INDICATOR": ["PPPI_IX", "PPPIGE_IX", "PPPIM_IX"]}, "IMF IFS PPI")
grab("IMF", "CPI", {"REF_AREA": areas, "INDICATOR": ["PPPI_IX"]}, "IMF CPI-db PPI")
grab("BOJ", "PR01", {}, "BOJ PR01 (all)")  # may be large; limit 200
grab("Eurostat", "sts_inppd_m", {"geo": ["EA19", "EA20"], "nace_r2": ["B-E36"], "indic_bt": ["PRC_PRR_DOM", "PRIN"], "s_adj": ["NSA"], "unit": ["I15", "I21"]}, "Eurostat PPI EA")
grab("ONS", "MM22", {}, "ONS MM22")
grab("ABS", "PPI", {}, "ABS PPI")
json.dump(found, open("out/ppi/index.json", "w"), indent=1)
print("TOTAL", len(found))
