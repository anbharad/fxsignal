"""R-lab data job via DBnomics (mirror of OECD MEI). One request per subject covering all 6 economies.
Writes out/macro/<series>.csv for every returned series and out/macro/raw_index.json. Obs after 2023-12 dropped."""
import json, os, time
import pandas as pd
import requests

H = {"User-Agent": "fxsignal research"}
LOC = ["USA", "EA19", "EA20", "EA", "EMU", "GBR", "JPN", "CHE", "AUS"]
SUBJ = ["IR3TIB01", "IRLTLT01", "CPALTT01", "CPHPTT01", "PRINTO01", "PRMNTO01", "SLRTTO01", "SLRTTO02",
        "LRHUTTTT", "LRUNTTTT", "LMUNRRTT", "XTEXVA01", "XTIMVA01", "NAEXKP01", "PIEAMP01", "PITGIG01", "PIEATI01"]
os.makedirs("out/macro", exist_ok=True)
index = []
for subj in SUBJ:
    dims = json.dumps({"LOCATION": LOC, "SUBJECT": [subj]})
    url = "https://api.db.nomics.world/v22/series/OECD/MEI"
    t = time.time()
    try:
        r = requests.get(url, params={"dimensions": dims, "observations": 1, "limit": 1000, "format": "json"},
                         headers=H, timeout=90)
        js = r.json()
    except Exception as e:
        print(f"ERR {subj} {type(e).__name__} {e}", flush=True); continue
    docs = js.get("series", {}).get("docs", [])
    print(f"SUBJ {subj}: HTTP {r.status_code} {len(docs)} series {time.time()-t:.1f}s", flush=True)
    for d in docs:
        code = d["series_code"]
        per, val = d.get("period", []), d.get("value", [])
        s = pd.DataFrame({"period": per, "value": val})
        s["value"] = pd.to_numeric(s["value"], errors="coerce")
        s = s.dropna()
        if s.empty or code[-1] not in ("M", "Q"):
            continue
        s["date"] = pd.PeriodIndex(s["period"].str.replace("-Q", "Q", regex=False), freq=code[-1]).to_timestamp()
        s = s[s["date"] < "2024-01-01"][["date", "value"]]
        fn = code.replace(".", "_")
        s.to_csv(f"out/macro/{fn}.csv", index=False)
        index.append({"code": code, "file": fn, "start": str(s.date.min().date()), "end": str(s.date.max().date()),
                      "n": len(s), "name": d.get("series_name", "")[:120]})
        print(f"   {code:34} {index[-1]['start']}..{index[-1]['end']} n={len(s)}  {index[-1]['name'][:70]}", flush=True)
    time.sleep(1)
json.dump(index, open("out/macro/raw_index.json", "w"), indent=1)
print("TOTAL", len(index))
