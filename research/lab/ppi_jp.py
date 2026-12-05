import json, os, time
import pandas as pd, requests
H = {"User-Agent": "fxsignal research"}
os.makedirs("out/ppi", exist_ok=True)
for q in ["All commodities", "PRCG20_2200000000", "2200000000"]:
    r = requests.get("https://api.db.nomics.world/v22/series/BOJ/CGPI", params={"q": q, "limit": 15, "observations": 0}, headers=H, timeout=60)
    js = r.json(); docs = js.get("series", {}).get("docs", [])
    print(f"Q {q}: HTTP {r.status_code} n={js.get('series',{}).get('num_found')}", flush=True)
    for d in docs: print(f"   cand {d['series_code']} | {d.get('series_name','')[:140]}", flush=True)
    time.sleep(3)
r = requests.get("https://api.db.nomics.world/v22/series/BOJ/CGPI", params={"limit": 5, "observations": 0}, headers=H, timeout=60)
for d in r.json().get("series", {}).get("docs", []): print(f"   any {d['series_code']} | {d.get('series_name','')[:140]}", flush=True)
time.sleep(3)
r = requests.get("https://api.db.nomics.world/v22/series/IMF/IFS/M.JP.PPPI_IX", params={"observations": 1}, headers=H, timeout=60)
d = r.json().get("series", {}).get("docs", [])
if d:
    s = pd.DataFrame({"period": d[0]["period"], "value": pd.to_numeric(pd.Series(d[0]["value"]), errors="coerce")}).dropna()
    s["date"] = pd.PeriodIndex(s["period"], freq="M").to_timestamp(); s[["date", "value"]].to_csv("out/ppi/JPY_IMF.csv", index=False)
    print("IMF JP", s.period.iloc[0], s.period.iloc[-1], flush=True)
