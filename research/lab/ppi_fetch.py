"""Final PPI set for R01b. Writes out/ppi/<ccy>.csv (date,value) + out/ppi/meta.json. Obs after 2023-12 dropped."""
import json, os, time
import pandas as pd, requests
H = {"User-Agent": "fxsignal research"}
os.makedirs("out/ppi", exist_ok=True)
meta = {}
def get(path):
    for k in range(4):
        r = requests.get(f"https://api.db.nomics.world/v22/series/{path}", params={"observations": 1}, headers=H, timeout=60)
        if r.status_code == 429: time.sleep(10 * (k + 1)); continue
        return r.json().get("series", {}).get("docs", [])
    return []
def save(ccy, d, freq):
    s = pd.DataFrame({"period": d["period"], "value": pd.to_numeric(pd.Series(d["value"]), errors="coerce")}).dropna()
    s["date"] = pd.PeriodIndex(s["period"].str.replace("-Q", "Q", regex=False), freq=freq).to_timestamp()
    s = s[s.date < "2024-01-01"][["date", "value"]]
    s.to_csv(f"out/ppi/{ccy}.csv", index=False)
    meta[ccy] = {"series": d["series_code"], "provider": d.get("provider_code"), "dataset": d.get("dataset_code"),
                 "name": d.get("series_name", "")[:150], "freq": freq, "start": str(s.date.min().date()), "end": str(s.date.max().date())}
    print(f"OK {ccy}: {meta[ccy]['provider']}/{meta[ccy]['dataset']}/{d['series_code']} {meta[ccy]['start']}..{meta[ccy]['end']} | {meta[ccy]['name'][:90]}", flush=True)
for ccy, path, f in [("USD", "IMF/IFS/M.US.PPPI_IX", "M"), ("CHF", "IMF/IFS/M.CH.PPPI_IX", "M"), ("GBP", "IMF/IFS/M.GB.PPPI_IX", "M"),
                     ("EUR", "Eurostat/sts_inppd_m/M.PRC_PRR_DOM.B-E36.NSA.I21.EA20", "M"), ("AUD", "OECD/MEI/AUS.PIEAMP01.IXOB.Q", "Q")]:
    docs = get(path); time.sleep(2)
    if docs: save(ccy, docs[0], f)
    else: print(f"MISS {ccy} {path}", flush=True)
# Japan: BOJ CGPI 1200000000 = PPI excluding consumption tax, all commodities (monthly)
docs = get("IMF/IFS/M.JP.PPPI_IX"); time.sleep(3)
if docs: save("JPY_IMF", docs[0], "M")
docs = get("BOJ/CGPI/1200000000"); time.sleep(2)
if docs: save("JPY", docs[0], "M")
else: print("MISS JPY", flush=True)
json.dump(meta, open("out/ppi/meta.json", "w"), indent=1)
