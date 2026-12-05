import json, os, time
import pandas as pd, requests
H = {"User-Agent": "fxsignal research"}
os.makedirs("out/ppi", exist_ok=True)
for q in ["corporate goods price index japan", "japan producer price index monthly", "australia producer price index final demand"]:
    r = requests.get("https://api.db.nomics.world/v22/search", params={"q": q, "limit": 10}, headers=H, timeout=60)
    for d in r.json().get("results", {}).get("docs", [])[:10]:
        print(f"S [{q[:20]}] {d.get('provider_code')}/{d.get('code')} | {d.get('name','')[:80]} | nb_series={d.get('nb_series')}", flush=True)
    time.sleep(1)
def series(path, tag):
    r = requests.get(f"https://api.db.nomics.world/v22/series/{path}", params={"observations": 1}, headers=H, timeout=60)
    docs = r.json().get("series", {}).get("docs", [])
    for d in docs:
        s = pd.DataFrame({"period": d["period"], "value": pd.to_numeric(pd.Series(d["value"]), errors="coerce")}).dropna()
        fn = tag
        s.to_csv(f"out/ppi/{fn}.csv", index=False)
        print(f"G {tag}: {s.period.iloc[0]}..{s.period.iloc[-1]} n={len(s)} {d.get('series_name','')[:80]}", flush=True)
    if not docs: print(f"G {tag}: none HTTP {r.status_code}", flush=True)
series("ONS/MM22/JVZ7_M", "ONS_JVZ7_M")
series("Eurostat/sts_inppd_m/M.PRC_PRR_DOM.B-E36.NSA.I21.EA20", "EA20_PPI_I21")
for p in ["IMF/IFS/M.US.PPPI_IX", "IMF/IFS/M.CH.PPPI_IX", "IMF/IFS/M.JP.PPPI_IX", "IMF/IFS/M.AU.PPPI_IX", "IMF/IFS/M.GB.PPPI_IX"]:
    series(p, p.replace("/", "_").replace(".", "_"))
for p, t in [("OECD/MEI/AUS.PIEAMP01.IXOB.Q", "AUS_PIEAMP01_Q")]:
    series(p, t)
