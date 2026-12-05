"""R-lab data job: monthly macro history (OECD MEI mirror on FRED) for USD/EUR/GBP/JPY/CHF/AUD.

Tries candidate FRED ids per (economy, variable); keeps every series that downloads, records
coverage, and picks the first candidate with data from <=2003 as 'primary'. Output: out/macro/*.csv,
out/macro/catalog.json. Data are latest-vintage (revised) - a known limitation, partly mitigated by
the papers' publication lags (D&H: 3 months, De Zwart: 6 months).
Sample cut: observations after 2023-12 are dropped here (2024+ holdout never stored).
"""
import io, json, os, time
import pandas as pd
import requests

H = {"User-Agent": "fxsignal research"}
ECON = {"USD": ("US", "USA"), "EUR": ("EZ", "EA19"), "GBP": ("GB", "GBR"),
        "JPY": ("JP", "JPN"), "CHF": ("CH", "CHE"), "AUD": ("AU", "AUS")}

def cands(var, c2, c3):
    m = {
        "short3m": [f"IR3TIB01{c2}M156N", f"IR3TIB01{c3}M156N"],
        "rate10y": [f"IRLTLT01{c2}M156N", f"IRLTLT01{c3}M156N"],
        "cpi":     [f"CPALTT01{c2}M661N", f"{c3}CPIALLMINMEI", f"CP0000{c2}M086NEST", f"CPHPTT01{c2}M661N",
                    f"CPALTT01{c2}Q661N", f"{c3}CPIALLQINMEI"],
        "ip":      [f"{c3}PROINDMISMEI", f"PRINTO01{c2}M661S", f"PRMNTO01{c2}M661S", f"PRINTO01{c3}M661S",
                    f"{c3}PROINDQISMEI", f"PRINTO01{c2}Q661S", f"PRMNTO01{c2}Q661S"],
        "retail":  [f"SLRTTO01{c2}M661S", f"SLRTTO02{c2}M661S", f"SLRTTO01{c3}M661S", f"{c3}SLRTTO01IXOBSAM",
                    f"SLRTTO01{c2}Q661S", f"SLRTTO02{c2}Q661S"],
        "unemp":   [f"LRHUTTTT{c2}M156S", f"LRUNTTTT{c2}M156S", f"LMUNRRTT{c2}M156S", f"LRHUTTTT{c3}M156S",
                    f"LRHUTTTT{c2}Q156S", f"LRUNTTTT{c2}Q156S", f"LMUNRRTT{c2}Q156S"],
        "exports": [f"XTEXVA01{c2}M667S", f"XTEXVA01{c2}M664S", f"XTEXVA01{c3}M667S", f"XTEXVA01{c2}Q667S"],
        "imports": [f"XTIMVA01{c2}M667S", f"XTIMVA01{c2}M664S", f"XTIMVA01{c3}M667S", f"XTIMVA01{c2}Q667S"],
        "gdp":     [f"NAEXKP01{c2}Q652S", f"CLVMNACSCAB1GQ{c2}", f"NAEXKP01{c3}Q652S", f"NGDPRSAXDC{c2}Q"],
        "ppi":     [f"PIEAMP01{c2}M661N", f"PITGIG01{c2}M661N", f"PIEATI01{c2}M661N", f"PPIACO" if c2 == "US" else f"PIEAMP02{c2}M661N"],
    }
    return m[var]

def fetch(sid):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    err = "failed"
    for k in range(2):
        try:
            r = requests.get(url, headers=H, timeout=30)
            head = r.text[:40].lower()
            if r.status_code == 200 and (head.startswith("observation_date") or head.startswith("date")):
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = ["date", "value"]
                df["date"] = pd.to_datetime(df["date"])
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df = df.dropna()
                return df[df["date"] < "2024-01-01"], url
            if r.status_code in (200, 400, 404):
                return None, f"HTTP {r.status_code} not csv"
            err = f"HTTP {r.status_code}"
        except Exception as e:
            err = type(e).__name__
        time.sleep(3)
    return None, err


os.makedirs("out/macro", exist_ok=True)
cat = {}
for ccy, (c2, c3) in ECON.items():
    for var in ["short3m", "rate10y", "cpi", "ip", "retail", "unemp", "exports", "imports", "gdp", "ppi"]:
        rows = []
        for sid in dict.fromkeys(cands(var, c2, c3)):
            df, info = fetch(sid)
            time.sleep(0.4)
            if df is None or df.empty:
                rows.append({"id": sid, "ok": False, "info": info}); continue
            df.to_csv(f"out/macro/{sid}.csv", index=False)
            freq = "Q" if df["date"].dt.month.diff().dropna().median() >= 3 else "M"
            rows.append({"id": sid, "ok": True, "start": str(df.date.min().date()), "end": str(df.date.max().date()),
                         "n": len(df), "freq": freq})
        good = [r for r in rows if r["ok"] and r["start"] <= "2003-12-31" and r["end"] >= "2023-06-01"]
        good_m = [r for r in good if r["freq"] == "M"]
        prim = (good_m or good or [r for r in rows if r["ok"]] or [None])[0]
        cat[f"{ccy}:{var}"] = {"primary": prim, "tried": rows}
        p = prim or {}
        print(f"{ccy:4}{var:9} {p.get('id','-'):24} {p.get('freq','')} {p.get('start','')}..{p.get('end','')}  "
              f"ok={sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
json.dump(cat, open("out/macro/catalog.json", "w"), indent=1)
