"""Fixed series-selection rules (decided on coverage only, before any R01/R04-F result).
usage: build_catalog.py <dbnomics_out_macro_dir> <bis_cpi_yoy.parquet> <dest_dir>"""
import json, os, shutil, sys
import pandas as pd

SRC, BIS, DST = sys.argv[1:4]
os.makedirs(DST, exist_ok=True)
LOC = {"USD": "USA", "EUR": "EA20", "GBP": "GBR", "JPY": "JPN", "CHF": "CHE", "AUD": "AUS"}
RATE_LOC = {**LOC, "EUR": "EA19"}  # euro-area rates only published as EA19
# (subject, measure) in preference order; monthly preferred, quarterly fallback
RULES = {
    "short3m": [("IR3TIB01", "ST")],
    "rate10y": [("IRLTLT01", "ST")],
    "cpi":     [("CPALTT01", "IXOB")],
    "ip":      [("PRINTO01", "IXOBSA")],
    "retail":  [("SLRTTO01", "IXOBSA")],
    "unemp":   [("LRHUTTTT", "STSA"), ("LMUNRRTT", "STSA")],
    "exports": [("XTEXVA01", "CXMLSA")],
    "imports": [("XTIMVA01", "CXMLSA")],
    "gdp":     [("NAEXKP01", "IXOBSA")],
}
idx = {d["code"]: d for d in json.load(open(f"{SRC}/raw_index.json"))}
cat = {}
for ccy in LOC:
    for var, prefs in RULES.items():
        loc = RATE_LOC[ccy] if var in ("short3m", "rate10y") else LOC[ccy]
        pick = None
        for freq in ("M", "Q"):
            for subj, meas in prefs:
                d = idx.get(f"{loc}.{subj}.{meas}.{freq}")
                if d and d["start"] <= "2002-12-31" and d["end"] >= "2023-06-01":
                    pick = (d, freq); break
            if pick: break
        if ccy == "JPY" and var == "cpi":  # MEI ends 2021-06: splice BIS YoY (identical on overlap)
            d = idx["JPN.CPALTT01.IXOB.M"]
            s = pd.read_csv(f"{SRC}/{d['file']}.csv", parse_dates=["date"]).set_index("date")["value"]
            yoy = pd.read_parquet(BIS)["JPY"].dropna()
            for t in yoy.index[yoy.index > s.index.max()]:
                s.loc[t] = s.loc[t - pd.DateOffset(years=1)] * (1 + yoy.loc[t] / 100)
            s = s.sort_index()
            s[s.index < "2024-01-01"].rename("value").to_frame().reset_index().to_csv(f"{DST}/JPN_CPI_SPLICED.csv", index=False)
            cat[f"{ccy}:{var}"] = {"primary": {"id": "JPN_CPI_SPLICED", "freq": "M", "start": str(s.index.min().date()),
                                               "end": str(s.index.max().date()), "note": "MEI IXOB to 2021-06 + BIS YoY"}}
            continue
        if not pick:
            raise SystemExit(f"no series for {ccy}:{var}")
        d, freq = pick
        shutil.copy(f"{SRC}/{d['file']}.csv", f"{DST}/{d['file']}.csv")
        cat[f"{ccy}:{var}"] = {"primary": {"id": d["file"], "freq": freq, "start": d["start"], "end": d["end"]}}
for k, v in cat.items():
    p = v["primary"]; print(f"{k:12} {p['id']:28} {p['freq']} {p['start']}..{p['end']}")
json.dump(cat, open(f"{DST}/catalog.json", "w"), indent=1)
