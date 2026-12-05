"""Historical macro inputs 2012–2023 for Phase 0B (v15). Runs on GitHub Actions. Writes out/*.parquet and prints a
coverage report. Every source is tried in order; failures are printed, never silently filled."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import macrodata as md  # noqa: E402

S, E = "2012-01-01", "2023-12-31"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
LOG = {}


def attempt(name, fns):
    errs = []
    for label, fn in fns:
        try:
            s = fn()
            if s is None or len(s) == 0:
                raise ValueError("empty")
            s = s.sort_index()
            s = s[~s.index.duplicated(keep="last")]
            LOG[name] = {"source": label, "n": int(len(s)), "first": str(s.index.min())[:10], "last": str(s.index.max())[:10],
                         "errors": errs}
            print(f"{name}: OK via {label} ({len(s)} obs {s.index.min()} .. {s.index.max()})", flush=True)
            return s
        except Exception as e:  # noqa: BLE001
            errs.append(f"{label}: {type(e).__name__}: {str(e)[:150]}")
            print(f"{name}: {label} failed: {errs[-1]}", flush=True)
    LOG[name] = {"source": None, "errors": errs}
    return None


def fred(series):
    df = pd.read_csv(io.StringIO(md._get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}").text), dtype=str)
    dcol = df.columns[0]
    return pd.Series(pd.to_numeric(df[series], errors="coerce").values, index=pd.to_datetime(df[dcol])).dropna()


def ecb(key):
    df = pd.read_csv(io.StringIO(md._get(f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={S}&endPeriod={E}").text))
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=pd.to_datetime(df["TIME_PERIOD"]))


def boe(code):
    url = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/2012"
           f"&Dateto=31/Dec/2023&SeriesCodes={code}&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research)"}, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0], format="%d %b %Y")).dropna()


def rba(table, sid):
    raw = md._get(f"https://www.rba.gov.au/statistics/tables/csv/{table}-data.csv").content.decode("latin-1")
    rows = list(csv.reader(io.StringIO(raw)))
    ids = [x.strip() for x in next(r for r in rows if r and r[0].strip().lower() == "series id")]
    col = ids.index(sid)
    data = [(md._parse_date(r[0]), r[col]) for r in rows if r and md._parse_date(r[0]) is not None and len(r) > col and r[col].strip()]
    return pd.Series([float(v) for _, v in data], index=pd.DatetimeIndex([d for d, _ in data]))


def step(changes, start_level):
    """Hand-entered change table -> daily step series (fallback only, flagged in the log)."""
    idx = pd.bdate_range(S, E)
    s = pd.Series(start_level, index=idx, dtype=float)
    for d, lvl in changes:
        s[s.index >= pd.Timestamp(d)] = lvl
    return s


# --- policy rates (daily)
rates = {
    "USD": attempt("rate_USD", [("FRED DFEDTARU", lambda: fred("DFEDTARU")), ("FRED DFF", lambda: fred("DFF"))]),
    "EUR": attempt("rate_EUR", [("ECB DFR", lambda: ecb("FM/B.U2.EUR.4F.KR.DFR.LEV")), ("ECB DFR D", lambda: ecb("FM/D.U2.EUR.4F.KR.DFR.LEV"))]),
    "GBP": attempt("rate_GBP", [("BoE IUDBEDR", lambda: boe("IUDBEDR")), ("FRED BOERUKM", lambda: fred("BOERUKM"))]),
    "AUD": attempt("rate_AUD", [("RBA F1 FIRMMCRTD", lambda: rba("f1", "FIRMMCRTD")), ("RBA F1.1 FIRMMCRT", lambda: rba("f1.1", "FIRMMCRT"))]),
    # BoJ: -0.1% announced 29 Jan 2016 (effective 16 Feb 2016); no other policy-rate change 2012–2023.
    "JPY": attempt("rate_JPY", [("hand table (BoJ)", lambda: step([("2016-01-29", -0.1)], 0.1))]),
    # SNB: 3M Libor target midpoint until Jun 2019, policy rate after. 15 Jan 2015 -0.75; 2022-06-16 -0.25;
    # 2022-09-22 0.50; 2022-12-15 1.00; 2023-03-23 1.50; 2023-06-22 1.75.
    "CHF": attempt("rate_CHF", [("hand table (SNB)", lambda: step([("2015-01-15", -0.75), ("2022-06-16", -0.25), ("2022-09-22", 0.5),
                                                                   ("2022-12-15", 1.0), ("2023-03-23", 1.5), ("2023-06-22", 1.75)], 0.0))]),
}
pd.DataFrame({k: v for k, v in rates.items() if v is not None}).loc[S:E].to_parquet(OUT / "policy_rates.parquet")


# --- CPI YoY (monthly; AUD quarterly)
def us_cpi():
    try:
        idx = fred("CPIAUCNSA")
    except Exception:
        payload = {"seriesid": ["CUUR0000SA0"], "startyear": "2011", "endyear": "2020"}
        parts = []
        for a, b in (("2011", "2020"), ("2014", "2023")):
            payload.update(startyear=a, endyear=b)
            j = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", json=payload, timeout=30).json()
            for x in j["Results"]["series"][0]["data"]:
                if x["period"].startswith("M") and x["period"] != "M13" and x["value"] != "-":
                    parts.append((pd.Timestamp(int(x["year"]), int(x["period"][1:]), 1), float(x["value"])))
        idx = pd.Series(dict(parts)).sort_index()
    return (idx / idx.shift(12) - 1).mul(100).round(1).dropna()


def eur_cpi():
    errs = []
    for ds in ("prc_hicp_manr", "prc_hicp_minr"):
        for geo in ("EA", "EA19", "EA20"):
            try:
                j = md._get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ds}?format=JSON&lang=EN&geo={geo}&sinceTimePeriod=2011-01").json()
                want = {d: (lambda c, l: c in ("CP00", "TOTAL", "TOT", "_T") or str(l).lower().startswith("all-items")) for d in j["id"] if d.startswith("coicop")}
                want["unit"] = lambda c, l: c == "RCH_A"
                s = md._jsonstat_series(j, want)
                if len(s) > 100:
                    return s
                errs.append(f"{ds}/{geo}: {len(s)}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"{ds}/{geo}: {type(e).__name__}")
    raise ValueError("; ".join(errs))


def jpy_cpi_oecd():
    url = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/JPN.M.N.CPI.PA._T.N.GY"
           "?startPeriod=2011-01&format=csvfilewithlabels")
    df = pd.read_csv(io.StringIO(md._get(url).text))
    return pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=pd.to_datetime(df["TIME_PERIOD"])).dropna()


def aud_cpi_q():
    df = pd.read_csv(io.StringIO(md._get("https://data.api.abs.gov.au/rest/data/ABS,CPI/3.10001.10.50.Q?startPeriod=2011-Q1",
                                         headers={"Accept": "application/vnd.sdmx.data+csv;labels=both"}).text), dtype=str)
    tp = next(c for c in df.columns if c.startswith("TIME_PERIOD"))
    ov = next(c for c in df.columns if c.startswith("OBS_VALUE"))
    per = pd.PeriodIndex(df[tp].str[:7].str.replace("-Q", "Q"), freq="Q")
    return pd.Series(pd.to_numeric(df[ov], errors="coerce").values, index=per.to_timestamp(how="end").normalize().to_period("M").to_timestamp()).dropna()


def jpy_cpi_best():
    """Take the candidate that reaches Dec 2023; if none, splice (earliest source first), logged."""
    cands = []
    def bis():
        df = pd.read_csv(io.StringIO(md._get("https://stats.bis.org/api/v1/data/WS_LONG_CPI/M.JP.771?format=csv&startPeriod=2011-01").text))
        tcol = next(c for c in df.columns if c.upper() == "TIME_PERIOD")
        vcol = next(c for c in df.columns if c.upper() == "OBS_VALUE")
        return pd.Series(pd.to_numeric(df[vcol], errors="coerce").values, index=pd.to_datetime(df[tcol])).dropna().round(1)

    for label, fn in (("BIS WS_LONG_CPI M.JP.771", bis), ("FRED CPALTT01JPM659N", lambda: fred("CPALTT01JPM659N")),
                      ("FRED JPNCPIALLMINMEI yoy", lambda: (lambda i: (i / i.shift(12) - 1).mul(100).round(1).dropna())(fred("JPNCPIALLMINMEI"))),
                      ("OECD", jpy_cpi_oecd)):
        try:
            x = fn().sort_index()
            print(f"  JPY candidate {label}: {x.index.min().date()} .. {x.index.max().date()}")
            cands.append((label, x))
        except Exception as e:  # noqa: BLE001
            print(f"  JPY candidate {label} failed: {type(e).__name__}: {str(e)[:100]}")
    full = [c for c in cands if c[1].index.max() >= pd.Timestamp("2023-12-01")]
    if full:
        print("  JPY using", full[0][0])
        return full[0][1]
    out = pd.concat([c[1] for c in cands]).sort_index()
    return out[~out.index.duplicated(keep="first")]


def aud_cpi_rba():
    """RBA G1: year-ended CPI inflation, quarterly (GCPIAGYP)."""
    s = rba("g1", "GCPIAGYP")
    return pd.Series(s.values, index=s.index.to_period("M").to_timestamp())


cpi = {
    "USD": attempt("cpi_USD", [("FRED/BLS CPI-U NSA", us_cpi)]),
    "EUR": attempt("cpi_EUR", [("Eurostat HICP", eur_cpi)]),
    "GBP": attempt("cpi_GBP", [("ONS D7G7", md.gbp_cpi)]),
    "CHF": attempt("cpi_CHF", [("SNB plkopr", md.chf_cpi)]),
    "JPY": attempt("cpi_JPY", [("best of FRED/OECD", jpy_cpi_best)]),
    "AUD": attempt("cpi_AUD_q", [("RBA G1 GCPIAGYP", aud_cpi_rba), ("ABS quarterly", aud_cpi_q)]),
}
pd.DataFrame({k: v for k, v in cpi.items() if v is not None}).loc["2011-01-01":E].to_parquet(OUT / "cpi_yoy.parquet")

# --- VIX
vix = attempt("vix", [("Cboe", md.vix)])
if vix is not None:
    vix.loc[S:E].to_frame("vix").to_parquet(OUT / "vix.parquet")


# --- COT (legacy futures-only, net non-commercial)
def cot_hist(code):
    url = ("https://publicreporting.cftc.gov/resource/6dca-aqww.json"
           f"?cftc_contract_market_code={code}&$where=report_date_as_yyyy_mm_dd%20between%20'2009-01-01T00:00:00'%20and%20'2023-12-31T00:00:00'"
           "&$order=report_date_as_yyyy_mm_dd&$limit=2000")
    rows = md._get(url).json()
    return pd.Series({pd.Timestamp(r["report_date_as_yyyy_mm_dd"][:10]):
                      float(r["noncomm_positions_long_all"]) - float(r["noncomm_positions_short_all"]) for r in rows})


cot = {c: attempt(f"cot_{c}", [("CFTC", lambda c=c: cot_hist(md.COT_CODES[c]))]) for c in md.COT_CODES}
pd.DataFrame({k: v for k, v in cot.items() if v is not None}).to_parquet(OUT / "cot_net.parquet")

(OUT / "coverage.json").write_text(json.dumps(LOG, indent=1))
missing = [k for k, v in LOG.items() if not v.get("source")]
print("MISSING:", missing)
