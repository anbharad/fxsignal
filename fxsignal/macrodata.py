"""Automatic macro inputs from official, free, key-less sources (spec §1–§2).

Every fetch is wrapped: a failure leaves that input MISSING (never 0) and is shown in the app's Macro check.
Each value carries its observation/reference date, the source and a STALE flag.

Staleness (spec §1): daily data are stale if older than the last completed trading day, allowing for each
source's normal publication lag (several central banks publish the previous day's yields around noon).
Monthly data are stale if a newer release should exist. Weekly COT is stale after 11 days.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import requests

from .macro import CurrencyInputs, Obs
from .params import CURRENCIES
from .timeutil import NY

UA = {"User-Agent": "fxsignal/0.2 (personal research; contact via GitHub anbharad/fxsignal)"}
TIMEOUT = 25

# Publication lag in business days relative to the last completed trading day (open decision: spec §1 strict
# reading would block these sources every morning; the spec also says daily yields are usable "next morning").
LAG_BD = {"USD": 1, "EUR": 1, "GBP": 1, "JPY": 1, "CHF": 1, "AUD": 1, "VIX": 0}
COT_CODES = {"EUR": "099741", "GBP": "096742", "JPY": "097741", "CHF": "092741", "AUD": "232741", "USD": "098662"}


def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


@dataclass
class Fetch:
    name: str
    source: str
    ok: bool = False
    error: Optional[str] = None
    series: Optional[pd.Series] = None      # daily: index = date, values = float
    extra: dict = field(default_factory=dict)


def run(name: str, source: str, fn: Callable[[], pd.Series], **extra) -> Fetch:
    f = Fetch(name, source, extra=extra)
    try:
        s = fn()
        if s is None or len(s) == 0:
            raise ValueError("no observations returned")
        attrs = dict(s.attrs)
        f.series, f.ok = s.sort_index(), True
        f.series.attrs.update(attrs)
    except Exception as e:  # noqa: BLE001 — every failure becomes MISSING with its reason
        f.error = f"{type(e).__name__}: {str(e)[:180]}"
    return f


# ------------------------------------------------------------------ daily 2Y yields (%)

def us_2y() -> pd.Series:
    out = []
    for yr in (date.today().year - 1, date.today().year):
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
               f"{yr}/all?type=daily_treasury_yield_curve&field_tdr_date_value={yr}&page&_format=csv")
        df = pd.read_csv(io.StringIO(_get(url).text))
        out.append(pd.Series(df["2 Yr"].values, index=pd.to_datetime(df["Date"], format="%m/%d/%Y")))
    return pd.concat(out).astype(float)


def eur_2y() -> pd.Series:
    start = (pd.Timestamp.today() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    url = ("https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y"
           f"?format=csvdata&startPeriod={start}")
    df = pd.read_csv(io.StringIO(_get(url).text))
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=pd.to_datetime(df["TIME_PERIOD"]))


def gbp_2y() -> pd.Series:
    """BoE nominal spot curve, 2-year point, from the latest-month workbook (+ archive if the month is short)."""
    def parse(xbytes: bytes) -> pd.Series:
        x = pd.read_excel(io.BytesIO(xbytes), sheet_name=None, header=None)
        sheet = next(v for k, v in x.items() if "spot" in k.lower() and "short" not in k.lower())
        hdr = next(i for i in range(min(10, len(sheet))) if str(sheet.iat[i, 0]).strip().lower().startswith("years"))
        cols = [j for j in range(1, sheet.shape[1]) if _num(sheet.iat[hdr, j]) == 2.0]
        if not cols:
            raise ValueError("2-year column not found in BoE spot sheet")
        body = sheet.iloc[hdr + 1:, [0, cols[0]]].dropna()
        body = body[pd.to_datetime(body.iloc[:, 0], errors="coerce").notna()]
        return pd.Series(body.iloc[:, 1].astype(float).values, index=pd.to_datetime(body.iloc[:, 0]))

    def nominal_from_zip(url: str) -> pd.Series:
        z = zipfile.ZipFile(io.BytesIO(_get(url).content))
        names = [n for n in z.namelist() if "nominal" in n.lower() and n.lower().endswith((".xlsx", ".xls"))]
        if not names:
            raise ValueError(f"no nominal workbook in {url.rsplit('/', 1)[-1]}: {z.namelist()[:6]}")
        return pd.concat([parse(z.read(n)) for n in sorted(names)[-2:]])

    base = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/"
    s = nominal_from_zip(base + "latest-yield-curve-data.zip")
    if len(s) < 25:
        try:
            s = pd.concat([nominal_from_zip(base + "glcnominalddata.zip"), s])
        except Exception:
            pass
    return s[~s.index.duplicated(keep="last")]


def jpy_2y() -> pd.Series:
    def parse(text: str) -> pd.Series:
        lines = text.splitlines()
        hdr = next(i for i, l in enumerate(lines) if l.startswith("Date"))
        df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])))
        df = df[pd.to_datetime(df["Date"], format="%Y/%m/%d", errors="coerce").notna()]
        return pd.Series(pd.to_numeric(df["2Y"], errors="coerce").values,
                         index=pd.to_datetime(df["Date"], format="%Y/%m/%d")).dropna()
    base = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/"
    cur = parse(_get(base + "jgbcme.csv").content.decode("shift_jis", errors="replace"))
    if len(cur) < 25:
        hist = parse(_get(base + "historical/jgbcme_all.csv").content.decode("shift_jis", errors="replace"))
        cur = pd.concat([hist.iloc[-60:], cur])
    return cur[~cur.index.duplicated(keep="last")]


def chf_2y() -> pd.Series:
    text = _get("https://data.snb.ch/api/cube/rendoblid/data/csv/en").text
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.replace('"', "").startswith("Date;"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";")
    dims = [c for c in df.columns if c not in ("Date", "Value")]
    key = dims[-1] if dims else None
    mask = df[key].astype(str).str.fullmatch(r"(2J|2Y|J2|2|02J|2y)") if key else pd.Series(True, index=df.index)
    sel = df[mask]
    if sel.empty:
        raise ValueError(f"2-year code not found; codes seen: {sorted(df[key].astype(str).unique())[:15]}")
    return pd.Series(pd.to_numeric(sel["Value"], errors="coerce").values, index=pd.to_datetime(sel["Date"])).dropna()


def aud_2y() -> pd.Series:
    raw = _get("https://www.rba.gov.au/statistics/tables/csv/f2-data.csv").content.decode("latin-1")
    rows = list(csv_rows(raw))
    sid = next(r for r in rows if r and r[0].strip().lower() == "series id")
    col = sid.index("FCMYGBAG2")
    data = [(r[0], r[col]) for r in rows if r and _date_ok(r[0]) and len(r) > col and r[col].strip()]
    return pd.Series([float(v) for _, v in data], index=pd.to_datetime([d for d, _ in data], format="%d-%b-%Y"))


def vix() -> pd.Series:
    df = pd.read_csv(io.StringIO(_get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv").text))
    return pd.Series(df["CLOSE"].astype(float).values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"))


Y2_FETCHERS = {"USD": ("US Treasury par curve", us_2y), "EUR": ("ECB AAA spot curve", eur_2y),
               "GBP": ("BoE nominal spot curve", gbp_2y), "JPY": ("Japan MoF JGB", jpy_2y),
               "CHF": ("SNB Confederation bonds", chf_2y), "AUD": ("RBA F2", aud_2y)}


# ------------------------------------------------------------------ monthly CPI YoY (%), index = month start

def us_cpi() -> pd.Series:
    """CPI-U NSA YoY. Months BLS could not publish (e.g. Oct 2025, shutdown) are '-' and are skipped; a YoY is
    only formed when both the month and the same month a year earlier exist (no imputation). The series carries
    attrs['latest_release'] = latest published index month, so staleness follows the release, not the gap."""
    j = _get("https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0").json()
    d = j["Results"]["series"][0]["data"]
    idx = {}
    for x in d:
        if x["period"].startswith("M") and x["period"] != "M13":
            try:
                idx[pd.Timestamp(int(x["year"]), int(x["period"][1:]), 1)] = float(x["value"])
            except ValueError:
                continue
    idx = pd.Series(idx).sort_index()
    yoy = {}
    for t, v in idx.items():
        base = t - pd.DateOffset(years=1)
        if base in idx.index:
            yoy[t] = round((v / idx[base] - 1) * 100, 1)
    out = pd.Series(yoy).sort_index()
    out.attrs["latest_release"] = idx.index[-1]
    return out


def _jsonstat_series(j: dict, want: dict) -> pd.Series:
    """Decode a Eurostat JSON-stat 2.0 response; `want` maps dimension id -> predicate on (code, label)."""
    ids, sizes = j["id"], j["size"]
    cats = {d: j["dimension"][d]["category"] for d in ids}
    pos = {}
    for d in ids:
        index = cats[d]["index"]
        index = index if isinstance(index, dict) else {c: i for i, c in enumerate(index)}
        labels = cats[d].get("label", {})
        pos[d] = {i: (c, labels.get(c, c)) for c, i in index.items()}
    stride = [int(np.prod(sizes[k + 1:])) for k in range(len(ids))]
    out = {}
    for flat, v in j["value"].items():
        flat = int(flat)
        coords = {d: pos[d][(flat // stride[k]) % sizes[k]] for k, d in enumerate(ids)}
        if all(fn(*coords[d]) for d, fn in want.items() if d in coords):
            out[pd.Period(coords["time"][0], "M").to_timestamp()] = float(v)
    return pd.Series(out).sort_index()


def eur_cpi() -> pd.Series:
    """Euro-area HICP annual rate. Since Jan 2026 Eurostat publishes ECOICOP v2 datasets (old prc_hicp_manr frozen)."""
    def all_items(code, label):
        l = str(label).lower()
        return code in ("CP00", "TOTAL", "TOT", "_T") or l.startswith("all-items") or "all items" in l
    errors = []
    for ds in ("prc_hicp_minr", "prc_hicp_manr"):
        for geo in ("EA", "EA20", "EA21"):
            try:
                url = (f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ds}"
                       f"?format=JSON&lang=EN&geo={geo}&lastTimePeriod=4")
                j = _get(url).json()
                want = {d: all_items for d in j["id"] if d.startswith("coicop")}
                want["unit"] = lambda c, l: c == "RCH_A" or str(l).lower().startswith("annual rate")
                s = _jsonstat_series(j, want)
                if len(s) >= 2 and s.index[-1] >= pd.Timestamp("2026-01-01"):
                    s.attrs["dataset"] = f"{ds}/{geo}"
                    return s
                errors.append(f"{ds}/{geo}: latest {s.index[-1].date() if len(s) else 'none'}")
            except Exception as e:
                errors.append(f"{ds}/{geo}: {type(e).__name__}")
    raise ValueError("; ".join(errors)[:180])


def gbp_cpi() -> pd.Series:
    j = _get("https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7g7/mm23/data").json()
    return pd.Series({pd.Timestamp(pd.to_datetime(m["date"], format="%Y %b")): float(m["value"])
                      for m in j["months"]}).sort_index()


def chf_cpi() -> pd.Series:
    text = _get("https://data.snb.ch/api/cube/plkopr/data/csv/en").text
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.replace('"', "").startswith("Date;"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";")
    dims = [c for c in df.columns if c not in ("Date", "Value")]
    # keep the all-items, change-from-previous-year series; report the codes seen if that fails
    cand = df
    for d in dims:
        vals = cand[d].astype(str)
        for want in ("VVP", "LIK", "TOT", "G0", "1"):
            if (vals == want).any():
                cand = cand[vals == want]
                break
    if cand["Date"].nunique() != len(cand):
        raise ValueError("could not isolate headline YoY; codes seen: " +
                         "; ".join(f"{d}={sorted(df[d].astype(str).unique())[:8]}" for d in dims))
    return pd.Series(pd.to_numeric(cand["Value"], errors="coerce").values,
                     index=pd.to_datetime(cand["Date"])).dropna()


def aud_cpi() -> pd.Series:
    url = "https://data.api.abs.gov.au/rest/data/ABS,CPI,2.0.0/all?lastNObservations=4"
    df = pd.read_csv(io.StringIO(_get(url, headers={"Accept": "application/vnd.sdmx.data+csv;labels=both"}).text))
    txt = df.astype(str)
    m = (txt.apply(lambda c: c.str.contains("Percentage change from corresponding month of previous year", case=False)).any(axis=1)
         & txt.apply(lambda c: c.str.contains("All groups CPI", case=False)).any(axis=1)
         & txt.apply(lambda c: c.str.contains("Weighted average of eight capital cities", case=False)).any(axis=1))
    sel = df[m]
    if "TSEST" in "".join(df.columns):
        tcol = next(c for c in df.columns if c.startswith("TSEST"))
        orig = sel[sel[tcol].astype(str).str.contains("Original", case=False)]
        sel = orig if len(orig) else sel
    if sel.empty:
        raise ValueError("headline YoY series not found in ABS CPI 2.0.0")
    tp = next(c for c in df.columns if c.startswith("TIME_PERIOD"))
    return pd.Series(sel["OBS_VALUE"].astype(float).values, index=pd.to_datetime(sel[tp])).sort_index()


CPI_FETCHERS = {"USD": ("BLS CPI-U", us_cpi), "EUR": ("Eurostat HICP", eur_cpi), "GBP": ("ONS D7G7", gbp_cpi),
                "CHF": ("SNB/FSO CPI", chf_cpi), "AUD": ("ABS monthly CPI", aud_cpi)}
# JPY: Japan's CPI needs an e-Stat app id (statsDataId changed with the 2025 rebase) -> manual until added.


# ------------------------------------------------------------------ weekly COT

def cot(ccy: str) -> pd.Series:
    url = ("https://publicreporting.cftc.gov/resource/6dca-aqww.json"
           f"?cftc_contract_market_code={COT_CODES[ccy]}&$order=report_date_as_yyyy_mm_dd%20DESC&$limit=170")
    rows = _get(url).json()
    s = pd.Series({pd.Timestamp(r["report_date_as_yyyy_mm_dd"][:10]):
                   float(r["noncomm_positions_long_all"]) - float(r["noncomm_positions_short_all"]) for r in rows})
    return s.sort_index()


def percentile_midrank(s: pd.Series, n: int = 156) -> float:
    w = s.iloc[-n:]
    x = w.iloc[-1]
    return float(100 * ((w < x).sum() + 0.5 * ((w == x).sum() - 1) + 0.5) / len(w))


# ------------------------------------------------------------------ helpers

def csv_rows(text: str):
    import csv
    return csv.reader(io.StringIO(text))


def _date_ok(s: str) -> bool:
    try:
        pd.to_datetime(s, format="%d-%b-%Y")
        return True
    except Exception:
        return False


def _num(x):
    try:
        return float(x)
    except Exception:
        return None


def last_trading_day(now: pd.Timestamp) -> pd.Timestamp:
    """Date of the most recent completed NY 17:00 close (the trading day it closes)."""
    ny = now.tz_convert(NY)
    d = ny.normalize()
    if ny.hour < 17:
        d -= pd.Timedelta(days=1)
    while d.dayofweek >= 5:
        d -= pd.Timedelta(days=1)
    return pd.Timestamp(d.date())


def daily_stale(obs: pd.Timestamp, now: pd.Timestamp, lag_bd: int) -> bool:
    need = last_trading_day(now) - pd.offsets.BDay(lag_bd)
    return pd.Timestamp(obs.date()) < pd.Timestamp(need.date())


def monthly_stale(ref: pd.Timestamp, now: pd.Timestamp, months: int = 2) -> bool:
    """Stale when the reference month is more than `months` months behind (a newer release should exist)."""
    cur = pd.Period(now.tz_convert("Europe/Berlin").date(), "M")
    return pd.Period(ref, "M") < cur - months


# ------------------------------------------------------------------ manual inputs (PMI, CB decisions, overrides)

def load_manual(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def load_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["currency", "meeting_date", "decision"])
    df = pd.read_csv(path, comment="#")
    df["meeting_date"] = pd.to_datetime(df["meeting_date"])
    return df


# ------------------------------------------------------------------ build

@dataclass
class MacroBuild:
    currencies: dict
    y2_change_5d_bp: dict
    vix_close: Optional[float]
    vix_5d_change: Optional[float]
    audit: list
    fetches: list


def build(now: pd.Timestamp, data_dir: Path) -> MacroBuild:
    audit, fetches = [], []
    manual = load_manual(data_dir / "manual.json")
    decisions = load_decisions(data_dir / "cb_decisions.csv")
    cur: dict[str, CurrencyInputs] = {}
    y5: dict[str, Optional[float]] = {}

    def row(ccy, factor, value, ref, status, source, note=""):
        audit.append({"ccy": ccy, "factor": factor, "value": value, "ref": ref, "status": status,
                      "source": source, "note": note})

    for c in CURRENCIES:
        x = CurrencyInputs()
        # F-CB: latest decision from cb_decisions.csv (maintained per meeting), hold-bias manual (default 0)
        dc = decisions[(decisions["currency"] == c) & (decisions["meeting_date"] <= now.tz_localize(None))]
        if len(dc):
            last = dc.sort_values("meeting_date").iloc[-1]
            x.cb_decision = str(last["decision"]).strip().lower()
            x.cb_hold_bias = int((manual.get("hold_bias") or {}).get(c, 0) or 0)
            row(c, "F-CB", f"{x.cb_decision} (bias {x.cb_hold_bias:+d})", str(last["meeting_date"].date()), "A",
                "cb_decisions.csv", "hold-bias not reviewed" if x.cb_decision == "hold" and c not in (manual.get("hold_bias") or {}) else "")
        else:
            row(c, "F-CB", None, None, "MISSING", "cb_decisions.csv")
        # F-2Y
        src, fn = Y2_FETCHERS[c]
        f = run(f"2Y {c}", src, fn)
        fetches.append(f)
        if f.ok and len(f.series) >= 21:
            s = f.series.dropna()
            stale = daily_stale(s.index[-1], now, LAG_BD[c])
            ch20 = round((s.iloc[-1] - s.iloc[-21]) * 100, 1)
            ch5 = round((s.iloc[-1] - s.iloc[-6]) * 100, 1)
            x.y2_change_20d_bp = Obs(ch20, "A", stale, str(s.index[-1].date()), src)
            y5[c] = None if stale else ch5
            row(c, "F-2Y", f"{s.iloc[-1]:.3f}% · 20D {ch20:+.1f}bp · 5D {ch5:+.1f}bp", str(s.index[-1].date()),
                "STALE" if stale else "A", src)
        else:
            y5[c] = None
            row(c, "F-2Y", None, None, "MISSING", src, f.error or "fewer than 21 observations")
        # F-INF
        mo = (manual.get("cpi") or {}).get(c)
        if c in CPI_FETCHERS:
            src, fn = CPI_FETCHERS[c]
            f = run(f"CPI {c}", src, fn)
            fetches.append(f)
            if f.ok and len(f.series) >= 2:
                s = f.series
                rel = s.attrs.get("latest_release", s.index[-1])
                stale = monthly_stale(rel, now)
                x.cpi_latest = Obs(float(s.iloc[-1]), "A", stale, str(s.index[-1].date())[:7], src)
                x.cpi_prior = Obs(float(s.iloc[-2]), "A", stale, str(s.index[-2].date())[:7], src)
                gap = "" if rel == s.index[-1] else f"latest release {str(rel.date())[:7]} has no YoY (base month unpublished)"
                row(c, "F-INF", f"{s.iloc[-1]:.1f}% (prior {s.iloc[-2]:.1f}%)", str(s.index[-1].date())[:7],
                    "STALE" if stale else "A", src + (f" {s.attrs['dataset']}" if "dataset" in s.attrs else ""), gap)
            else:
                row(c, "F-INF", None, None, "MISSING", src, f.error)
        elif mo:
            ref = pd.Timestamp(mo["ref"] + "-01")
            stale = monthly_stale(ref, now)
            x.cpi_latest = Obs(float(mo["latest"]), "A", stale, mo["ref"], "manual")
            x.cpi_prior = Obs(float(mo["prior"]), "A", stale, mo["ref"], "manual")
            row(c, "F-INF", f"{mo['latest']}% (prior {mo['prior']}%)", mo["ref"], "STALE" if stale else "A", "manual.json")
        else:
            row(c, "F-INF", None, None, "MISSING", "manual.json", "enter CPI in data/manual.json")
        # F-GRO (manual PMI)
        pm = (manual.get("pmi") or {}).get(c)
        if pm and pm.get("value") is not None:
            ref = pd.Timestamp(pm["ref"] + "-01")
            stale = monthly_stale(ref, now)
            x.pmi = Obs(float(pm["value"]), "A", stale, pm["ref"], pm.get("source", "manual"))
            row(c, "F-GRO", pm["value"], pm["ref"], "STALE" if stale else "A", pm.get("source", "manual.json"))
        else:
            row(c, "F-GRO", None, None, "MISSING", "manual.json", "enter PMI in data/manual.json")
        # F-POS
        f = run(f"COT {c}", "CFTC legacy futures-only", lambda c=c: cot(c), code=COT_CODES[c])
        fetches.append(f)
        if f.ok and len(f.series) >= 52:
            s = f.series
            pct = round(percentile_midrank(s), 1)
            avail = s.index[-1] + pd.Timedelta(days=3, hours=21, minutes=30)  # Fri 15:30 ET ≈ 21:30 Berlin
            stale = (now.tz_localize(None) - avail) > pd.Timedelta(days=8)
            x.cot_pct = Obs(pct, "A", stale, str(s.index[-1].date()), "CFTC")
            row(c, "F-POS", f"net {s.iloc[-1]:,.0f} · pct {pct}", str(s.index[-1].date()), "STALE" if stale else "A",
                f"CFTC {COT_CODES[c]}", f"{min(len(s), 156)} weeks")
        else:
            row(c, "F-POS", None, None, "MISSING", f"CFTC {COT_CODES[c]}", f.error or "fewer than 52 weeks")
        cur[c] = x

    # F-RSK
    f = run("VIX", "Cboe VIX history", vix)
    fetches.append(f)
    vclose = vchg = None
    if f.ok and len(f.series) >= 6:
        s = f.series
        stale = daily_stale(s.index[-1], now, LAG_BD["VIX"])
        if not stale:
            vclose, vchg = float(s.iloc[-1]), round(float(s.iloc[-1] - s.iloc[-6]), 2)
        row("ALL", "F-RSK", f"VIX {s.iloc[-1]:.2f} · 5D {s.iloc[-1] - s.iloc[-6]:+.2f}", str(s.index[-1].date()),
            "STALE" if stale else "A", "Cboe")
    else:
        row("ALL", "F-RSK", None, None, "MISSING", "Cboe", f.error)
    return MacroBuild(cur, y5, vclose, vchg, audit, fetches)
