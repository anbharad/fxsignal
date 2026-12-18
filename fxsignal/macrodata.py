"""Automatic macro inputs from official, free, key-less sources (spec §1–§2).

Every fetch is wrapped: a failure leaves that input MISSING (never 0) and is shown in the app's Macro check.
Each value carries its observation/reference date, the source and a STALE flag.

Staleness (spec §1): daily data are stale if older than the last completed trading day, allowing for each
source's normal publication lag (several central banks publish the previous day's yields around noon).
Monthly data are stale if a newer release should exist. Weekly COT is stale after 11 days.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import holidays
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
LAG_BD = {"USD": 1, "EUR": 1, "GBP": 1, "JPY": 1, "CHF": 1, "AUD": 2, "VIX": 0}
# AUD: RBA F2 observed with a 2-business-day lag (publication 04-Dec-2026, last obs 02-Dec-2026).
BLS_KEY: Optional[str] = None     # optional free BLS v2 registration key (Streamlit secrets [bls] key)
COT_CODES = {"EUR": "099741", "GBP": "096742", "JPY": "097741", "CHF": "092741", "AUD": "232741", "USD": "098662"}


# Source business calendars: a source does not publish on its own holidays (Treasury follows the US federal /
# bond-market calendar, ECB the TARGET calendar, VIX the NYSE calendar).
_CAL = {"USD": lambda y: holidays.US(years=y), "EUR": lambda y: holidays.financial_holidays("XECB", years=y),
        "GBP": lambda y: holidays.UK(subdiv="ENG", years=y), "JPY": lambda y: holidays.JP(years=y, language="en_US"),
        "CHF": lambda y: holidays.CH(subdiv="ZH", years=y), "AUD": lambda y: holidays.AU(subdiv="NSW", years=y),
        "VIX": lambda y: holidays.financial_holidays("NYSE", years=y)}

# Status taxonomy (data quality, kept separate from macro scores and signals).
USABLE = {"FRESH", "DELAYED", "KNOWN_GAP"}          # scored
BLOCKING = {"STALE", "MISSING", "SOURCE_ERROR", "SCHEMA_CHANGED", "INVALID"}   # currency -> DATA BLOCKED


class ValidationError(ValueError):
    """Data arrived but fails a semantic check (units, range, dates). Blocks scoring."""


_TRACE: Optional[list] = None     # provenance of every HTTP response inside the current run()
_CAPTURE: Optional[list] = None   # raw-response capture for the diagnostics zip (every attempt, any status)

HTTP_HINT = {401: "authentication required", 403: "access denied (blocked or different access method needed)",
             404: "not found (endpoint moved?)", 410: "gone (endpoint retired)", 429: "rate limited"}


class RateLimited(requests.RequestException):
    """The source answered but refused the request (quota / threshold)."""


class UnexpectedContent(requests.RequestException):
    """HTTP 200 but an HTML page instead of data (block page, login wall or moved page)."""


def _redact(url: str) -> str:
    return re.sub(r"(?i)((?:registration)?key|api_key|token)=[^&]+", r"\1=REDACTED", url)


def _capture(url: str, r: Optional[requests.Response] = None, err: Optional[Exception] = None) -> None:
    if _CAPTURE is None:
        return
    body = r.content if r is not None else b""
    _CAPTURE.append({"url": _redact(url), "final_url": _redact(str(getattr(r, "url", "") or "")) or None, "http": getattr(r, "status_code", None),
                     "content_type": (r.headers.get("content-type") if r is not None and hasattr(r, "headers") else None),
                     "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "content": body,
                     "error": f"{type(err).__name__}: {err}" if err else None,
                     "retrieved": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})


def _get(url: str, **kw) -> requests.Response:
    """GET with bounded retries (exponential backoff) on 5xx / 429 / connection errors, categorised errors,
    and a guard against HTML pages served in place of data."""
    headers = {**UA, **kw.pop("headers", {})}
    last: Exception = RuntimeError("no attempt")
    for attempt in range(3):
        wait = 1.5 * 2 ** attempt
        try:
            r = requests.get(url, headers=headers, timeout=TIMEOUT, **kw)
        except requests.Timeout as e:
            last = requests.Timeout(f"timeout after {TIMEOUT}s (tries {attempt + 1})")
            _capture(url, err=e)
            time.sleep(wait)
            continue
        except requests.ConnectionError as e:
            last = requests.ConnectionError(f"connection/DNS failure (tries {attempt + 1}): {str(e)[:80]}")
            _capture(url, err=e)
            time.sleep(wait)
            continue
        _capture(url, r)
        code = r.status_code
        if code >= 500 or code == 429:
            last = requests.HTTPError(f"HTTP {code} {HTTP_HINT.get(code, 'server error')} (tries {attempt + 1})", response=r)
            ra = getattr(r, "headers", {}).get("Retry-After", "") if hasattr(r, "headers") else ""
            time.sleep(min(float(ra), 10.0) if str(ra).isdigit() else wait)
            continue
        if code >= 400:
            raise requests.HTTPError(f"HTTP {code} {HTTP_HINT.get(code, '')}".strip(), response=r)
        head = r.content[:300].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html")):
            raise UnexpectedContent("HTML page instead of data (blocked, login wall or moved)")
        if _TRACE is not None:
            _TRACE.append({"url": _redact(url), "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest()[:12]})
        return r
    raise last


@dataclass
class Fetch:
    name: str
    source: str
    ok: bool = False
    status: str = "MISSING"                 # MISSING / SOURCE_ERROR / SCHEMA_CHANGED / INVALID until it succeeds
    error: Optional[str] = None
    series: Optional[pd.Series] = None      # index = observation date, values = float
    notes: list = field(default_factory=list)
    fetched_at: Optional[str] = None
    trace: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


# Plausible ranges per input kind. A breach means wrong unit / maturity / series, not a market move.
LIMITS = {"y2": (-3.0, 25.0), "cpi": (-10.0, 40.0), "vix": (5.0, 150.0), "cot": (-5e6, 5e6)}
MAX_DAILY_JUMP_PP = {"y2": 1.0}         # >100bp in one day on a 2Y yield -> almost surely a units/series mix-up


def validate(s: pd.Series, kind: Optional[str], now: Optional[pd.Timestamp] = None) -> tuple[pd.Series, list]:
    """Clean and check a fetched series. Drops duplicates, NaNs and future-dated rows (noted); raises
    ValidationError when recent values break the plausible range or jump implausibly."""
    notes = []
    attrs = dict(s.attrs)
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    n_dup = int(s.index.duplicated(keep="last").sum())
    if n_dup:
        s = s[~s.index.duplicated(keep="last")]
        notes.append(f"{n_dup} duplicate dates dropped")
    s = s.dropna()
    if now is not None:
        lim = now.tz_convert("UTC").tz_localize(None).normalize() + pd.Timedelta(days=1)
        fut = s.index > lim
        if fut.any():
            notes.append(f"{int(fut.sum())} future-dated rows dropped")
            s = s[~fut]
    if kind in LIMITS and len(s):
        lo, hi = LIMITS[kind]
        recent = s.iloc[-25:]
        bad = recent[(recent < lo) | (recent > hi)]
        if len(bad):
            raise ValidationError(f"{len(bad)} recent values outside [{lo}, {hi}] (e.g. {bad.iloc[-1]} on "
                                  f"{bad.index[-1].date()}) — wrong unit/series?")
        if kind in MAX_DAILY_JUMP_PP and len(recent) > 1:
            jump = recent.diff().abs().max()
            if jump > MAX_DAILY_JUMP_PP[kind]:
                raise ValidationError(f"one-day move of {jump:.2f}pp in the last 25 obs — wrong unit/maturity?")
    s.attrs.update(attrs)
    return s, notes


def classify(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return "INVALID"
    if isinstance(e, (requests.RequestException, ConnectionError, TimeoutError, OSError)):
        return "SOURCE_ERROR"
    return "SCHEMA_CHANGED"     # it downloaded but the parser could not find what it expects


# ------------------------------------------------------------------ backup copy (GitHub-fetched values)
# Some official sources refuse Streamlit's shared servers (e.g. BLS rate limits by IP). A GitHub Action
# (tools/macro_cache.py) fetches every source and commits data/macro_cache.json; when a live fetch fails, run() falls
# back to that copy if it is recent enough. Freshness rules still apply to the copied series afterwards.
CACHE: dict = {}
USE_CACHE = True
CACHE_MAX_AGE = pd.Timedelta(hours=36)
CACHE_KEEP = {"y2": 40, "cpi": 36, "cot": 170, "vix": 15}


def load_cache(path: Path) -> dict:
    global CACHE
    try:
        CACHE = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    except Exception:  # noqa: BLE001 — a broken backup file must never break the live build
        CACHE = {}
    return CACHE


def cache_entry(f: "Fetch", kind: Optional[str]) -> dict:
    s = f.series.iloc[-CACHE_KEEP.get(kind or "", 60):]
    return {"kind": kind, "source": f.source, "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "index": [str(i.date()) for i in s.index], "values": [float(v) for v in s.values],
            "attrs": {k: str(v) for k, v in s.attrs.items()}}


def _from_cache(name: str, kind: Optional[str], now: Optional[pd.Timestamp]) -> Optional[tuple[pd.Series, str]]:
    e = CACHE.get(name) if USE_CACHE else None
    if not e:
        return None
    t = pd.Timestamp(e["fetched_utc"])
    if (pd.Timestamp.now(tz="UTC") if now is None else now) - t > CACHE_MAX_AGE:
        return None
    s = pd.Series(e["values"], index=pd.to_datetime(e["index"]), dtype=float)
    for k, v in (e.get("attrs") or {}).items():
        s.attrs[k] = pd.Timestamp(v) if k == "latest_release" else v
    return s, t.strftime("%d %b %H:%M UTC")


def run(name: str, source: str, fn: Callable[[], pd.Series], kind: Optional[str] = None,
        now: Optional[pd.Timestamp] = None, **extra) -> Fetch:
    global _TRACE
    f = Fetch(name, source, extra=extra)
    _TRACE = []
    try:
        s = fn()
        if s is None or len(s) == 0:
            raise ValidationError("no observations returned")
        s, notes = validate(s, kind, now)
        if len(s) == 0:
            raise ValidationError("no valid observations after cleaning")
        f.series, f.notes, f.ok, f.status = s, notes, True, "FRESH"
    except Exception as e:  # noqa: BLE001 — every failure becomes a blocking status with its reason
        f.status = classify(e)
        f.error = f"{type(e).__name__}: {str(e)[:320]}"
        bk = _from_cache(name, kind, now)
        if bk is not None:
            try:
                s, notes = validate(bk[0], kind, now)
                f.series, f.ok = s, True
                f.notes = [f"BACKUP: live fetch failed ({f.status}), using the GitHub copy fetched {bk[1]}"] + notes
                f.extra["backup"] = bk[1]
                f.status = "FRESH"
            except Exception:  # noqa: BLE001 — unusable backup: keep the original failure
                pass
    finally:
        f.trace, _TRACE = _TRACE or [], None
        f.fetched_at = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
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


def _snb_csv(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.replace('"', "").startswith("Date;"))
    return pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", dtype=str)


def chf_2y() -> pd.Series:
    """Spot rate on Swiss Confederation bonds, 2 years. Since Aug 2025 the SNB publishes the new-methodology
    (Nelson-Siegel-Svensson) curve in cube rendeiduebd; the old cube rendoblid stopped at 2025-07-31."""
    start = (pd.Timestamp.today() - pd.Timedelta(days=150)).strftime("%Y-%m-%d")
    df = _snb_csv(_get(f"https://data.snb.ch/api/cube/rendeiduebd/data/csv/en?dimSel=D0(CHF),D1(2J)&fromDate={start}").text)
    for col, want in (("D0", "CHF"), ("D1", "2J")):
        if col in df.columns:
            df = df[df[col].astype(str).str.strip() == want]
    if df.empty or df["Date"].duplicated().any():
        raise ValueError(f"CHF/2J series not isolated in rendeiduebd; columns {list(df.columns)}")
    return pd.Series(pd.to_numeric(df["Value"], errors="coerce").values, index=pd.to_datetime(df["Date"])).dropna()


def aud_2y() -> pd.Series:
    """RBA F2 daily. The daily table's IDs differ from the monthly F2.1 (FCMYGBAG2) — usually FCMYGBAG2D — so the
    column is found by ID pattern, then by title; on failure the IDs seen are reported."""
    raw = _get("https://www.rba.gov.au/statistics/tables/csv/f2-data.csv").content.decode("latin-1")
    rows = list(csv_rows(raw))
    sid = [x.strip() for x in next(r for r in rows if r and r[0].strip().lower() == "series id")]
    title = next((r for r in rows if r and r[0].strip().lower() == "title"), [])
    cols = [j for j, x in enumerate(sid) if re.fullmatch(r"FCMYGBAG2D?", x)]
    if not cols:
        cols = [j for j, t in enumerate(title) if re.search(r"\b2[ -]?(year|yr)", t, re.I) and "index" not in t.lower()
                and re.search(r"australian government|commonwealth", t, re.I)]
    if not cols:
        raise ValueError(f"2-year column not found; IDs seen: {[x for x in sid[1:] if x][:12]}")
    col = cols[0]
    data = [(d, r[col]) for r in rows if r and (d := _parse_date(r[0])) is not None and len(r) > col and r[col].strip()]
    return pd.Series([float(v) for _, v in data], index=pd.DatetimeIndex([d for d, _ in data]))


def vix() -> pd.Series:
    df = pd.read_csv(io.StringIO(_get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv").text))
    return pd.Series(df["CLOSE"].astype(float).values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"))


Y2_FETCHERS = {"USD": ("US Treasury par curve", us_2y), "EUR": ("ECB AAA spot curve", eur_2y),
               "GBP": ("BoE nominal spot curve", gbp_2y), "JPY": ("Japan MoF JGB", jpy_2y),
               "CHF": ("SNB Confederation bonds", chf_2y), "AUD": ("RBA F2", aud_2y)}


# ------------------------------------------------------------------ monthly CPI YoY (%), index = month start

def _yoy_from_index(idx: pd.Series) -> pd.Series:
    """YoY % from a monthly index; only where the same month a year earlier exists (no imputation).
    attrs['latest_release'] = latest published index month, so staleness follows the release, not the gap."""
    idx = idx.dropna().sort_index()
    yoy = {}
    for t, v in idx.items():
        base = t - pd.DateOffset(years=1)
        if base in idx.index:
            yoy[t] = round((v / idx[base] - 1) * 100, 1)
    out = pd.Series(yoy, dtype=float).sort_index()
    out.attrs["latest_release"] = idx.index[-1]
    return out


def us_cpi_bls() -> pd.Series:
    """CPI-U NSA all items (CUUR0000SA0). Months BLS could not publish (Oct 2025, shutdown) are '-' and skipped.
    Keyless v1 allows ~25 requests/day per IP — Streamlit Cloud shares IPs, so a v2 key is used when configured."""
    url = (f"https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?registrationkey={BLS_KEY}" if BLS_KEY
           else "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0")
    j = _get(url).json()
    if j.get("status") != "REQUEST_SUCCEEDED":
        msg = " ".join(j.get("message") or [])[:120]
        raise RateLimited(f"BLS {j.get('status')}: {msg}")
    idx = {}
    for x in j["Results"]["series"][0]["data"]:
        if x["period"].startswith("M") and x["period"] != "M13":
            try:
                idx[pd.Timestamp(int(x["year"]), int(x["period"][1:]), 1)] = float(x["value"])
            except ValueError:
                continue
    return _yoy_from_index(pd.Series(idx, dtype=float))


def us_cpi_fred() -> pd.Series:
    """Same series (CPI-U NSA all items, BLS) mirrored by the St. Louis Fed as CPIAUCNSA; keyless CSV.
    Missing months come as '.' or empty and are skipped. NOTE (5 Dec 2026 diagnostics): from Streamlit Cloud this
    URL returned HTTP 404 with an HTML error page, so this fallback is NOT live-verified; primary = BLS v2 key."""
    df = pd.read_csv(io.StringIO(_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNSA").text),
                     dtype=str)
    dcol = next(c for c in df.columns if c.lower() in ("observation_date", "date"))
    vcol = next(c for c in df.columns if c.upper() == "CPIAUCNSA")
    idx = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values, index=pd.to_datetime(df[dcol]))
    return _yoy_from_index(idx.loc["2023-01-01":])


def us_cpi() -> pd.Series:
    """BLS first; if BLS refuses or fails, the identical series via FRED (equivalence: same BLS index, NSA,
    all items, monthly) — labelled in the source column, never silent."""
    try:
        s = us_cpi_bls()
        s.attrs["dataset"] = "(BLS API)"
        return s
    except Exception as e:  # noqa: BLE001
        first = f"{type(e).__name__}: {str(e)[:90]}"
    s = us_cpi_fred()
    s.attrs["dataset"] = f"via FRED CPIAUCNSA (BLS failed: {first})"
    return s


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


def _code(v) -> str:
    return str(v).split(":", 1)[0].strip()


def aud_cpi() -> pd.Series:
    """ABS monthly CPI (complete monthly CPI since Nov 2025), All groups, weighted average of eight capital
    cities, original, % change from corresponding period of previous year. Key MEASURE.INDEX.TSEST.REGION.FREQ
    = 3.10001.10.50.M. Falls back to a filtered wildcard query; on failure reports the dimension values seen."""
    hdr = {"Accept": "application/vnd.sdmx.data+csv;labels=both"}
    start = (pd.Timestamp.today() - pd.DateOffset(months=18)).strftime("%Y-%m")
    errors = []

    def to_series(df: pd.DataFrame) -> pd.Series:
        tp = next(c for c in df.columns if c.startswith("TIME_PERIOD"))
        ov = next(c for c in df.columns if c.startswith("OBS_VALUE"))
        return pd.Series(pd.to_numeric(df[ov], errors="coerce").values,
                         index=pd.to_datetime(df[tp].astype(str).str[:7])).dropna().sort_index()

    for flow in ("CPI", "CPI_M"):
        url = f"https://data.api.abs.gov.au/rest/data/ABS,{flow}/3.10001.10.50.M?startPeriod={start}"
        try:
            df = pd.read_csv(io.StringIO(_get(url, headers=hdr).text), dtype=str)
            s = to_series(df)
            if len(s) >= 2:
                s.attrs["dataset"] = f"{flow} 3.10001.10.50.M"
                return s
            errors.append(f"{flow}: {len(s)} obs")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{flow}: {type(e).__name__} {str(e)[:60]}")

    url = f"https://data.api.abs.gov.au/rest/data/ABS,CPI/all?startPeriod={start}"
    df = pd.read_csv(io.StringIO(_get(url, headers=hdr).text), dtype=str)
    col = {k: next((c for c in df.columns if c.startswith(k)), None) for k in ("MEASURE", "INDEX", "TSEST", "REGION", "FREQ")}

    def has(k, codes, words):
        if col[k] is None:
            return pd.Series(True, index=df.index)
        v = df[col[k]].astype(str)
        return v.map(_code).isin(codes) | v.str.contains("|".join(words), case=False, regex=True)
    m = (has("MEASURE", {"3"}, ["corresponding", "from previous year"]) & has("INDEX", {"10001"}, ["all groups cpi$", "^all groups cpi"])
         & has("TSEST", {"10"}, ["original"]) & has("REGION", {"50"}, ["eight capital", "^australia$"]) & has("FREQ", {"M"}, ["monthly"]))
    sel = df[m]
    if sel.empty or sel[next(c for c in df.columns if c.startswith("TIME_PERIOD"))].duplicated().any():
        seen = "; ".join(f"{k}={sorted(df[c].astype(str).unique())[:5]}" for k, c in col.items() if c)
        raise ValueError(f"headline YoY not isolated ({' | '.join(errors)}); seen: {seen}"[:400])
    s = to_series(sel)
    s.attrs["dataset"] = "CPI wildcard"
    return s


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


def _parse_date(s: str) -> Optional[pd.Timestamp]:
    s = str(s).strip()
    for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%b-%y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except Exception:
            continue
    return None


def _date_ok(s: str) -> bool:
    return _parse_date(s) is not None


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


def source_bday(ccy: Optional[str]) -> pd.offsets.CustomBusinessDay:
    if ccy not in _CAL:
        return pd.offsets.CustomBusinessDay()
    y = pd.Timestamp.today().year
    hol = [pd.Timestamp(d) for yr in range(y - 2, y + 2) for d in _CAL[ccy](yr).keys()]
    return pd.offsets.CustomBusinessDay(holidays=hol)


def expected_obs(now: pd.Timestamp, ccy: Optional[str] = None) -> pd.Timestamp:
    """Latest date the source could have an observation for: the last completed trading day, rolled back to the
    source's own business day (weekends and source holidays: no observation)."""
    return pd.Timestamp(source_bday(ccy).rollback(last_trading_day(now)).date())


def daily_status(obs: pd.Timestamp, now: pd.Timestamp, lag_bd: int, ccy: Optional[str] = None) -> str:
    """FRESH: has the latest expected observation. DELAYED: within the source's normal publication lag
    (counted in source business days). STALE: older than that."""
    exp = expected_obs(now, ccy)
    o = pd.Timestamp(obs.date())
    if o >= exp:
        return "FRESH"
    return "DELAYED" if o >= pd.Timestamp((exp - lag_bd * source_bday(ccy)).date()) else "STALE"


def daily_stale(obs: pd.Timestamp, now: pd.Timestamp, lag_bd: int, ccy: Optional[str] = None) -> bool:
    return daily_status(obs, now, lag_bd, ccy) == "STALE"


def cot_published(report: pd.Timestamp) -> pd.Timestamp:
    """CFTC: positions as of Tuesday, released Friday 15:30 ET. Each US federal holiday Wed–Fri of that week
    delays the release by one business day (Thanksgiving week -> Monday)."""
    rep = pd.Timestamp(report.date())
    days = [rep + pd.Timedelta(days=k) for k in range(1, 4)]
    delay = sum(1 for d in days if d.date() in _CAL["USD"](d.year))
    return pd.Timestamp((rep + pd.Timedelta(days=3) + delay * source_bday("USD")).date())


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


def load_meetings(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["currency", "bank", "decision_date"])
    df = pd.read_csv(path, comment="#")
    df["decision_date"] = pd.to_datetime(df["decision_date"])
    return df


def cb_check(currency: str, last_decision: Optional[pd.Timestamp], meetings: pd.DataFrame,
             today: pd.Timestamp) -> tuple[str, str, Optional[pd.Timestamp]]:
    """-> (status, note, next meeting). STALE when a scheduled decision day before today is newer than the last decision
    on file (the decision has not been entered yet). A decision due today stays usable with a note."""
    m = meetings[meetings["currency"] == currency].sort_values("decision_date")
    last = last_decision if last_decision is not None else pd.Timestamp("1900-01-01")
    missed = m[(m["decision_date"] < today) & (m["decision_date"] > last)]
    nxt = m[m["decision_date"] >= today]
    nxt_d = nxt["decision_date"].iloc[0] if len(nxt) else None
    if len(missed):
        r = missed.iloc[-1]
        return ("STALE", f"{r['bank']} decision of {r['decision_date']:%d %b %Y} not entered yet — add it to "
                         "data/cb_decisions.csv", nxt_d)
    if nxt_d is not None and nxt_d == today:
        return "FRESH", f"{m['bank'].iloc[0]} decides today — update data/cb_decisions.csv after the announcement", nxt_d
    return "FRESH", "", nxt_d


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
    """Fetch, validate and grade every macro input. Each audit row carries the data-quality status and whether
    it is scored (`use`); scores and signals are computed elsewhere and only from rows with use=True."""
    audit, fetches = [], []
    if USE_CACHE:
        load_cache(data_dir / "macro_cache.json")
    manual = load_manual(data_dir / "manual.json")
    decisions = load_decisions(data_dir / "cb_decisions.csv")
    meetings = load_meetings(data_dir / "cb_meetings.csv")
    today = pd.Timestamp(now.tz_convert("Europe/Berlin").date())
    cur: dict[str, CurrencyInputs] = {}
    y5: dict[str, Optional[float]] = {}
    naive_now = now.tz_convert("UTC").tz_localize(None)

    def row(ccy, factor, value, obs, status, source, note="", released=None, f: Optional[Fetch] = None):
        notes = [n for n in ([note] + (f.notes if f else [])) if n]
        audit.append({"ccy": ccy, "factor": factor, "value": value, "obs": obs, "released": released,
                      "status": status, "use": status in USABLE, "source": source, "note": "; ".join(notes),
                      "fetched": f.fetched_at if f else None,
                      "url": (f.trace[-1]["url"] if f and f.trace else None),
                      "sha256": (f.trace[-1]["sha256"] if f and f.trace else None)})

    def failed(ccy, factor, src, f: Fetch, why=None):
        row(ccy, factor, None, None, f.status if not f.ok else "MISSING", src, why or f.error or "", f=f)

    for c in CURRENCIES:
        x = CurrencyInputs()
        # F-CB: latest decision (announcement date) from cb_decisions.csv; hold-bias stays unclassified (0)
        # until reviewed — the CB policy module (LLM proposal + your approval) will fill it.
        dc = decisions[(decisions["currency"] == c) & (decisions["meeting_date"] <= naive_now)]
        if len(dc):
            last = dc.sort_values("meeting_date").iloc[-1]
            x.cb_decision = str(last["decision"]).strip().lower()
            hb = manual.get("hold_bias") or {}
            x.cb_hold_bias = int(hb.get(c, 0) or 0)
            st_cb, note_cb, nxt_cb = cb_check(c, last["meeting_date"], meetings, today)
            if st_cb not in USABLE:
                x.cb_decision = None          # outdated decision is not scored (the currency is scored from the rest)
            notes_cb = [n for n in (note_cb, "hold-bias unclassified → 0" if x.cb_decision == "hold" and c not in hb else "",
                                    f"next decision {nxt_cb:%d %b %Y}" if nxt_cb is not None else "") if n]
            row(c, "F-CB", f"{str(last['decision']).strip().lower()} (bias {x.cb_hold_bias:+d})",
                str(last["meeting_date"].date()), st_cb, "cb_decisions.csv (manual)", "; ".join(notes_cb),
                released=str(last["meeting_date"].date()))
        else:
            row(c, "F-CB", None, None, "MISSING", "cb_decisions.csv", "no decision on file")
        # F-2Y
        src, fn = Y2_FETCHERS[c]
        f = run(f"2Y {c}", src, fn, kind="y2", now=now)
        fetches.append(f)
        if f.ok and len(f.series) >= 21:
            s = f.series
            st_ = daily_status(s.index[-1], now, LAG_BD[c], c)
            ch20 = round((s.iloc[-1] - s.iloc[-21]) * 100, 1)
            ch5 = round((s.iloc[-1] - s.iloc[-6]) * 100, 1)
            stale = st_ not in USABLE
            x.y2_change_20d_bp = Obs(ch20, "A", stale, str(s.index[-1].date()), src)
            y5[c] = None if stale else ch5
            row(c, "F-2Y", f"{s.iloc[-1]:.3f}% · 20D {ch20:+.1f}bp · 5D {ch5:+.1f}bp", str(s.index[-1].date()), st_, src,
                f"expected {expected_obs(now, c).date()}, lag {LAG_BD[c]}bd" if st_ != "FRESH" else "", f=f)
        else:
            y5[c] = None
            failed(c, "F-2Y", src, f, None if not f.ok else "fewer than 21 observations")
        # F-INF
        mo = (manual.get("cpi") or {}).get(c)
        if c in CPI_FETCHERS:
            src, fn = CPI_FETCHERS[c]
            f = run(f"CPI {c}", src, fn, kind="cpi", now=now)
            fetches.append(f)
            if f.ok and len(f.series) >= 2:
                s = f.series
                rel = pd.Timestamp(s.attrs.get("latest_release", s.index[-1]))
                stale = monthly_stale(rel, now)
                gap = rel > s.index[-1]
                st_ = "STALE" if stale else ("KNOWN_GAP" if gap else "FRESH")
                x.cpi_latest = Obs(float(s.iloc[-1]), "A", stale, str(s.index[-1].date())[:7], src)
                x.cpi_prior = Obs(float(s.iloc[-2]), "A", stale, str(s.index[-2].date())[:7], src)
                note = (f"{str(rel.date())[:7]} released but its YoY needs a base month that was never published; "
                        f"latest valid YoY {str(s.index[-1].date())[:7]} used, nothing imputed") if gap else ""
                row(c, "F-INF", f"{s.iloc[-1]:.1f}% (prior {s.iloc[-2]:.1f}%)", str(s.index[-1].date())[:7], st_,
                    src + (f" {s.attrs['dataset']}" if "dataset" in s.attrs else ""), note,
                    released=str(rel.date())[:7], f=f)
            else:
                failed(c, "F-INF", src, f, None if not f.ok else "fewer than 2 observations")
        elif mo:
            ref = pd.Timestamp(mo["ref"] + "-01")
            stale = monthly_stale(ref, now)
            x.cpi_latest = Obs(float(mo["latest"]), "A", stale, mo["ref"], "manual")
            x.cpi_prior = Obs(float(mo["prior"]), "A", stale, mo["ref"], "manual")
            row(c, "F-INF", f"{mo['latest']}% (prior {mo['prior']}%)", mo["ref"], "STALE" if stale else "FRESH",
                "manual.json")
        else:
            row(c, "F-INF", None, None, "MISSING", "manual.json", "enter CPI in data/manual.json")
        # F-GRO (manual PMI)
        pm = (manual.get("pmi") or {}).get(c)
        if pm and pm.get("value") is not None:
            ref = pd.Timestamp(pm["ref"] + "-01")
            stale = monthly_stale(ref, now)
            x.pmi = Obs(float(pm["value"]), "A", stale, pm["ref"], pm.get("source", "manual"))
            row(c, "F-GRO", pm["value"], pm["ref"], "STALE" if stale else "FRESH", "manual.json · " + pm.get("source", ""))
        else:
            row(c, "F-GRO", None, None, "MISSING", "manual.json", "enter PMI in data/manual.json")
        # F-POS: positions as of Tuesday (obs) vs publication Friday (released)
        f = run(f"COT {c}", "CFTC legacy futures-only", lambda c=c: cot(c), kind="cot", now=now, code=COT_CODES[c])
        fetches.append(f)
        if f.ok and len(f.series) >= 52:
            s = f.series
            pct = round(percentile_midrank(s), 1)
            pub = cot_published(s.index[-1])
            stale = (naive_now - (pub + pd.Timedelta(hours=21, minutes=30))) > pd.Timedelta(days=8)
            x.cot_pct = Obs(pct, "A", stale, str(s.index[-1].date()), "CFTC")
            row(c, "F-POS", f"net {s.iloc[-1]:,.0f} · pct {pct}", str(s.index[-1].date()), "STALE" if stale else "FRESH",
                f"CFTC {COT_CODES[c]}", f"{min(len(s), 156)} weeks", released=str(pub.date()), f=f)
        else:
            failed(c, "F-POS", f"CFTC {COT_CODES[c]}", f, None if not f.ok else "fewer than 52 weeks")
        cur[c] = x

    # F-RSK
    f = run("VIX", "Cboe VIX history", vix, kind="vix", now=now)
    fetches.append(f)
    vclose = vchg = None
    if f.ok and len(f.series) >= 6:
        s = f.series
        st_ = daily_status(s.index[-1], now, LAG_BD["VIX"], "VIX")
        if st_ in USABLE:
            vclose, vchg = float(s.iloc[-1]), round(float(s.iloc[-1] - s.iloc[-6]), 2)
        row("ALL", "F-RSK", f"VIX {s.iloc[-1]:.2f} · 5D {s.iloc[-1] - s.iloc[-6]:+.2f}", str(s.index[-1].date()), st_,
            "Cboe", f=f)
    else:
        failed("ALL", "F-RSK", "Cboe", f, None if not f.ok else "fewer than 6 observations")
    return MacroBuild(cur, y5, vclose, vchg, audit, fetches)


# ------------------------------------------------------------------ diagnostics zip (real responses for fixtures)

PROBES = [
    "https://data.snb.ch/api/cube/rendeiduebd/lastUpdate",   # CHF curve: published monthly (edition 20261201_1430)
    # rendoeid (individual Confederation bonds) checked 5 Dec 2026: same monthly edition -> no daily CHF 2Y route
]


def capture_sources(now: pd.Timestamp, data_dir: Path, version: str = "") -> bytes:
    """Run the full live build with raw-response capture on, and return a zip: report.json (HTTP status,
    content type, size, final URL, SHA-256, time, error, audit rows) + raw/ with every response body.
    Public, key-less endpoints only; no request headers or credentials are stored."""
    global _CAPTURE
    _CAPTURE = []
    try:
        mb = build(now, data_dir)
        for url in PROBES:            # candidate/fallback endpoints, captured for inspection only
            try:
                _get(url)
            except Exception:  # noqa: BLE001 — recorded by _capture
                pass
    finally:
        cap, _CAPTURE = _CAPTURE, None
    buf = io.BytesIO()
    responses = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, c in enumerate(cap):
            host = re.sub(r"[^a-z0-9]+", "_", c["url"].split("/")[2].lower())
            tail = re.sub(r"[^A-Za-z0-9.]+", "_", c["url"].split("?")[0].rsplit("/", 1)[-1])[:40] or "root"
            name = f"raw/{i:02d}_{host}_{tail}"
            if c["bytes"]:
                z.writestr(name, c["content"])
            responses.append({k: v for k, v in c.items() if k != "content"} | {"file": name if c["bytes"] else None})
        report = {"generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "app_version": version,
                  "evaluation_time_utc": now.tz_convert("UTC").isoformat(timespec="seconds"),
                  "responses": responses, "audit": mb.audit}
        z.writestr("report.json", json.dumps(report, indent=1, default=str))
    return buf.getvalue()
