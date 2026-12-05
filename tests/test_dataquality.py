"""App 0.2.2 data-quality engine: calendars, publication lags, gaps, validation, status classification,
retries and the new CHF/AUD parsers. All offline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from fxsignal import macrodata as md
from tests.test_macrodata import Resp, patch_get

BERLIN = "Europe/Berlin"


def at(s):  # Berlin wall clock -> UTC timestamp
    return pd.Timestamp(s, tz=BERLIN).tz_convert("UTC")


# ---------------------------------------------------------------- calendars and freshness

def test_weekend_monday_expects_friday():
    mon = at("2026-12-07 06:45")
    assert md.expected_obs(mon, "EUR") == pd.Timestamp("2026-12-04")
    assert md.daily_status(pd.Timestamp("2026-12-04"), mon, 1, "EUR") == "FRESH"
    assert md.daily_status(pd.Timestamp("2026-12-03"), mon, 1, "EUR") == "DELAYED"
    assert md.daily_status(pd.Timestamp("2026-12-02"), mon, 1, "EUR") == "STALE"


def test_us_holiday_thanksgiving_no_treasury_print():
    fri = at("2026-11-27 06:45")                 # FX closed Thu 26 Nov; Treasury did not publish Thanksgiving
    assert md.last_trading_day(fri) == pd.Timestamp("2026-11-26")
    assert md.expected_obs(fri, "USD") == pd.Timestamp("2026-11-25")
    assert md.daily_status(pd.Timestamp("2026-11-25"), fri, 0, "USD") == "FRESH"
    assert md.expected_obs(fri, "EUR") == pd.Timestamp("2026-11-26")   # TARGET open on Thanksgiving


def test_uk_christmas_and_boxing_day():
    mon = at("2026-12-28 06:45")                 # last FX close Fri 25 Dec; BoE shut 25 Dec and 28 Dec (observed)
    assert md.expected_obs(mon, "GBP") == pd.Timestamp("2026-12-24")
    assert md.daily_status(pd.Timestamp("2026-12-24"), mon, 1, "GBP") == "FRESH"
    assert md.daily_status(pd.Timestamp("2026-12-23"), mon, 1, "GBP") == "DELAYED"
    assert md.daily_status(pd.Timestamp("2026-12-22"), mon, 1, "GBP") == "STALE"


def test_cot_report_vs_publication_date():
    assert md.cot_published(pd.Timestamp("2026-12-01")) == pd.Timestamp("2026-12-04")      # normal Tue -> Fri
    assert md.cot_published(pd.Timestamp("2026-11-24")) == pd.Timestamp("2026-11-30")      # Thanksgiving -> Mon
    assert md.cot_published(pd.Timestamp("2026-12-22")) == pd.Timestamp("2026-12-28")      # Christmas Fri -> Mon


# ---------------------------------------------------------------- validation and classification

def test_validate_drops_duplicates_and_future_rows():
    idx = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-02", "2026-12-20"])
    s, notes = md.validate(pd.Series([3.0, 3.1, 3.2, 3.3], index=idx), "y2", at("2026-12-05 12:00"))
    assert list(s.index) == list(pd.to_datetime(["2026-12-01", "2026-12-02"]))
    assert s.iloc[-1] == 3.2                                    # last duplicate wins
    assert any("duplicate" in n for n in notes) and any("future" in n for n in notes)


def test_wrong_units_are_invalid_not_scored():
    days = pd.bdate_range("2026-11-01", "2026-12-04")
    bp = pd.Series(np.linspace(350, 360, len(days)), index=days)          # basis points instead of percent
    f = md.run("2Y X", "test", lambda: bp, kind="y2", now=at("2026-12-07 06:45"))
    assert not f.ok and f.status == "INVALID"
    jump = pd.Series(np.r_[np.full(len(days) - 1, 3.0), 4.6], index=days)  # 160bp in a day
    assert md.run("2Y X", "t", lambda: jump, kind="y2").status == "INVALID"


def test_failure_classification():
    def http():
        raise requests.HTTPError("404 Not Found")

    def parse():
        raise KeyError("2 Yr")
    assert md.run("a", "t", http).status == "SOURCE_ERROR"
    assert md.run("b", "t", parse).status == "SCHEMA_CHANGED"
    assert md.run("c", "t", lambda: pd.Series(dtype=float)).status == "INVALID"


def test_get_retries_transient_503(monkeypatch):
    calls = []

    class R:
        def __init__(self, code):
            self.status_code, self.reason, self.content, self.text = code, "x", b"ok", "ok"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

    def fake(url, **kw):
        calls.append(url)
        return R(503 if len(calls) < 3 else 200)
    monkeypatch.setattr(md.requests, "get", fake)
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    assert md._get("https://example/x").text == "ok" and len(calls) == 3
    calls.clear()
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: R(503))
    with pytest.raises(requests.HTTPError):
        md._get("https://example/y")


def test_provenance_recorded(monkeypatch):
    class R:
        status_code, reason, content, text = 200, "OK", b"DATE,CLOSE\n", "x"

        def raise_for_status(self):
            pass
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: R())

    def fn():
        md._get("https://cdn.example/vix.csv")
        return pd.Series([15.0], index=[pd.Timestamp("2026-12-04")])
    f = md.run("VIX", "t", fn, kind="vix")
    assert f.trace[0]["url"] == "https://cdn.example/vix.csv" and len(f.trace[0]["sha256"]) == 12 and f.fetched_at


# ---------------------------------------------------------------- known gap (US CPI, Oct 2025 never published)

def test_known_gap_is_scored_but_flagged(monkeypatch, tmp_path):
    from pathlib import Path
    days = pd.bdate_range("2026-10-01", "2026-12-04")
    y = pd.Series(np.linspace(3.0, 3.3, len(days)), index=days)
    months = pd.date_range("2025-09-01", "2026-09-01", freq="MS")
    gap = pd.Series(np.linspace(2.0, 3.0, len(months)), index=months)
    gap.attrs["latest_release"] = pd.Timestamp("2026-10-01")
    for c in md.Y2_FETCHERS:
        monkeypatch.setitem(md.Y2_FETCHERS, c, (md.Y2_FETCHERS[c][0], lambda: y))
    for c in md.CPI_FETCHERS:
        monkeypatch.setitem(md.CPI_FETCHERS, c, (md.CPI_FETCHERS[c][0], lambda: gap.copy()))
    weeks = pd.date_range("2023-11-28", "2026-12-01", freq="7D")
    monkeypatch.setattr(md, "cot", lambda c: pd.Series(np.arange(len(weeks), dtype=float), index=weeks))
    monkeypatch.setattr(md, "vix", lambda: pd.Series(np.linspace(14, 15, len(days)), index=days))
    data = Path(__file__).resolve().parent.parent / "data"
    for fn in ("manual.json", "cb_decisions.csv"):
        (tmp_path / fn).write_text((data / fn).read_text())
    mb = md.build(at("2026-12-07 06:45"), tmp_path)
    r = next(r for r in mb.audit if r["ccy"] == "USD" and r["factor"] == "F-INF")
    assert r["status"] == "KNOWN_GAP" and r["use"] and r["obs"] == "2026-09" and r["released"] == "2026-10"
    assert "nothing imputed" in r["note"]
    assert mb.currencies["USD"].cpi_latest.value == pytest.approx(3.0)
    pos = next(r for r in mb.audit if r["ccy"] == "USD" and r["factor"] == "F-POS")
    assert pos["obs"] == "2026-12-01" and pos["released"] == "2026-12-04"


# ---------------------------------------------------------------- new source parsers

def test_snb_new_cube_parser(monkeypatch):
    body = ('"CubeId";"rendeiduebd"\n"PublishingDate";"2026-12-04 14:30"\n\n"Date";"D0";"D1";"Value"\n'
            + "".join(f'"2026-11-{d:02d}";"CHF";"2J";"{-0.10 + d / 1000:.3f}"\n' for d in range(2, 28)))
    patch_get(monkeypatch, {"rendeiduebd": Resp(body)})
    s = md.chf_2y()
    assert s.index[-1] == pd.Timestamp("2026-11-27") and s.iloc[-1] == pytest.approx(-0.073)


def _rba(ids, titles):
    head = ("F2 CAPITAL MARKET YIELDS - GOVERNMENT BONDS - DAILY\nTitle," + ",".join(titles) + "\n"
            "Units," + ",".join(["Per cent per annum"] * len(ids)) + "\nSeries ID," + ",".join(ids) + "\n")
    rows = "".join(f"{d:02d}-Nov-2026," + ",".join(f"{3.5 + k + d / 100:.3f}" for k in range(len(ids))) + "\n"
                   for d in range(2, 28))
    return head + rows


def test_rba_daily_ids_and_title_fallback(monkeypatch):
    titles = ["Australian Government 2 year bond", "Australian Government 3 year bond", "Australian Government 10 year bond"]
    patch_get(monkeypatch, {"f2-data.csv": Resp(_rba(["FCMYGBAG2D", "FCMYGBAG3D", "FCMYGBAG10D"], titles))})
    s = md.aud_2y()
    assert s.index[-1] == pd.Timestamp("2026-11-27") and s.iloc[-1] == pytest.approx(3.77)
    patch_get(monkeypatch, {"f2-data.csv": Resp(_rba(["X1", "X2", "X3"], titles))})
    assert md.aud_2y().iloc[-1] == pytest.approx(3.77)
    patch_get(monkeypatch, {"f2-data.csv": Resp(_rba(["X1", "X2", "X3"], ["a", "b", "c"]))})
    with pytest.raises(ValueError, match="IDs seen"):
        md.aud_2y()


def test_abs_monthly_cpi_by_key(monkeypatch):
    csv = ("DATAFLOW,MEASURE: Measure,INDEX: Index,TSEST: Adjustment Type,REGION: Region,FREQ: Frequency,"
           "TIME_PERIOD: Time Period,OBS_VALUE\n"
           + "".join(f"ABS:CPI(2.0.0),3: Percentage Change from Corresponding Period of Previous Year,10001: All groups CPI,"
                     f"10: Original,50: Weighted average of eight capital cities,M: Monthly,2026-{m:02d},{3.0 + m / 10:.1f}\n"
                     for m in range(7, 11)))
    patch_get(monkeypatch, {"3.10001.10.50.M": Resp(csv)})
    s = md.aud_cpi()
    assert s.index[-1] == pd.Timestamp("2026-10-01") and s.iloc[-1] == pytest.approx(4.0)


# ---------------------------------------------------------------- source resilience and diagnostics zip

class FakeResp:
    def __init__(self, code=200, body=b"x", ctype="text/csv", url="https://x"):
        self.status_code, self.content, self.url = code, body, url
        self.text, self.reason, self.headers = body.decode("latin-1"), "r", {"content-type": ctype}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_html_page_instead_of_data_is_source_error(monkeypatch):
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: FakeResp(body=b"<!DOCTYPE html><html>Access denied"))
    with pytest.raises(md.UnexpectedContent):
        md._get("https://www.rba.gov.au/statistics/tables/csv/f2-data.csv")
    f = md.run("2Y AUD", "RBA", md.aud_2y, kind="y2")
    assert f.status == "SOURCE_ERROR" and "HTML page" in f.error


def test_http_errors_are_categorised(monkeypatch):
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: FakeResp(403))
    with pytest.raises(requests.HTTPError, match="access denied"):
        md._get("https://x/y")
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: FakeResp(404))
    with pytest.raises(requests.HTTPError, match="endpoint moved"):
        md._get("https://x/y")


def test_capture_zip_has_report_and_raw_files(monkeypatch, tmp_path):
    import io
    import json
    import zipfile
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: FakeResp(body=b"<html>blocked</html>", url=url))
    blob = md.capture_sources(at("2026-12-07 06:45"), tmp_path, "test")
    z = zipfile.ZipFile(io.BytesIO(blob))
    rep = json.loads(z.read("report.json"))
    assert rep["app_version"] == "test" and len(rep["responses"]) >= 15
    r0 = rep["responses"][0]
    assert r0["http"] == 200 and len(r0["sha256"]) == 64 and r0["file"] in z.namelist()
    assert all(not a["use"] for a in rep["audit"] if a["factor"] in ("F-2Y", "F-POS"))
    assert all("authorization" not in json.dumps(x).lower() for x in rep["responses"])
    assert md._CAPTURE is None                                  # capture switched off afterwards


# ---------------------------------------------------------------- REAL fixtures (captured 5 Dec 2026, see tests/fixtures/README.md)

FIX = __import__("pathlib").Path(__file__).parent / "fixtures"


def test_real_rba_f2(monkeypatch):
    patch_get(monkeypatch, {"f2-data.csv": Resp(content=(FIX / "rba/f2-data_20261205.csv").read_bytes())})
    s = md.aud_2y()
    assert s.index[-1] == pd.Timestamp("2026-12-02") and s.iloc[-1] == pytest.approx(4.668)
    assert s.loc["2026-11-25"] == pytest.approx(4.586)              # 2Y column, not 3Y (4.474)
    v, _ = md.validate(s, "y2", at("2026-12-05 15:00"))
    # RBA's 2-business-day lag: on Monday 7 Dec a 2 Dec value is still DELAYED (scored), not STALE
    assert md.daily_status(s.index[-1], at("2026-12-07 06:45"), md.LAG_BD["AUD"], "AUD") == "DELAYED"


def test_real_abs_monthly_cpi(monkeypatch):
    patch_get(monkeypatch, {"3.10001.10.50.M": Resp((FIX / "abs/cpi_3.10001.10.50.M_20261205.csv").read_text())})
    s = md.aud_cpi()
    assert s.index[-1] == pd.Timestamp("2026-10-01") and s.iloc[-1] == pytest.approx(4.9) and s.iloc[-2] == pytest.approx(4.3)


def test_real_snb_new_curve_is_published_monthly(monkeypatch):
    patch_get(monkeypatch, {"rendeiduebd": Resp((FIX / "snb/rendeiduebd_CHF_2J_20261205.csv").read_text(encoding="utf-8-sig"))})
    s = md.chf_2y()
    assert s.index[-1] == pd.Timestamp("2026-11-30") and s.iloc[-1] == pytest.approx(0.376)
    # published 1 Dec with data to 30 Nov: on 5 Dec it is STALE under §1 -> CHF DATA BLOCKED (fail-closed)
    assert md.daily_status(s.index[-1], at("2026-12-05 15:00"), md.LAG_BD["CHF"], "CHF") == "STALE"


def test_real_bls_threshold_falls_back_to_fred(monkeypatch):
    fred = "observation_date,CPIAUCNSA\n" + "".join(
        f"{y}-{m:02d}-01,{'' if (y, m) == (2025, 10) else 300 + (y - 2024) * 12 + m}\n" for y in (2024, 2025, 2026) for m in range(1, 13)
        if (y, m) <= (2026, 10))
    patch_get(monkeypatch, {"api.bls.gov": Resp(js=__import__("json").loads((FIX / "bls/v1_threshold_reached_20261205.json").read_text())),
                            "fredgraph": Resp(fred)})
    with pytest.raises(md.RateLimited, match="threshold"):
        md.us_cpi_bls()
    s = md.us_cpi()
    assert "FRED" in s.attrs["dataset"] and "threshold" in s.attrs["dataset"]
    assert s.index[-1] == pd.Timestamp("2026-09-01") and s.attrs["latest_release"] == pd.Timestamp("2026-10-01")
    assert md.classify(md.RateLimited("x")) == "SOURCE_ERROR"


def test_keys_never_stored(monkeypatch):
    assert "REDACTED" in md._redact("https://api.bls.gov/x?registrationkey=abc123&y=1") and "abc123" not in md._redact(
        "https://api.bls.gov/x?registrationkey=abc123&y=1")


def test_real_fred_404_page_is_source_error_and_both_reasons_shown(monkeypatch):
    html = (FIX / "fred_404_from_streamlit_20261205.html").read_bytes()
    bls = __import__("json").loads((FIX / "bls/v1_threshold_reached_20261205.json").read_text())

    class R:
        def __init__(self, url):
            self.url = url
            self.status_code = 200 if "bls" in url else 404
            self.content = (__import__("json").dumps(bls).encode() if "bls" in url else html)
            self.text, self.reason, self.headers = self.content.decode("utf-8", "replace"), "x", {}

        def json(self):
            return __import__("json").loads(self.content)

        def raise_for_status(self):
            pass
    monkeypatch.setattr(md.requests, "get", lambda url, **kw: R(url))
    f = md.run("CPI USD", "BLS", md.us_cpi, kind="cpi")
    assert f.status == "SOURCE_ERROR" and "404" in f.error


def test_real_snb_rendoeid_is_monthly_too():
    import json
    up = json.loads((FIX / "snb/rendoeid_lastUpdate_20261205.json").read_text())
    assert up["publicSinceDate"] == "20261201_1430"
    df = md._snb_csv((FIX / "snb/rendoeid_20261205.csv").read_text(encoding="utf-8-sig"))
    assert df["Date"].max() == "2026-11-30"          # nothing after the monthly edition -> option C has no edge
