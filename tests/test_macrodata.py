"""Offline tests for the macro fetchers: parsers on sample payloads, staleness, and the full build."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxsignal import macrodata as md


class Resp:
    def __init__(self, text="", content=None, js=None):
        self.text = text
        self.content = content if content is not None else text.encode()
        self._js = js

    def json(self):
        return self._js


def patch_get(monkeypatch, mapping):
    def fake(url, **kw):
        for key, resp in mapping.items():
            if key in url:
                return resp
        raise AssertionError(f"unexpected url {url}")
    monkeypatch.setattr(md, "_get", fake)


def test_mof_jgb_parser_on_real_format(monkeypatch):
    sample = ("Interest Rate (December 2026),,,,,,,,,,,,,,,(Unit : %)\n"
              "Date,1Y,2Y,3Y,4Y,5Y,6Y,7Y,8Y,9Y,10Y,15Y,20Y,25Y,30Y,40Y\n"
              + "".join(f"2026/11/{d},1.6,{1.70 + d / 100:.3f},1.8,2,2.1,2.2,2.3,2.4,2.5,2.7,3.3,3.6,3.9,3.9,4\n" for d in range(1, 29))
              + ",,,,,,,,,,,,,,,\n  If you cannot download the latest csv data, please clear the cache,,,,,,,,,,,,,,\n")
    patch_get(monkeypatch, {"jgbcme.csv": Resp(content=sample.encode("shift_jis"))})
    s = md.jpy_2y()
    assert len(s) == 28 and s.index[-1] == pd.Timestamp("2026-11-28") and s.iloc[-1] == pytest.approx(1.98)


def test_vix_and_treasury_parsers(monkeypatch):
    vix = "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(f"11/{d:02d}/2026,15,16,14,{15 + d / 10:.2f}\n" for d in range(2, 28))
    tre = '"Date","1 Mo","2 Yr","10 Yr"\n' + "".join(f"11/{d:02d}/2026,4.0,{3.5 + d / 100:.2f},4.5\n" for d in range(2, 28))
    patch_get(monkeypatch, {"VIX_History": Resp(vix), "daily-treasury-rates": Resp(tre)})
    assert md.vix().iloc[-1] == pytest.approx(17.7)
    s = md.us_2y()
    assert s.iloc[-1] == pytest.approx(3.77)


def test_cpi_parsers(monkeypatch):
    bls = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [{"year": str(y), "period": f"M{m:02d}",
                                             "value": "-" if (y, m) == (2025, 10) else str(300 + (y - 2025) * 12 + m)}
                                            for y in (2025, 2026) for m in range(1, 13)]}]}}
    ons = {"months": [{"date": "2026 SEP", "value": "3.4"}, {"date": "2026 OCT", "value": "3.6"}]}
    eurostat = {"id": ["unit", "coicop18", "geo", "time"], "size": [1, 2, 1, 2],
                "dimension": {"unit": {"category": {"index": {"RCH_A": 0}}},
                              "coicop18": {"category": {"index": {"TOTAL": 0, "CP01": 1},
                                                        "label": {"TOTAL": "All-items HICP", "CP01": "Food"}}},
                              "geo": {"category": {"index": {"EA": 0}}},
                              "time": {"category": {"index": {"2026-09": 0, "2026-10": 1}}}},
                "value": {"0": 2.4, "1": 2.6, "2": 9.0, "3": 9.0}}
    patch_get(monkeypatch, {"api.bls.gov": Resp(js=bls), "ons.gov.uk": Resp(js=ons), "eurostat": Resp(js=eurostat)})
    us = md.us_cpi()
    assert us.index[-1] == pd.Timestamp("2026-12-01") and us.iloc[-1] == pytest.approx(round(12 / 312 * 100, 1))
    assert pd.Timestamp("2026-10-01") not in us.index          # Oct-2025 base unpublished: no YoY, no imputation
    assert md.gbp_cpi().iloc[-1] == 3.6 and md.gbp_cpi().index[-1] == pd.Timestamp("2026-10-01")
    assert md.eur_cpi().iloc[-1] == 2.6


def test_cot_percentile_midrank():
    s = pd.Series(np.arange(156, dtype=float))
    assert md.percentile_midrank(s) == pytest.approx(100 * (155 + 0.5) / 156)
    assert md.percentile_midrank(pd.Series([5.0] * 156)) == pytest.approx(50.0)


def test_staleness_rules():
    tue_0645 = pd.Timestamp("2026-12-08 05:45", tz="UTC")     # Tue 06:45 Berlin -> last close Mon 07 Dec
    assert md.last_trading_day(tue_0645) == pd.Timestamp("2026-12-07")
    assert not md.daily_stale(pd.Timestamp("2026-12-07"), tue_0645, 0)
    assert md.daily_stale(pd.Timestamp("2026-12-04"), tue_0645, 0)          # Friday value on Tuesday: stale (lag 0)
    assert not md.daily_stale(pd.Timestamp("2026-12-04"), tue_0645, 1)      # ok for a noon-next-day publisher
    mon = pd.Timestamp("2026-12-07 05:45", tz="UTC")
    assert md.last_trading_day(mon) == pd.Timestamp("2026-12-04")           # weekend skipped
    assert not md.monthly_stale(pd.Timestamp("2026-10-01"), mon)
    assert md.monthly_stale(pd.Timestamp("2026-09-01"), mon)


def test_build_end_to_end(monkeypatch, tmp_path):
    days = pd.bdate_range("2026-10-01", "2026-12-04")
    y = pd.Series(np.linspace(3.0, 3.3, len(days)), index=days)
    months = pd.date_range("2025-10-01", "2026-10-01", freq="MS")
    cpi = pd.Series(np.linspace(2.0, 2.5, len(months)), index=months)
    weeks = pd.date_range("2023-11-28", "2026-12-01", freq="7D")
    cot = pd.Series(np.arange(len(weeks), dtype=float), index=weeks)
    for c in md.Y2_FETCHERS:
        monkeypatch.setitem(md.Y2_FETCHERS, c, (md.Y2_FETCHERS[c][0], lambda: y))
    for c in md.CPI_FETCHERS:
        monkeypatch.setitem(md.CPI_FETCHERS, c, (md.CPI_FETCHERS[c][0], lambda: cpi))
    monkeypatch.setattr(md, "cot", lambda c: cot)
    monkeypatch.setattr(md, "vix", lambda: pd.Series(np.linspace(14, 15, len(days)), index=days))
    data = Path(__file__).resolve().parent.parent / "data"
    for f in ("manual.json", "cb_decisions.csv"):
        (tmp_path / f).write_text((data / f).read_text())
    mb = md.build(pd.Timestamp("2026-12-07 05:45", tz="UTC"), tmp_path)
    by = {(r["ccy"], r["factor"]): r for r in mb.audit}
    assert all(r["use"] and r["status"] == "FRESH" for r in mb.audit), [r for r in mb.audit if r["status"] != "FRESH"]
    assert mb.currencies["GBP"].cb_decision == "hike" and mb.currencies["USD"].cb_decision == "hold"
    assert mb.currencies["JPY"].cpi_latest.value == 2.3                   # manual JPY CPI
    assert mb.currencies["EUR"].y2_change_20d_bp.value == pytest.approx(round((y.iloc[-1] - y.iloc[-21]) * 100, 1))
    assert by[("ALL", "F-RSK")]["status"] == "FRESH" and mb.vix_close == pytest.approx(15.0)
    from fxsignal.macro import score_currency, vix_regime
    reg = vix_regime(mb.vix_close, mb.vix_5d_change)
    assert all(not score_currency(c, x, reg).blocked for c, x in mb.currencies.items())


def test_failed_fetch_is_missing_not_zero(monkeypatch, tmp_path):
    def boom():
        raise ConnectionError("source down")
    for c in md.Y2_FETCHERS:
        monkeypatch.setitem(md.Y2_FETCHERS, c, (md.Y2_FETCHERS[c][0], boom))
    for c in md.CPI_FETCHERS:
        monkeypatch.setitem(md.CPI_FETCHERS, c, (md.CPI_FETCHERS[c][0], boom))
    monkeypatch.setattr(md, "cot", lambda c: boom())
    monkeypatch.setattr(md, "vix", boom)
    mb = md.build(pd.Timestamp("2026-12-07 05:45", tz="UTC"), tmp_path)
    assert mb.vix_close is None
    assert all(x.y2_change_20d_bp is None for x in mb.currencies.values())
    assert any("source down" in (r["note"] or "") for r in mb.audit)
    assert all(r["status"] == "SOURCE_ERROR" and not r["use"] for r in mb.audit if r["factor"] in ("F-2Y", "F-POS", "F-RSK"))
