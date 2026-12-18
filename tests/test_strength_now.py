"""Currency strength now: shared feature code, exported tree models, market picking, Forex Factory feed parsing."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxsignal import ffcal
from fxsignal import strength_now as SN

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"


def _idx(n=200):
    return pd.date_range("2026-03-02 00:00", periods=n, freq="h", tz="UTC")


def _fx(n=200, jpy_trend=0.0):
    i = _idx(n)
    flat = pd.Series(1.10, index=i)
    return {"EURUSD": flat, "GBPUSD": flat * 1.2, "USDCHF": flat * 0.8, "EURAUD": flat * 1.6,
            "USDJPY": pd.Series(150 * np.exp(-jpy_trend * np.arange(n)), index=i)}


def _drivers(n=200, seed=0):
    rng = np.random.default_rng(seed)
    i = _idx(n)
    return {k: pd.Series(np.cumsum(rng.normal(0, 1e-3, n)) + 4.0, index=i) for k in SN.DRIVERS}


def test_strength_index_demeaned_and_quote_inversion():
    si = SN.strength_index(_fx(jpy_trend=1e-4))       # USD/JPY falling -> JPY strengthening
    assert np.allclose(si.sum(axis=1), 0.0)
    assert (si["JPY"].iloc[-1] - si["JPY"].iloc[0]) > 0


def test_driver_features_structure():
    si = SN.strength_index(_fx())
    D = SN.align_drivers(_drivers(), si.index)
    f = SN.driver_features(D, 4)
    assert set(f) == {f"{b}4" for b in SN.FEATURE_BASES}
    assert f["bond4"][["JPY", "CHF", "AUD"]].isna().all().all()        # no own bond future for these
    assert (f["comm4"][["USD", "EUR", "GBP", "JPY", "CHF"]].fillna(0) == 0).all().all()
    assert (f["dxy4"][["EUR", "GBP", "JPY", "CHF", "AUD"]].fillna(0) == 0).all().all()
    assert np.allclose(f["vix_h4"]["EUR"].dropna(), 0.0)              # EUR haven weight 0
    r = f["vix_h4"].dropna()
    assert np.allclose(r["JPY"], -r["AUD"])                           # +1 vs -1
    assert np.allclose(f["eq_rel4"].dropna().sum(axis=1), 0.0)


def test_ffill_limit_leaves_gaps_empty():
    si = SN.strength_index(_fx())
    d = _drivers()
    d["VIX"] = d["VIX"].iloc[:50]                                     # driver stops after 50 hours
    D = SN.align_drivers(d, si.index)
    assert D["VIX"].iloc[50:50 + SN.FFILL_LIMIT].notna().all()
    assert D["VIX"].iloc[50 + SN.FFILL_LIMIT:].isna().all()


@pytest.mark.parametrize("k", [1, 4])
def test_exported_model_matches_features_and_adds_up(k):
    m = SN.TreeModel.load(MODELS / f"strength_now_{k}h.json")
    assert m.features == SN.features(k)
    assert m.meta["window_h"] == k
    si = SN.strength_index(_fx())
    D = SN.align_drivers(_drivers(), si.index)
    X = SN.long_frame(SN.driver_features(D, k), si.index).iloc[-60:]
    X.loc[X.index[:5], f"bond{k}"] = np.nan                           # missing inputs must work
    p, C, b = m.predict(X, contrib=True)
    assert np.isfinite(p).all()
    assert np.allclose(C.sum(1) + b, p, atol=1e-9)
    assert np.allclose(m.predict(X), p)


def test_snapshot_sorted_and_complete():
    m1, m4 = (SN.TreeModel.load(MODELS / f"strength_now_{k}h.json") for k in (1, 4))
    si = SN.strength_index(_fx(jpy_trend=1e-4))
    D = SN.align_drivers(_drivers(), si.index)
    s = SN.snapshot(m1, m4, si, D)
    assert list(s.index) != [] and set(s.index) == set(SN.CCY)
    assert s["4h drivers"].is_monotonic_decreasing
    assert s[["1h price", "4h price", "24h price", "1h drivers", "4h drivers"]].notna().all().all()
    assert all(isinstance(w, str) for w in s["why (4h)"])


def test_pick_market_prefers_spot_and_respects_exclusions():
    mk = [{"epic": "FGBXH2027", "instrumentName": "German Buxl Future", "expiry": "MAR-27"},
          {"epic": "FGBLM2027", "instrumentName": "German Bund Future", "expiry": "2027-06-08"},
          {"epic": "FGBLH2027", "instrumentName": "German Bund Future", "expiry": "2027-03-08"}]
    pat, exc = SN.DRIVERS["BOND_EUR"][2:4]
    assert SN.pick_market(mk, pat, exc)["epic"] == "FGBLH2027"        # nearest expiry, Buxl excluded
    gold = [{"epic": "GOLDMINERS", "instrumentName": "Gold Miners ETF", "expiry": "-"},
            {"epic": "GOLD", "instrumentName": "Gold", "expiry": "-"}]
    assert SN.pick_market(gold, *SN.DRIVERS["GOLD"][2:4])["epic"] == "GOLD"
    assert SN.pick_market([{"epic": "X", "instrumentName": "Bitcoin", "expiry": "-"}], pat, exc) is None


def test_driver_status():
    now = pd.Timestamp("2026-03-02 12:10", tz="UTC")
    s = pd.Series([1.0], index=[pd.Timestamp("2026-03-02 11:00", tz="UTC")])
    assert SN.driver_status(s, now)[0] == "FRESH"
    s2 = pd.Series([1.0], index=[pd.Timestamp("2026-03-02 06:00", tz="UTC")])
    assert SN.driver_status(s2, now)[0].startswith("STALE")
    assert SN.driver_status(None, now)[0] == "MISSING"


def test_ffcal_parse():
    items = [{"title": "Non-Farm Employment Change", "country": "USD", "date": "2026-03-06T08:30:00-05:00",
              "impact": "High", "forecast": "150K", "previous": "143K"},
             {"title": "GDP q/q", "country": "NZD", "date": "2026-03-05T21:45:00-05:00", "impact": "High"},
             {"title": "CPI m/m", "country": "EUR", "date": "2026-03-04T05:00:00-05:00", "impact": "Medium",
              "forecast": "", "previous": "0.2%"}]
    df, st = ffcal.parse(items)
    assert st == "FRESH" and list(df.currency) == ["EUR", "USD"]       # NZD dropped, sorted by time
    assert df.time_utc.iloc[1] == pd.Timestamp("2026-03-06 13:30", tz="UTC")
    now = pd.Timestamp("2026-03-06 10:00", tz="UTC")
    assert ffcal.next_event_by_ccy(df, now, 4)["USD"].startswith("Non-Farm")
    assert ffcal.parse([{"title": "x"}])[1].startswith("SCHEMA_CHANGED")
    assert ffcal.parse({"a": 1})[1].startswith("SCHEMA_CHANGED")
