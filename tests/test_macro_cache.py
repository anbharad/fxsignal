import json

import pandas as pd
import pytest

from fxsignal import macrodata as M


def _ok():
    s = pd.Series([4.0 + i * 0.01 for i in range(30)], index=pd.bdate_range("2026-11-02", periods=30))
    return s


def _fail():
    raise M.requests.ConnectionError("refused")


@pytest.fixture(autouse=True)
def _reset():
    M.CACHE, M.USE_CACHE = {}, True
    yield
    M.CACHE, M.USE_CACHE = {}, True


def test_backup_used_when_live_fetch_fails():
    now = pd.Timestamp("2026-12-14 08:00", tz="UTC")
    good = M.run("2Y USD", "Treasury", _ok, kind="y2", now=now)
    M.CACHE = {"2Y USD": M.cache_entry(good, "y2")}
    M.CACHE["2Y USD"]["fetched_utc"] = (now - pd.Timedelta(hours=3)).isoformat()
    f = M.run("2Y USD", "Treasury", _fail, kind="y2", now=now)
    assert f.ok and f.status == "FRESH" and f.notes[0].startswith("BACKUP:")
    assert f.series.iloc[-1] == pytest.approx(good.series.iloc[-1])


def test_backup_too_old_or_disabled_keeps_failure():
    now = pd.Timestamp("2026-12-14 08:00", tz="UTC")
    good = M.run("2Y USD", "Treasury", _ok, kind="y2", now=now)
    M.CACHE = {"2Y USD": M.cache_entry(good, "y2")}
    M.CACHE["2Y USD"]["fetched_utc"] = (now - pd.Timedelta(hours=40)).isoformat()
    assert not M.run("2Y USD", "Treasury", _fail, kind="y2", now=now).ok
    M.CACHE["2Y USD"]["fetched_utc"] = now.isoformat()
    M.USE_CACHE = False
    f = M.run("2Y USD", "Treasury", _fail, kind="y2", now=now)
    assert not f.ok and f.status == "SOURCE_ERROR"


def test_cache_keeps_cpi_release_attr(tmp_path):
    s = pd.Series([3.0, 3.7], index=pd.to_datetime(["2026-09-01", "2026-11-01"]))
    s.attrs["latest_release"] = pd.Timestamp("2026-11-01")
    f = M.Fetch("CPI USD", "BLS", ok=True, series=s)
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"CPI USD": M.cache_entry(f, "cpi")}))
    M.load_cache(p)
    back = M._from_cache("CPI USD", "cpi", pd.Timestamp.now(tz="UTC"))
    assert back is not None and back[0].attrs["latest_release"] == pd.Timestamp("2026-11-01")
