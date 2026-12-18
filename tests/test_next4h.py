import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fxsignal import strength_now as SN

ROOT = Path(__file__).resolve().parents[1]
M = SN.TreeModel.load(ROOT / "data" / "models" / "next4h.json")


def _si(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-03-02", periods=n, freq="h", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    x = pd.DataFrame(np.cumsum(rng.normal(0, 5, (len(idx), 6)), 0), index=idx, columns=SN.CCY)
    return x.sub(x.mean(axis=1), axis=0)


def test_model_meta_and_features():
    assert M.features == SN.NEXT4_FEATURES
    assert len(M.meta["spread_edges"]) == 4 and M.meta["spread_edges"] == sorted(M.meta["spread_edges"])
    assert set(M.meta["backtest_strongest_vs_weakest"]) == set(SN.CONF_LABELS)
    # calibration is monotone-ish: very high band beats very low band in the backtest
    bt = M.meta["backtest_pair_level"]
    assert bt["very high"]["right"] > bt["very low"]["right"]


def test_forecast_uses_only_past_data():
    si = _si()
    f1 = SN.next4h_forecast(M, si)
    si2 = pd.concat([si, si.iloc[-1:].set_axis([si.index[-1] + pd.Timedelta(hours=1)]) + 50])
    assert np.allclose(SN.next4h_forecast(M, si2.iloc[:-1]), f1)        # adding a later bar does not change the past
    assert set(f1.index) == set(SN.CCY) and np.isfinite(f1).all()


def test_confidence_and_tilt():
    e = [0.3, 0.5, 0.9, 1.5]
    assert [SN.confidence(g, e) for g in (0.1, 0.4, -0.6, 1.0, 9)] == [0, 1, 2, 3, 4]
    fc = pd.Series([1.0, -1.0, 0, 0, 0, 0], index=SN.CCY)
    assert SN.pair_tilt(fc, "EUR/USD") == -2.0 and SN.pair_tilt(fc, "USD/JPY") == 1.0


def test_journal_record_score_idempotent(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import next4h_journal as J
    h1 = tmp_path / "h1"
    h1.mkdir()
    idx = pd.date_range("2026-12-01", "2026-12-12", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    for p, base in (("eurusd", 1.1), ("gbpusd", 1.3), ("usdjpy", 150), ("usdchf", 0.8), ("euraud", 1.6)):
        c = base * np.exp(np.cumsum(rng.normal(0, 5e-4, len(idx))))
        for side, adj in (("bid", 0.0), ("ask", 1e-5 * base)):
            pd.DataFrame({"timestamp": ((idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(), "open": c + adj, "high": c + adj, "low": c + adj,
                          "close": c + adj, "volume": 1.0}).to_csv(h1 / f"{p}-h1-{side}.csv", index=False)
    J.OUT, J.PRED, J.SUMMARY = tmp_path / "j", tmp_path / "j" / "p.csv", tmp_path / "j" / "s.json"
    J.JOURNAL_START = pd.Timestamp("2026-12-08", tz="UTC")
    s1 = J.run(str(h1), pd.Timestamp("2026-12-10 12:00", tz="UTC"))
    s2 = J.run(str(h1), pd.Timestamp("2026-12-10 12:00", tz="UTC"))
    assert s1["records"] == s2["records"] > 0
    p = pd.read_csv(J.PRED)
    assert p.ts_utc.is_unique and pd.to_datetime(p.ts_utc).min() >= J.JOURNAL_START
    assert s2["matured"] == s2["records"] - 4                            # last 4 hours not scored yet
    assert json.loads(J.SUMMARY.read_text())["model_id"] == M.meta["model_id"]
