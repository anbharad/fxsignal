"""Phase 0A replay: trade simulation rules (synthetic candles, labelled as such)."""
from __future__ import annotations

import pandas as pd
import pytest

from fxsignal.replay import simulate

T0 = pd.Timestamp("2022-03-01 09:00", tz="UTC")


def bars(rows):
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    cols = ["bid_open", "bid_high", "bid_low", "bid_close"]
    df = pd.DataFrame(rows, columns=cols, index=idx)
    for c in ("open", "high", "low", "close"):
        df[f"ask_{c}"] = df[f"bid_{c}"] + 0.0002
    return df


HX = T0 + pd.Timedelta(hours=8)


def test_long_hits_target_on_bid():
    m5 = bars([(1.1000, 1.1005, 1.0995, 1.1002), (1.1002, 1.1050, 1.1001, 1.1040)])
    r = simulate(m5, 1, T0, sl=1.0980, tp=1.1040, hard_exit=HX)
    assert r["exit_how"] == "TP" and r["entry"] == pytest.approx(1.1002)
    assert r["r"] == pytest.approx((1.1040 - 1.1002) / (1.1002 - 1.0980))


def test_same_candle_stop_and_target_counts_as_stop():
    m5 = bars([(1.1000, 1.1060, 1.0970, 1.1000)])
    r = simulate(m5, 1, T0, sl=1.0980, tp=1.1040, hard_exit=HX)
    assert r["exit_how"] == "SL" and r["r"] == pytest.approx(-1.0)


def test_short_uses_ask_and_hard_exit():
    m5 = bars([(1.1000, 1.1004, 1.0996, 1.1000), (1.0990, 1.0995, 1.0985, 1.0990)])
    hx = T0 + pd.Timedelta(minutes=5)
    r = simulate(m5, -1, T0, sl=1.1020, tp=1.0900, hard_exit=hx)
    assert r["entry"] == pytest.approx(1.1000) and r["exit_how"] == "HARD_EXIT"
    assert r["exit"] == pytest.approx(1.0992)                          # ask_open of the 17:00 candle
    assert r["r"] == pytest.approx((1.1000 - 1.0992) / (1.1020 - 1.1000))


def test_gap_through_stop_fills_at_open():
    m5 = bars([(1.1000, 1.1003, 1.0998, 1.1000), (1.0950, 1.0960, 1.0940, 1.0955)])
    r = simulate(m5, 1, T0, sl=1.0980, tp=1.1100, hard_exit=HX)
    assert r["exit_how"] == "SL_GAP" and r["exit"] == pytest.approx(1.0950) and r["r"] < -1
