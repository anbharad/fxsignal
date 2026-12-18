import numpy as np
import pandas as pd

from fxsignal import pricechart as PC


def _h1(days=10, pair_jpy=False):
    idx = pd.date_range("2026-03-02 00:00", periods=24 * days, freq="h", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    base = 150.0 if pair_jpy else 1.10
    step = 0.01 if pair_jpy else 0.0001
    o = base + step * np.arange(len(idx))
    return pd.DataFrame({"open": o, "close": o + step, "high": o + 2 * step, "low": o - step}, index=idx)


def test_pip_size():
    assert PC.pip("USD/JPY") == 0.01 and PC.pip("EUR/USD") == 0.0001


def test_candles_and_days():
    fig = PC.candles(_h1(), "EUR/USD", days=3)
    x = pd.to_datetime(fig.data[0].x)
    assert x.tz_convert("Europe/Berlin").normalize().nunique() == 3


def test_daily_paths_in_pips():
    fig, t = PC.daily_paths(_h1(), "EUR/USD", days=4)
    assert len(fig.data) == 4 and len(t) == 4
    assert np.allclose(fig.data[0].y[0], 1.0)            # first candle: close - open = 1 pip
    assert (t["range (pips)"] > 0).all()


def test_heatmap_shape_and_values():
    fig, n = PC.hour_weekday_heatmap(_h1(pair_jpy=True), "USD/JPY")
    z = np.array(fig.data[0].z, dtype=float)
    assert z.shape == (5, 24) and n > 0
    assert np.allclose(z[~np.isnan(z)], 1.0)               # every hourly move is exactly 1 pip
