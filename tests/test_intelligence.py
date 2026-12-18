import numpy as np
import pandas as pd

from fxsignal import intelligence as I
from fxsignal.signal import PairData


def _h1(prices, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(prices), freq="h", tz="UTC")
    return pd.DataFrame({"close": prices}, index=idx)


def _data(jpy_up: bool):
    n = 24 * 40
    flat = np.full(n, 1.10)
    usdjpy = np.linspace(150, 140, n) if jpy_up else np.full(n, 150.0)  # USD/JPY falling = JPY strengthening
    d = {}
    for p in ("EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"):
        d[p] = PairData(None, None, _h1(flat))
    d["USD/JPY"] = PairData(None, None, _h1(usdjpy))
    return d


def test_quote_inversion_makes_jpy_strong():
    pr = I.price_strength(_data(jpy_up=True))
    assert pr["PRICE"].idxmax() == "JPY"
    assert abs(pr["RS20d"].sum()) < 1e-12  # cross-sectionally demeaned


def _scores(chf_missing_2y=True, gro_all_missing=True):
    cs = {}
    for c in I.CCY:
        f = {"CB": 1.0, "2Y": 0.5, "INF": -1.0, "GRO": None if gro_all_missing else 0.0, "RSK": 0.0, "POS": 1.0}
        miss = ["GRO"] if gro_all_missing else []
        if c == "CHF" and chf_missing_2y:
            f["2Y"] = None
            miss = miss + ["2Y"]
        cs[c] = {"factors": f, "missing": miss}
    return cs


def test_structural_gap_renormalised_and_partial_gap_blocks():
    pr = I.price_strength(_data(jpy_up=True))
    t = I.score_table(_scores(), pr, I.MODELS["M01 Original v10/v11 macro"])
    assert t.attrs["structural_gaps"] == ["GRO"]
    assert t.loc["CHF", "status"] == "BLOCKED" and np.isnan(t.loc["CHF", "Combined"])
    # (0.25*1 + 0.25*0.5 + 0.15*-1 + 0.10*0 + 0.10*1) / 0.85
    assert abs(t.loc["USD", "Combined"] - (0.25 + 0.125 - 0.15 + 0.1) / 0.85) < 1e-9
    assert not np.isnan(t.loc["CHF", "Market"])  # market strength stays visible


def test_price_only_model_never_blocked_by_macro():
    pr = I.price_strength(_data(jpy_up=True))
    t = I.score_table(_scores(), pr, I.MODELS["M03 Price only"])
    assert (t["status"] == "ok").all()


def test_pair_matrix_and_classes():
    comb = pd.Series({"USD": 1.0, "EUR": -1.0, "GBP": 0, "JPY": 0, "CHF": 0, "AUD": 0})
    pm = I.pair_matrix(comb)
    assert pm.loc["EUR", "USD"] == -2.0 and pm.loc["USD", "EUR"] == 2.0
    assert I.pair_class(0.49) == "Neutral" and I.pair_class(-1.2) == "Moderate divergence"
    assert I.pair_class(2.0) == "Very strong divergence" and I.pair_class(np.nan) == "BLOCKED"
    assert I.divergence(1.0, -1.0) == "Macro bullish / market bearish"


def test_journal_horizon_skips_weekends():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("j", pathlib.Path("tools/v10r_journal.py"))
    j = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(j)
    fri = pd.Timestamp("2026-12-11 05:50", tz="UTC")  # Friday 06:50 Berlin
    assert j.horizon_time(fri, 1) == pd.Timestamp("2026-12-14 05:50", tz="UTC")  # Monday
    assert j.horizon_time(fri, 5) == pd.Timestamp("2026-12-18 05:50", tz="UTC")
    assert j.horizon_time(fri, None) == fri + pd.Timedelta(hours=4)
    assert set(j.FROZEN) == {"M01_original", "M02_hybrid", "M03_price"}


def test_partial_mode_scores_from_available_factors_and_names_gaps():
    cs = _scores(chf_missing_2y=True, gro_all_missing=False)
    price = I.price_strength(_data(jpy_up=False))
    w = {"CB": 0.25, "2Y": 0.25, "INF": 0.15, "GRO": 0.15, "RSK": 0.10, "POS": 0.10}
    strict = I.score_table(cs, price, w)
    part = I.score_table(cs, price, w, allow_partial=True)
    assert strict.loc["CHF", "status"] == "BLOCKED" and np.isnan(strict.loc["CHF", "Combined"])
    assert part.loc["CHF", "status"] == "partial (no 2Y)" and not np.isnan(part.loc["CHF", "Combined"])
    assert part.loc["USD", "status"] == "ok"
    assert np.isclose(part.loc["USD", "Combined"], strict.loc["USD", "Combined"])   # full currencies unchanged
