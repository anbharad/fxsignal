"""Acceptance tests derived from the blueprint's test table (Part 5) and spec §0–§12."""
from __future__ import annotations

import pandas as pd
import pytest

from fxsignal.candles import resample_ny, with_close_time
from fxsignal.connectors.capital import CapitalClient, OrderEndpointBlocked
from fxsignal.engine import Engine
from fxsignal.indicators import atr_wilder, swings
from fxsignal.macro import CurrencyInputs, Obs, pair_score, score_currency, tier
from fxsignal.risk import Account, Event, Instrument, OpenPosition, corr_headroom, gate0, hard_skips, make_check
from fxsignal.signal import PairData, median_spread_from_m5
from fxsignal.timeutil import berlin_dt
from fxsignal.synth import SCRIPT, agg, reflect, scenario, shifted

D = pd.Timestamp("2026-02-10").date()


def run(m5, pair="EUR/USD", direction=1, now="17:00", acc=None, events=(), tier_="A", quote_override=None):
    pdata = {pair: PairData(m5, agg(m5, "15min"), agg(m5, "1h"))}
    t_now = berlin_dt(D, now)

    def quote(t):
        if quote_override and t in quote_override:
            return quote_override[t]
        r = m5.loc[t]
        return float(r.bid_open), float(r.ask_open)

    chk = make_check(pair, direction, tier_, acc or Account(), list(events), quote, median_spread_from_m5(pdata),
                     lambda q: 1 / 1.1, Instrument())
    return Engine(pair, D, pdata[pair].frames(t_now, short=direction < 0), chk, t_now).run()


def last(setups):
    return setups[-1]


def rejected(setups):
    """After a REJECTED setup the window may start a new setup id (§9C), so look up the rejected one."""
    return next(s for s in setups if s.state == "REJECTED")


# ------------------------------------------------------------------ entry engine

def test_long_scenario_executable():
    s = last(run(scenario()))
    assert s.state == "EXECUTABLE"
    assert s.ev["pool"] == "ASIAN" and s.ev["bos_level"] == pytest.approx(1.1012)
    assert s.ev["fvg_lower"] == pytest.approx(1.0999) and s.ev["fvg_upper"] == pytest.approx(1.1004)
    assert s.ev["objective"] == ("PDH", pytest.approx(1.1080))
    assert s.ev["rr"] >= 2.0 and s.ev["entry_grade"] == "A"
    assert [e["to"] for e in s.log] == ["WAITING FOR PRICE", "ARMED", "TRIGGER CONFIRMED", "RETEST ACTIVE", "EXECUTABLE"]


def test_short_is_exact_mirror():
    lng = last(run(scenario()))
    sht = last(run(reflect(scenario()), direction=-1))
    assert sht.state == "EXECUTABLE"
    assert -sht.ev["sl"] == pytest.approx(2.2 - lng.ev["sl"])
    assert -sht.ev["tp"] == pytest.approx(2.2 - lng.ev["tp"])
    assert sht.ev["rr"] == pytest.approx(lng.ev["rr"])


def test_no_signal_before_confirmation_time():
    """No look-ahead: evaluated at 14:52 the engine must still be waiting for the M5 confirmation."""
    s = last(run(scenario(), now="14:52"))
    assert s.state == "RETEST ACTIVE"


def test_sweep_then_no_bos_expires():
    script = [r for r in SCRIPT if r[0] < "14:15"] + [
        ("14:15", 1.0993, 1.0999, 1.0991, 1.0996), ("14:20", 1.0996, 1.1000, 1.0994, 1.0998), ("14:25", 1.0998, 1.1001, 1.0996, 1.0999)]
    s = last(run(scenario(script, guard_from="14:30", guard_low=1.0991)))
    assert s.state == "EXPIRED" and s.code == "EXP_WINDOW"


def test_bos_without_displacement_invalidated():
    script = [r for r in SCRIPT if r[0] < "14:15"] + [
        ("14:15", 1.0993, 1.1040, 1.0990, 1.1030), ("14:20", 1.1030, 1.1032, 1.0988, 1.1000), ("14:25", 1.1000, 1.1014, 1.0995, 1.1013)]
    setups = run(scenario(script, guard_from="14:30", guard_low=1.0991))
    assert setups[0].state == "INVALIDATED" and setups[0].code == "NO_DISP"


def test_no_fvg_invalidated():
    script = [r if r[0] != "14:35" else ("14:35", 1.1014, 1.1017, 1.0998, 1.1008) for r in SCRIPT if r[0] < "14:45"]
    setups = run(scenario(script, guard_from="14:45", guard_low=1.0991))
    assert setups[0].code == "NO_FVG"


def test_no_touch_expires_retest_and_missed_when_target_reached():
    # Morning copy of the scenario. Here the 07:05 swing high is also the Asian high (a buy-side pool), so
    # closes after the BOS must stay above it, otherwise §9C "opposite-side sweep" invalidates the setup.
    morning = shifted([r if r[0] != "14:40" else ("14:40", 1.1008, 1.1014, 1.1004, 1.1013)
                       for r in SCRIPT if r[0] < "14:45"], -6)
    quiet = [(f"08:{m:02d}", 1.1013, 1.1014, 1.1006, 1.1013) for m in range(45, 60, 5)]
    m5 = scenario(morning + quiet, guard_from="09:00", guard_low=1.1006)
    s = run(m5, pair="EUR/CHF")[0]
    assert s.code == "EXP_RETEST"
    m5b = scenario(morning + quiet, guard_from="09:00", guard_low=1.1006, extra=[("12:00", 1.1010, 1.1085, 1.1009, 1.1012)])
    s2 = run(m5b, pair="EUR/CHF")[0]
    assert s2.state == "MISSED"


def test_target_too_close_rejected_rr_never_substituted():
    s = rejected(run(scenario(spike=1.1040)))
    assert s.code == "RR"
    assert s.ev["objective"][1] == pytest.approx(1.1040)


def test_opposite_side_sweep_invalidates():
    """BOS breaks the Asian high, next candle closes back below it within 2 M15 -> buy-side sweep -> INV."""
    morning = shifted([r for r in SCRIPT if r[0] < "14:45"], -6)
    s = run(scenario(morning, guard_from="08:45", guard_low=1.1006), pair="EUR/CHF")[0]
    assert s.state == "INVALIDATED" and "opposite-side sweep" in s.log[-1]["reason"]


def test_spread_spike_rejected():
    m5 = scenario()
    t = berlin_dt(D, "15:00")
    s = rejected(run(m5, quote_override={t: (1.1006, 1.1012)}))
    assert s.code == "SPREAD"


def test_tier1_event_rejected():
    ev = [Event("USD", "CPI", berlin_dt(D, "15:20"))]
    s = rejected(run(scenario(), events=ev))
    assert s.code == "EVENT"


def test_gate0_two_losses_blocks():
    s = rejected(run(scenario(), acc=Account(losses_today=2)))
    assert s.code == "G0"


# ------------------------------------------------------------------ Gate 0 / risk

def test_drawdown_regimes_and_recovery():
    assert gate0(Account(equity=1440, equity_high=1500)).regime == "REDUCED"          # 4.0%
    assert gate0(Account(equity=1455, equity_high=1500, dd_reduced_active=True)).regime == "REDUCED"   # 3% still reduced
    assert gate0(Account(equity=1470, equity_high=1500, dd_reduced_active=True)).regime == "NORMAL"    # 2% recovered
    g = gate0(Account(equity=1410, equity_high=1500))                                    # 6%
    assert g.regime == "HALT" and not g.passed


def test_budget_includes_open_risk_buffer():
    acc = Account(realized_today_pct=-0.4, open_positions=[OpenPosition("GBP/USD", 1, 0.3)])
    g = gate0(acc)
    assert g.b_day == pytest.approx(1.0 - 0.4 - 0.33)


def test_correlation_cap():
    acc = Account(open_positions=[OpenPosition("EUR/USD", 1, 0.5)])
    assert corr_headroom(acc, "EUR/CHF", 1) == pytest.approx(0.25)    # EUR long exposure already 0.5
    assert corr_headroom(acc, "USD/JPY", 1) == pytest.approx(0.75)    # buying USD: no same-sign USD exposure


def test_hard_skips():
    ev = [Event("CHF", "CB", berlin_dt(D, "09:30"))]
    assert "SKIP_CHF" in hard_skips("EUR/CHF", 1, D, ev, set(), False, True)
    assert "SKIP_JPY" in hard_skips("USD/JPY", 1, D, [], set(), True, True)       # JPY short + intervention proxy
    assert "SKIP_JPY" not in hard_skips("USD/JPY", -1, D, [], set(), True, True)
    assert "HOLIDAY" in hard_skips("EUR/USD", 1, pd.Timestamp("2026-12-28").date(), [], set(), False, True)


# ------------------------------------------------------------------ macro

def full_inputs(**kw):
    base = dict(cb_decision="hold", y2_change_20d_bp=Obs(0.0), cpi_latest=Obs(2.0), cpi_prior=Obs(2.0),
                pmi=Obs(50.0), cot_pct=Obs(50.0))
    base.update(kw)
    return CurrencyInputs(**base)


def test_missing_factor_blocks_currency_no_imputation():
    cs = score_currency("EUR", full_inputs(cpi_latest=None), "NEUTRAL")
    assert cs.blocked and "INF" in cs.missing and cs.score is None


def test_forecast_value_not_scored():
    cs = score_currency("EUR", full_inputs(pmi=Obs(55.0, status="F")), "NEUTRAL")
    assert cs.blocked and "GRO" in cs.missing


def test_tier_boundaries():
    assert tier(0.75) == "SKIP" and tier(0.76) == "WATCH" and tier(1.75) == "STRONG WATCH"
    assert tier(1.76) == "A" and tier(2.50) == "A" and tier(2.51) == "A+"


def test_eurAUD_leg_rule():
    sc = {"EUR": score_currency("EUR", full_inputs(cb_decision="hike", y2_change_20d_bp=Obs(20)), "NEUTRAL"),
          "AUD": score_currency("AUD", full_inputs(cb_decision="hold"), "NEUTRAL")}
    ps = pair_score("EUR/AUD", sc)
    assert ps.direction == 1 and ps.code == "SKIP_EURAUD_LEG"       # AUD score is 0, not < 0


def test_replay_renormalises_without_pmi():
    cs = score_currency("USD", full_inputs(cb_decision="hike", pmi=None), "NEUTRAL", replay=True, pmi_available=False)
    assert cs.score == pytest.approx(0.25 * 2 / 0.85, abs=1e-4)


# ------------------------------------------------------------------ indicators / time

def test_swing_exists_only_after_right_hand_confirmation():
    idx = pd.date_range("2026-02-10 10:00", periods=5, freq="15min", tz="UTC")
    df = with_close_time(pd.DataFrame({"open": 1, "high": [1, 2, 5, 2, 1], "low": 0.5, "close": 1}, index=idx), "M15")
    sw = [s for s in swings(df) if s.kind == "high"]
    assert len(sw) == 1 and sw[0].confirmed_at == idx[4] + pd.Timedelta(minutes=15)


def test_atr_wilder_seed_and_recursion():
    idx = pd.date_range("2026-01-01", periods=16, freq="h", tz="UTC")
    df = pd.DataFrame({"open": 1.0, "high": 1.0 + 0.001 * pd.Series(range(1, 17), index=idx), "low": 1.0, "close": 1.0}, index=idx)
    a = atr_wilder(df)
    assert a.iloc[13] == pytest.approx(sum(0.001 * i for i in range(1, 15)) / 14)
    assert a.iloc[14] == pytest.approx((13 * a.iloc[13] + 0.015) / 14)


def test_d1_boundary_is_new_york_17_during_dst_mismatch():
    # 10 Mar 2026: US already on DST (NY = UTC-4), EU not yet -> NY 17:00 = 21:00 UTC
    idx = pd.date_range("2026-03-09 00:00", "2026-03-11 00:00", freq="h", tz="UTC", inclusive="left")
    h1 = with_close_time(pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx), "H1")
    d1 = resample_ny(h1, "D1")
    assert (d1["close_time"].dt.hour == 21).all()


def test_order_endpoints_blocked():
    c = CapitalClient("k", "u", "p")
    for method, path in [("POST", "/api/v1/positions"), ("POST", "/api/v1/workingorders"), ("DELETE", "/api/v1/positions/1"),
                         ("PUT", "/api/v1/accounts/preferences")]:
        with pytest.raises(OrderEndpointBlocked):
            c._request(method, path)
    # sentiment is read-only and allowed; writes on the same route stay blocked
    assert c._allowed("GET", "/api/v1/clientsentiment") and c._allowed("GET", "/api/v1/clientsentiment/EURUSD")
    for method in ("POST", "PUT", "DELETE"):
        assert not c._allowed(method, "/api/v1/clientsentiment")


def test_sentiment_log_append(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("sentiment_log", "tools/sentiment_log.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    class Fake:
        def client_sentiment(self, epics):
            return {e: 61.5 for e in epics[:3]}

        def snapshots(self, epics):
            return {"EURUSD": (1.1, 1.1001)}
    now = pd.Timestamp("2026-12-18 09:07", tz="UTC")
    df = m.rows(Fake(), now)
    assert list(df.epic) == m.EPICS[:3] and df.long_pct.eq(61.5).all() and df.bid.iloc[0] == 1.1
    f = m.append(df, tmp_path, now)
    m.append(df, tmp_path, now)                       # same hour twice -> no duplicates
    assert len(pd.read_csv(f)) == 3 and f.name == "2026-12.csv"
    assert m.from_one_secret("k1\n me@x.com \n\npw\n") == {"CAPITAL_API_KEY": "k1", "CAPITAL_IDENTIFIER": "me@x.com",
                                                          "CAPITAL_PASSWORD": "pw"}
    assert m.from_one_secret("k1\nme@x.com\npw\nlive")["CAPITAL_DEMO"] == "false"
    assert m.from_one_secret("k\ne\np\nencrypted\nLIVE") == {"CAPITAL_API_KEY": "k", "CAPITAL_IDENTIFIER": "e",
                                                             "CAPITAL_PASSWORD": "p", "CAPITAL_DEMO": "false",
                                                             "CAPITAL_ENCRYPTED": "true"}
    assert m.from_one_secret("only one line") == {}
    toml = '[capital]\napi_key = "AbC123"\nidentifier = "me@x.com"\npassword = "pw"\ndemo = false\nencrypted = true\n'
    assert m.from_one_secret(toml) == {"CAPITAL_API_KEY": "AbC123", "CAPITAL_IDENTIFIER": "me@x.com",
                                       "CAPITAL_PASSWORD": "pw", "CAPITAL_DEMO": "false", "CAPITAL_ENCRYPTED": "true"}
    assert m.from_one_secret('[capital.com]\napi_key = "k"\nidentifier = "e"\npassword = "p"')["CAPITAL_API_KEY"] == "k"
    assert m.from_one_secret('"k"\n"e"\n"p"')["CAPITAL_API_KEY"] == "k"
    for k in ("CAPITAL_API_KEY", "CAPITAL_IDENTIFIER", "CAPITAL_PASSWORD", "CAPITAL_ALL"):
        monkeypatch.delenv(k, raising=False)
    m.main()                                          # no secrets -> logs nothing, no error


# ------------------------------------------------------------------ daily plan / orchestrator

def test_daily_plan_and_evaluate_on_demo_market():
    from fxsignal.signal import MacroInputs, daily_plan, evaluate, inspect
    from fxsignal.synth import demo_data
    data = demo_data()
    strong = full_inputs(cb_decision="hike", y2_change_20d_bp=Obs(20), pmi=Obs(54), cpi_latest=Obs(2.6), cpi_prior=Obs(2.4))
    weak = full_inputs(cb_decision="cut", y2_change_20d_bp=Obs(-20), pmi=Obs(46), cpi_latest=Obs(1.2), cpi_prior=Obs(1.5))
    cur = {c: full_inputs() for c in ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]}
    cur["EUR"], cur["USD"] = strong, weak
    macro = MacroInputs(cur, {c: 0.0 for c in cur}, vix_close=18, vix_5d_change=0.0)
    plan = daily_plan(D, data, macro, [], set(), Account())
    eu = plan["plans"]["EUR/USD"]
    assert eu.direction == 1 and eu.tier == "A+"
    for p in plan["plans"].values():                  # eligibility == no reason codes (execute universe)
        assert p.eligible == (p.universe == "Execute" and not p.codes)
    out = evaluate(berlin_dt(D, "15:01"), data, macro, [], set(), Account())
    assert "plan" in out and isinstance(out["signals"], list)
    rep = inspect("EUR/USD", 1, berlin_dt(D, "15:00") + pd.Timedelta(seconds=30), data, Account(), [])
    assert rep["status"] == "EXECUTABLE" and rep["pool"] == "ASIAN_LOW" and rep["diagnostic"]
    late = inspect("EUR/USD", 1, berlin_dt(D, "15:05"), data, Account(), [])
    assert late["status"] == "EXPIRED"                 # older than next M5 open + 60 s


def test_capital_candles_adapts_to_max_daterange():
    """Simulated server that rejects spans > 1 day: client halves the span and still returns every candle."""
    import requests as rq
    c = CapitalClient("k", "u", "p")
    calls = []

    class R:
        def __init__(self, j): self._j = j
        def json(self): return self._j

    def fake(method, path, params=None, **kw):
        a, b = pd.Timestamp(params["from"], tz="UTC"), pd.Timestamp(params["to"], tz="UTC")
        calls.append((a, b))
        if b - a > pd.Timedelta(days=1):
            raise rq.HTTPError('400 on GET: {"errorCode":"error.invalid.max.daterange"}')
        idx = pd.date_range(a, b, freq="5min", inclusive="left")
        px = {"bid": 1.1, "ask": 1.1001}
        return R({"prices": [{"snapshotTimeUTC": t.strftime("%Y-%m-%dT%H:%M:%S"), "openPrice": px, "highPrice": px,
                              "lowPrice": px, "closePrice": px} for t in idx]})

    c._request = fake
    s, e = pd.Timestamp("2026-12-01", tz="UTC"), pd.Timestamp("2026-12-05", tz="UTC")
    df = c.candles("EUR/USD", "M5", s, e)
    assert len(df) == 4 * 288 and df.index[0] == s and df.index[-1] == e - pd.Timedelta(minutes=5)
    assert all(b - a <= pd.Timedelta(days=1) for a, b in calls[-3:])


def test_capital_candles_skips_empty_weekend_window():
    import requests as rq
    c = CapitalClient("k", "u", "p")

    class R:
        def __init__(self, j): self._j = j
        def json(self): return self._j

    def fake(method, path, params=None, **kw):
        a = pd.Timestamp(params["from"], tz="UTC")
        if a.dayofweek >= 5:   # Saturday window: Capital.com answers 404 error.prices.not-found
            raise rq.HTTPError('404 on GET: {"errorCode":"error.prices.not-found"}')
        px = {"bid": 1.1, "ask": 1.1001}
        return R({"prices": [{"snapshotTimeUTC": a.strftime("%Y-%m-%dT%H:%M:%S"), "openPrice": px, "highPrice": px,
                              "lowPrice": px, "closePrice": px}]})

    c._request = fake
    df = c.candles("EUR/USD", "H1", pd.Timestamp("2026-12-04 21:00", tz="UTC"), pd.Timestamp("2026-12-05 12:00", tz="UTC"))
    assert len(df) == 1
