"""Orchestrator: 06:45 daily plan (§1–§8A, §13) + entry engine for primary/backup + §28 signal report.

Same code path for live on-demand use and replay: everything is a function of (data, inputs, now).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Callable, Optional

import pandas as pd

from .candles import closed_before, mirror, resample_ny, with_close_time
from .daily import freshness, htf_gate, jpy_intervention_proxy, market_confirmation, strength_table, structure_state
from .engine import TERMINAL, Engine
from .levels import DayFrames
from .macro import CurrencyInputs, Obs, pair_score, score_currency, vix_regime
from .params import CURRENCIES, P, split
from .risk import Account, Event, Instrument, gate0, hard_skips, make_check
from .timeutil import berlin_date, berlin_dt

USD_PAIRS = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF"]


@dataclass
class PairData:
    m5: pd.DataFrame     # with bid_open / ask_open
    m15: pd.DataFrame
    h1: pd.DataFrame

    def frames(self, upto: pd.Timestamp, short: bool) -> DayFrames:
        m5 = closed_before(with_close_time(self.m5, "M5"), upto)
        m15 = closed_before(with_close_time(self.m15, "M15"), upto)
        h1 = closed_before(with_close_time(self.h1, "H1"), upto)
        h4 = closed_before(resample_ny(h1, "H4"), upto)
        d1 = closed_before(resample_ny(h1, "D1"), upto)
        w1 = closed_before(resample_ny(h1, "W1"), upto)
        if short:
            m5, m15, h1, h4, d1, w1 = (mirror(x) for x in (m5, m15, h1, h4, d1, w1))
        return DayFrames(m5, m15, h1, h4, d1, w1)


@dataclass
class MacroInputs:
    currencies: dict                       # ccy -> CurrencyInputs
    y2_change_5d_bp: dict                  # ccy -> float | None (for freshness F3)
    vix_close: Optional[float]
    vix_5d_change: Optional[float]
    replay: bool = False
    pmi_available: bool = True


@dataclass
class PairPlan:
    pair: str
    universe: str
    score: Optional[float] = None
    direction: int = 0
    tier: str = "SKIP"
    htf: Optional[bool] = None
    d1_state: Optional[int] = None
    h4_state: Optional[int] = None
    fresh_count: Optional[int] = None
    fresh_flags: Optional[dict] = None
    market: Optional[bool] = None
    skips: list = field(default_factory=list)
    codes: list = field(default_factory=list)
    eligible: bool = False


def daily_plan(d: date, data: dict[str, PairData], macro: MacroInputs, events: list[Event],
               holidays: set, account: Account) -> dict:
    t0645 = berlin_dt(d, "06:45")
    regime = vix_regime(macro.vix_close, macro.vix_5d_change) if macro.vix_close is not None else None
    scores = {c: score_currency(c, macro.currencies.get(c, CurrencyInputs()), regime, macro.replay, macro.pmi_available)
              for c in CURRENCIES}
    # §7 strength from completed D1 at 06:45
    d1c = {}
    for p in USD_PAIRS:
        fr = data[p].frames(t0645, short=False)
        d1c[p] = fr.d1["close"]
    strength = strength_table(d1c)
    jpy_int = jpy_intervention_proxy(data["USD/JPY"].frames(t0645, False).d1)
    aud_audit_pass = not scores["AUD"].blocked
    g0 = gate0(account)
    plans: dict[str, PairPlan] = {}
    for pair in list(P["universe_execute"]) + list(P["universe_observe"]):
        uni = "Execute" if pair in P["universe_execute"] else "Observe"
        pp = PairPlan(pair, uni)
        ps = pair_score(pair, scores)
        pp.score, pp.direction, pp.tier = ps.score, ps.direction, ps.tier
        if ps.code:
            pp.codes.append(ps.code)
        if pair not in data or ps.direction == 0:
            plans[pair] = pp
            if ps.direction == 0 and "DATA" not in pp.codes:
                pp.codes.append("TIER")
            continue
        fr = data[pair].frames(t0645, short=False)
        pp.d1_state, pp.h4_state = structure_state(fr.d1), structure_state(fr.h4)
        pp.htf = htf_gate(pp.direction, pp.d1_state, pp.h4_state)
        b, q = split(pair)
        y5 = macro.y2_change_5d_bp
        rd = (y5.get(b) - y5.get(q)) if (y5.get(b) is not None and y5.get(q) is not None) else None
        fz = freshness(pp.direction, fr.d1, fr.h4, fr.w1, rd)
        pp.fresh_count, pp.fresh_flags = fz.count, fz.flags
        pp.market = market_confirmation(pair, pp.direction, strength)
        pp.skips = hard_skips(pair, pp.direction, d, events, holidays, jpy_int, aud_audit_pass)
        if pp.tier not in ("A", "A+"): pp.codes.append("TIER")
        if not pp.htf: pp.codes.append("HTF")
        if not fz.passed: pp.codes.append("FRESH")
        if not pp.market: pp.codes.append("MKT")
        pp.codes += pp.skips
        if pair in account.pairs_traded_today: pp.codes.append("PAIR_DONE")
        if not g0.passed: pp.codes.append("G0")
        pp.eligible = uni == "Execute" and not pp.codes
        plans[pair] = pp
    elig = sorted([p for p in plans.values() if p.eligible],
                  key=lambda p: (-abs(p.score), -_strength_gap(p, strength)))
    return {
        "date": d, "as_of": t0645, "vix_regime": regime,
        "currency_scores": {c: {"score": s.score, "factors": s.factors, "missing": s.missing} for c, s in scores.items()},
        "strength": strength, "gate0": g0, "plans": plans,
        "primary": elig[0].pair if elig else None, "backup": elig[1].pair if len(elig) > 1 else None,
    }


def _strength_gap(p: PairPlan, strength: pd.DataFrame) -> float:
    b, q = split(p.pair)
    return float(strength.loc[b, "composite"] - strength.loc[q, "composite"]) * p.direction


def median_spread_from_m5(data: dict[str, PairData]) -> Callable:
    """20-trading-day median spread (ask_open − bid_open) of M5 candles inside the same Berlin window (P19)."""
    def med(pair, window, t):
        m5 = data[pair].m5
        if "bid_open" not in m5:
            return None
        _, w_start, w_end = window
        d = berlin_date(t)
        start_hhmm, end_hhmm = w_start.tz_convert("Europe/Berlin").strftime("%H:%M"), w_end.tz_convert("Europe/Berlin").strftime("%H:%M")
        hist = m5[m5.index < berlin_dt(d, "00:00")]
        if hist.empty:
            return None
        local = hist.index.tz_convert("Europe/Berlin")
        hhmm = local.strftime("%H:%M")
        inwin = hist[(hhmm >= start_hhmm) & (hhmm < end_hhmm)]
        days = sorted(set(inwin.index.tz_convert("Europe/Berlin").date))[-P["P19_spread_days"]:]
        if len(days) < P["P19_spread_days"]:
            return None          # fail closed until 20 days of history exist
        sel = inwin[pd.Index(inwin.index.tz_convert("Europe/Berlin").date).isin(days)]
        return float((sel["ask_open"] - sel["bid_open"]).median())
    return med


def conv_to_eur(data: dict[str, PairData], t: pd.Timestamp) -> Callable:
    """Account-currency (EUR) value of 1 unit of quote currency, from mid closes at t."""
    def last(pair):
        m5 = with_close_time(data[pair].m5, "M5")
        m5 = m5[m5["close_time"] <= t]
        return float(m5["close"].iloc[-1]) if len(m5) else None

    def conv(qccy: str):
        eurusd = last("EUR/USD") if "EUR/USD" in data else None
        if qccy == "EUR":
            return 1.0
        if qccy == "USD":
            return 1 / eurusd if eurusd else None
        if qccy == "JPY":
            uj = last("USD/JPY") if "USD/JPY" in data else None
            return 1 / (eurusd * uj) if eurusd and uj else None
        if qccy == "CHF":
            ec = last("EUR/CHF") if "EUR/CHF" in data else None
            return 1 / ec if ec else None
        if qccy == "AUD":
            ea = last("EUR/AUD") if "EUR/AUD" in data else None
            return 1 / ea if ea else None
        return None
    return conv


def evaluate(now: pd.Timestamp, data: dict[str, PairData], macro: MacroInputs, events: list[Event],
             holidays: set, account: Account, live_quote: Optional[Callable] = None,
             instruments: Optional[dict] = None) -> dict:
    """Full on-demand evaluation at `now`."""
    d = berlin_date(now)
    plan = daily_plan(d, data, macro, events, holidays, account)
    out = {"plan": plan, "signals": []}
    if now < berlin_dt(d, "06:45"):
        out["note"] = "Before 06:45 Berlin: daily plan not final."
    med = median_spread_from_m5(data)
    for role in ("primary", "backup"):
        pair = plan[role]
        if not pair:
            continue
        pp = plan["plans"][pair]
        short = pp.direction < 0

        def quote(t, pair=pair):
            m5 = data[pair].m5
            if t in m5.index and "bid_open" in m5:
                r = m5.loc[t]
                return float(r["bid_open"]), float(r["ask_open"])
            if live_quote:
                b, a, _ = live_quote(pair)
                return b, a
            raise LookupError("no quote")

        check = make_check(pair, pp.direction, pp.tier, account, events, quote, med, conv_to_eur(data, now),
                           (instruments or {}).get(pair, Instrument()))
        eng = Engine(pair, d, data[pair].frames(now, short), check, now)
        setups = eng.run()
        out["signals"].append(report(role, pp, setups, short, now, plan))
    return out


def inspect(pair: str, direction: int, now: pd.Timestamp, data: dict[str, PairData], account: Account,
            events: list[Event], setup_tier: str = "A", live_quote: Optional[Callable] = None,
            instrument: Optional[Instrument] = None) -> dict:
    """Diagnostic run of the entry engine for any pair/direction, ignoring the 06:45 gates. NOT a signal."""
    d = berlin_date(now)
    short = direction < 0

    def quote(t):
        m5 = data[pair].m5
        if t in m5.index and "bid_open" in m5:
            r = m5.loc[t]
            return float(r["bid_open"]), float(r["ask_open"])
        if live_quote:
            b, a, _ = live_quote(pair)
            return b, a
        raise LookupError("no quote")

    check = make_check(pair, direction, setup_tier, account, events, quote, median_spread_from_m5(data),
                       conv_to_eur(data, now), instrument or Instrument())
    setups = Engine(pair, d, data[pair].frames(now, short), check, now).run()
    pp = PairPlan(pair, "Inspect", direction=direction, tier=setup_tier)
    rep = report("inspect", pp, setups, short, now, {})
    rep["diagnostic"] = True
    rep["all_setups"] = [{"setup_id": s.setup_id, "state": s.state, "code": s.code} for s in setups]
    return rep


def _real(x, short):
    return None if x is None else (-x if short else x)


SHORT_NAMES = {"PDL": "PDH", "PWL": "PWH", "ASIAN": "ASIAN_HIGH", "H1_SWING": "H1_SWING_HIGH", "EQUAL": "EQUAL_HIGHS",
               "PDH": "PDL", "PWH": "PWL", "ASIAN_HIGH": "ASIAN_LOW", "LONDON_HIGH": "LONDON_LOW",
               "H1_SWING_HIGH": "H1_SWING_LOW", "H4_SWING_HIGH": "H4_SWING_LOW", "EQUAL_HIGHS": "EQUAL_LOWS"}
LONG_NAMES = {"ASIAN": "ASIAN_LOW", "H1_SWING": "H1_SWING_LOW", "EQUAL": "EQUAL_LOWS"}


def _name(kind, short):
    if kind is None:
        return None
    return SHORT_NAMES.get(kind, kind) if short else LONG_NAMES.get(kind, kind)


def report(role: str, pp: PairPlan, setups: list, short: bool, now: pd.Timestamp, plan: dict) -> dict:
    """§28 one-page manual signal report for the latest setup of a pair. Prices converted back to real space."""
    s = setups[-1] if setups else None
    rep = {"role": role, "pair": pp.pair, "direction": "SHORT" if short else "LONG", "tier": pp.tier,
           "pair_score": pp.score, "htf": pp.htf, "fresh_count": pp.fresh_count, "market": pp.market,
           "generated_at": now, "mode": "PAPER", "parameter_set": P["parameter_set"], "p_hash": P["_hash"]}
    if s is None:
        rep.update(status="WAIT", reason="scan not open yet")
        return rep
    ev = s.ev
    rep.update(setup_id=s.setup_id, state=s.state, code=s.code,
               pool=_name(ev.get("pool"), short), pool_level=_real(ev.get("pool_level"), short),
               sweep_time=ev.get("sweep_time"), sweep_extreme=_real(ev.get("sweep_extreme"), short),
               bos_level=_real(ev.get("bos_level"), short), bos_time=ev.get("bos_time"),
               displacement_body_atr=ev.get("displacement_body_atr"),
               fvg=None if "fvg_lower" not in ev else sorted([_real(ev["fvg_lower"], short), _real(ev["fvg_upper"], short)]),
               fvg_ce=_real(ev.get("fvg_ce"), short),
               objective=None if not ev.get("objective") else (_name(ev["objective"][0], short), _real(ev["objective"][1], short)),
               touch_time=ev.get("touch_time"), conf_time=ev.get("conf_time"),
               entry_ref=_real(ev.get("entry_ref"), short), sl=_real(ev.get("sl"), short), tp=_real(ev.get("tp"), short),
               rr=ev.get("rr"), entry_grade=ev.get("entry_grade"), risk_pct=ev.get("risk_pct"),
               units=ev.get("units"), stop_pips=ev.get("stop_pips"), checks=ev.get("checks"),
               state_log=[{k: (v if k not in ("time",) else v) for k, v in e.items()} for e in s.log])
    if s.state == "EXECUTABLE":
        valid_until = s.log[-1]["time"] + pd.Timedelta(seconds=60)
        rep["valid_until"] = valid_until
        rep["status"] = "EXECUTABLE" if now <= valid_until else "EXPIRED"
        if now > valid_until:
            rep["reason"] = "confirmation passed; signal older than next M5 open + 60 s"
    elif s.state in TERMINAL:
        rep["status"] = s.state
    else:
        rep["status"] = "WAIT"
        rep["next_required"] = {"WAITING FOR PRICE": "sweep of an eligible pool",
                                "ARMED": f"M15 close beyond BOS level {_real(ev.get('bos_level'), short)} with displacement + FVG",
                                "TRIGGER CONFIRMED": "M5 touch of the FVG",
                                "RETEST ACTIVE": "M5 close beyond the retest candle high"}.get(s.state)
    return rep
