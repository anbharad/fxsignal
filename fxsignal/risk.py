"""Capital protection and execution checks: Gate 0 (§0), hard skips (§8A), §10 checks, §10A grade, §11 stop/size,
§12 target/R:R/no-chase. Prices inside checks are in LONG space (mirrored for SHORT)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Optional

import pandas as pd

from .params import P, pip_size, split
from .timeutil import berlin_date, berlin_dt


# ---------------------------------------------------------------- account / Gate 0

@dataclass
class OpenPosition:
    pair: str
    direction: int
    risk_pct: float   # monetary stop risk as % of start-of-day equity


@dataclass
class Account:
    currency: str = "EUR"
    balance: float = 1500.0
    equity: float = 1500.0
    equity_high: float = 1500.0
    start_day_equity: float = 1500.0
    start_week_equity: float = 1500.0
    realized_today_pct: float = 0.0     # net realized P&L today, % of start-day equity
    realized_week_pct: float = 0.0      # net realized P&L this week, % of start-week equity
    losses_today: int = 0
    trades_today: int = 0
    pairs_traded_today: list = field(default_factory=list)
    open_positions: list = field(default_factory=list)
    cost_reserve_pct: float = 0.0       # estimated execution-cost reserve (open decision: needs cost data)
    dd_reduced_active: bool = False     # carried from journal: reduced regime persists until DD <= 2%


@dataclass
class Gate0:
    checks: dict
    drawdown_pct: float
    regime: str          # NORMAL / REDUCED / HALT
    b_day: float
    b_week: float
    open_risk: float

    @property
    def passed(self) -> bool:
        return all(v in ("PASS", "REDUCED") for v in self.checks.values())


def gate0(acc: Account) -> Gate0:
    dd = 100 * (acc.equity_high - acc.equity) / acc.equity_high if acc.equity_high > 0 else 0.0
    if dd >= P["P25_dd_halt"]:
        regime = "HALT"
    elif dd >= P["P25_dd_reduce"] or (acc.dd_reduced_active and dd > P["P25_dd_recover"]):
        regime = "REDUCED"
    else:
        regime = "NORMAL"
    open_risk = P["P24_open_risk_buffer"] * sum(p.risk_pct for p in acc.open_positions)
    loss_day = -min(0.0, acc.realized_today_pct)
    loss_week = -min(0.0, acc.realized_week_pct)
    b_day = P["P22_max_daily_loss"] - loss_day - open_risk - acc.cost_reserve_pct
    b_week = P["P22_max_weekly_loss"] - loss_week - open_risk - acc.cost_reserve_pct
    mn = P["P21_risk_min"]
    c = {
        "daily_loss": "PASS" if loss_day < P["P22_max_daily_loss"] else "FAIL",
        "weekly_loss": "PASS" if loss_week < P["P22_max_weekly_loss"] else "FAIL",
        "drawdown": {"NORMAL": "PASS", "REDUCED": "REDUCED", "HALT": "HALT"}[regime],
        "two_loss_stop": "PASS" if acc.losses_today < P["P22_max_losses_day"] else "FAIL",
        "trade_count": "PASS" if acc.trades_today < P["P22_max_trades_day"] else "FAIL",
        "daily_budget": "PASS" if b_day >= mn else "FAIL",
        "weekly_budget": "PASS" if b_week >= mn else "FAIL",
    }
    return Gate0(c, round(dd, 3), regime, round(b_day, 4), round(b_week, 4), round(open_risk, 4))


def corr_headroom(acc: Account, pair: str, direction: int) -> float:
    """§11C: same-sign currency exposure cap. Each position: +risk on currency bought, -risk on currency sold."""
    expo: dict[str, float] = {}
    for p in acc.open_positions:
        b, q = split(p.pair)
        buy, sell = (b, q) if p.direction > 0 else (q, b)
        expo[buy] = expo.get(buy, 0) + p.risk_pct
        expo[sell] = expo.get(sell, 0) - p.risk_pct
    b, q = split(pair)
    buy, sell = (b, q) if direction > 0 else (q, b)
    cap = P["P23_corr_cap"]
    return min(cap - max(0.0, expo.get(buy, 0)), cap - max(0.0, -expo.get(sell, 0)))


# ---------------------------------------------------------------- §8A hard skips (06:45 and at order)

@dataclass
class Event:
    currency: str
    kind: str              # CB, CPI, LABOUR, GDP (Tier-1). Anything else is Tier-2 and ignored here.
    time_utc: pd.Timestamp


def hard_skips(pair: str, direction: int, d: date, events: list[Event], holidays: set[tuple[date, str]],
               jpy_intervention: bool, aud_audit_pass: bool) -> list[str]:
    b, q = split(pair)
    ccys = {b, q}
    codes = []
    today = [e for e in events if berlin_date(e.time_utc) == d]
    if "CHF" in ccys and any(e.currency == "CHF" and e.kind in ("CB", "CPI") for e in today):
        codes.append("SKIP_CHF")
    if "JPY" in ccys:
        if any(e.currency == "JPY" and e.kind == "CB" for e in today):
            codes.append("SKIP_JPY")
        jpy_short = (q == "JPY" and direction > 0) or (b == "JPY" and direction < 0)
        if jpy_short and jpy_intervention:
            codes.append("SKIP_JPY")
    if pair == "EUR/AUD":
        if any(e.currency == "AUD" and e.kind == "CB" for e in today) or not aud_audit_pass:
            codes.append("SKIP_AUD")
    market = {"USD": "US", "GBP": "UK", "EUR": "TARGET2", "JPY": "JP", "CHF": "CH", "AUD": "AU"}
    if any((d, market[c]) in holidays for c in ccys) or (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
        codes.append("HOLIDAY")
    return sorted(set(codes))


def event_blocked(pair: str, order_time: pd.Timestamp, events: list[Event], hard_exit: pd.Timestamp) -> bool:
    b, q = split(pair)
    lo = order_time - pd.Timedelta(minutes=P["P20_event_pre_min"])
    return any(e.currency in (b, q) and lo <= e.time_utc <= hard_exit for e in events)


# ---------------------------------------------------------------- §10–§12 checks at M5 confirmation

QuoteFn = Callable[[pd.Timestamp], tuple[float, float]]          # (bid, ask) in REAL prices at time t
MedianSpreadFn = Callable[[str, tuple, pd.Timestamp], Optional[float]]
ConvFn = Callable[[str], Optional[float]]                        # account-ccy value of 1 unit of quote ccy


@dataclass
class Instrument:
    min_units: float = 1.0
    unit_step: float = 1.0


def make_check(pair: str, direction: int, setup_tier: str, acc: Account, events: list[Event],
               quote: QuoteFn, median_spread: MedianSpreadFn, conv: ConvFn, instr: Instrument):
    """Return the CheckFn the engine calls at M5 confirmation."""
    g0 = gate0(acc)
    hard_exit_cache = {}

    def check(ctx):
        s, t = ctx.setup, ctx.order_time
        d = berlin_date(t)
        hard_exit = hard_exit_cache.setdefault(d, berlin_dt(d, P["P12_hard_exit"]))
        latest = berlin_dt(d, P["P12_latest_order"])
        res: dict[str, str] = {}
        det: dict = {}
        bid, ask = quote(t)
        if direction < 0:                      # into long space
            bid, ask = -ask, -bid
        spread = ask - bid
        entry = ask
        det.update(entry_ref=entry, spread=spread, quote_time=t)
        _, w_start, w_end = ctx.window
        res["WINDOW"] = "PASS" if (w_start <= t < w_end and t < latest) else "FAIL"
        res["EVENT"] = "FAIL" if event_blocked(pair, t, events, hard_exit) else "PASS"
        med = median_spread(pair, ctx.window, t)
        det["median_spread_20d"] = med
        res["SPREAD"] = "FAIL" if (med is None or spread > P["P19_spread_mult"] * med) else "PASS"
        # §11A structural stop
        sl = s.sweep_extreme - (spread + P["P13_stop_buffer_atr_m15"] * ctx.atr_m15)
        floor_applied = False
        if entry - sl < P["P14_stop_floor_atr_h1"] * ctx.atr_h1:
            sl, floor_applied = entry - P["P14_stop_floor_atr_h1"] * ctx.atr_h1, True
        res["STOP_BOUNDS"] = "FAIL" if entry - sl > P["P14_stop_ceiling_atr_h1"] * ctx.atr_h1 else "PASS"
        det.update(sl=sl, sl_floor_applied=floor_applied)
        # §12A target
        obj = s.objective
        if obj is None or obj.price - entry <= spread:
            res["NO_TARGET"], tp, rr = "FAIL", None, None
        else:
            res["NO_TARGET"] = "PASS"
            tp = obj.price - P["P15_tp_offset_spreads"] * spread
            rr = (tp - entry) / (entry - sl) if entry > sl else None
        det.update(tp=tp, rr=None if rr is None else round(rr, 3))
        res["RR"] = "PASS" if (rr is not None and rr >= P["P16_min_rr"]) else "FAIL"
        # §12C no-chase
        lower, upper = s.fvg
        ce = (lower + upper) / 2
        r_ideal = ce - sl
        chase = (entry - ce > P["P18_nochase_r_ideal"] * r_ideal) or (tp is not None and entry - ce >= P["P18_nochase_progress"] * (tp - ce))
        res["CHASE"] = "FAIL" if chase else "PASS"
        det.update(ce=ce, r_ideal=r_ideal)
        # §10A grade
        grade = "A+" if (rr is not None and rr >= P["P17_aplus_rr"] and s.retest_low <= ce) else "A"
        det["entry_grade"] = grade
        # §11B risk tier and budgets
        if g0.regime == "REDUCED":
            tier_risk = P["P25_risk_reduced"]
        elif setup_tier == "A+" and grade == "A+":
            tier_risk = P["P21_risk_aplus"]
        else:
            tier_risk = P["P21_risk_standard"]
        head = corr_headroom(acc, pair, direction)
        r_next = min(tier_risk, g0.b_day, g0.b_week, head)
        det.update(tier_risk=tier_risk, b_day=g0.b_day, b_week=g0.b_week, corr_headroom=round(head, 4), r_next=round(r_next, 4))
        if r_next < P["P21_risk_min"]:
            binding = "CORR" if head == r_next else "BUDGET"
            res["BUDGET"] = "FAIL" if binding == "BUDGET" else "PASS"
            res["CORR"] = "FAIL" if binding == "CORR" else "PASS"
        else:
            res["BUDGET"] = res["CORR"] = "PASS"
        # §11B units (last)
        _, qccy = split(pair)
        c = conv(qccy)
        stop_dist = entry - sl
        units = 0
        if c and stop_dist > 0 and r_next > 0:
            max_risk = acc.balance * r_next / 100
            raw = max_risk / (stop_dist * c)
            units = math.floor(raw / instr.unit_step) * instr.unit_step
        actual_risk = units * stop_dist * (c or 0)
        det.update(units=units, risk_money=round(actual_risk, 2),
                   risk_pct=round(100 * actual_risk / acc.balance, 4) if acc.balance else None,
                   stop_pips=round(stop_dist / pip_size(pair), 1))
        res["SIZE"] = "PASS" if (units >= instr.min_units and actual_risk <= acc.balance * r_next / 100 + 1e-9) else "FAIL"
        res["G0"] = "PASS" if g0.passed else "FAIL"
        det["checks"] = res
        order = ["WINDOW", "EVENT", "SPREAD", "STOP_BOUNDS", "NO_TARGET", "RR", "CHASE", "BUDGET", "CORR", "SIZE", "G0"]
        first_fail = next((k for k in order if res[k] == "FAIL"), None)
        return first_fail is None, first_fail, det

    return check
