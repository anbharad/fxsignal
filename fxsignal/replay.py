"""Phase 0A replay: the unchanged v11.1 entry engine + §10–§12 checks on historical Dukascopy M5 bid/ask.

Technical-only. The macro layer (§2–§4 tiers, direction) is NOT applied: every pair is replayed in BOTH directions
every day, and the price-only daily gates (§5 HTF, §5A freshness without F3, §7 market confirmation, §8A hard
skips without an event calendar) are recorded per pair/day/direction so they can be applied as filters afterwards.

No look-ahead: for day D the engine sees exactly what live would see — the same history windows as the live
Capital.com cache (M5 32d, M15 12d, H1 130d) cut at each event's close time inside the engine. Trades are
simulated on bid/ask M5 candles after the order time only.

Simplifications (documented in the report):
- no Tier-1 event blackout (no historical calendar yet) -> EVENT check always passes
- account fixed (no Gate 0 drawdown regime, no budgets binding) -> each trade is measured in R
- F3 (rates divergence) cannot be computed without historical 2Y yields -> freshness evaluated on F1,F2,F4,F5
- stop and target hit in the same M5 candle -> counted as stop (conservative)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .daily import freshness, htf_gate, jpy_intervention_proxy, market_confirmation, strength_table, structure_state
from .engine import EXECUTABLE, Engine
from .params import P, pip_size
from .risk import Account, Instrument, make_check
from .signal import USD_PAIRS, PairData, conv_to_eur, median_spread_from_m5
from .timeutil import berlin_dt

PAIRS = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF", "EUR/CHF", "EUR/AUD"]   # data needed
ENGINE_PAIRS = list(P["universe_execute"])        # AUD/USD is Observe-only (no windows) -> strength input only
HIST = {"m5": pd.Timedelta(days=32), "m15": pd.Timedelta(days=12), "h1": pd.Timedelta(days=130)}


# ------------------------------------------------------------------ data

def load_m5(data_dir: str | Path, pair: str) -> pd.DataFrame:
    files = sorted(Path(data_dir).glob(f"{pair.replace('/', '')}_M5_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no M5 parquet for {pair} in {data_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = pd.DatetimeIndex(df.index, name="open_time").tz_convert("UTC")
    return df


def resample(m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    g = m5.groupby(m5.index.floor(rule))
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "bid_open": g["bid_open"].first(), "ask_open": g["ask_open"].first()})
    out.index.name = "open_time"
    return out


@dataclass
class Hist:
    m5: pd.DataFrame
    m15: pd.DataFrame
    h1: pd.DataFrame

    def window(self, now: pd.Timestamp) -> PairData:
        def cut(df, span):
            return df[(df.index >= now - span) & (df.index < now)]
        return PairData(cut(self.m5, HIST["m5"]), cut(self.m15, HIST["m15"]), cut(self.h1, HIST["h1"]))


def load_all(data_dir: str | Path, pairs=PAIRS) -> dict[str, Hist]:
    out = {}
    for p in pairs:
        m5 = load_m5(data_dir, p)
        out[p] = Hist(m5, resample(m5, "15min"), resample(m5, "1h"))
    return out


# ------------------------------------------------------------------ daily price-only gates

def daily_gates(d: date, hist: dict[str, Hist]) -> dict:
    """§5 HTF, §5A freshness (F3 unknown), §7 market confirmation, JPY intervention proxy, holiday window —
    per (pair, direction), from data available at 06:45 Berlin."""
    t0645 = berlin_dt(d, "06:45")
    win = {p: h.window(t0645) for p, h in hist.items()}
    d1c = {p: win[p].frames(t0645, short=False).d1["close"] for p in USD_PAIRS}
    strength = strength_table(d1c)
    jpy_int = jpy_intervention_proxy(win["USD/JPY"].frames(t0645, False).d1)
    holiday = (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2)
    out = {}
    for p in hist:
        fr = win[p].frames(t0645, short=False)
        d1s, h4s = structure_state(fr.d1), structure_state(fr.h4)
        for direction in (1, -1):
            fz = freshness(direction, fr.d1, fr.h4, fr.w1, 0.0)
            flags = dict(fz.flags)
            flags["F3"] = 0                                   # unknown in 0A (optimistic)
            fresh_n = sum(flags.values())
            b, q = p.split("/")
            jpy_short = (q == "JPY" and direction > 0) or (b == "JPY" and direction < 0)
            out[(p, direction)] = {
                "htf": htf_gate(direction, d1s, h4s), "d1_state": d1s, "h4_state": h4s,
                "fresh_n_ex_f3": fresh_n, "fresh_pass": fresh_n < P["P27_fresh_fail_count"],
                "market": market_confirmation(p, direction, strength),
                "skip_jpy": bool("JPY" in (b, q) and jpy_short and jpy_int), "holiday": holiday,
            }
    return out


# ------------------------------------------------------------------ trade simulation (real price space)

def simulate(m5: pd.DataFrame, direction: int, order_time: pd.Timestamp, sl: float, tp: float,
             hard_exit: pd.Timestamp, slip: float = 0.0) -> Optional[dict]:
    """Entry at the order-time M5 open (ask for long, bid for short). Exits on the opposite side.
    Stop and target in the same candle -> stop. Hard exit at the first M5 open >= hard_exit."""
    if order_time not in m5.index:
        return None
    bar = m5.loc[order_time]
    entry = (bar["ask_open"] + slip) if direction > 0 else (bar["bid_open"] - slip)
    risk = (entry - sl) * direction
    if risk <= 0:
        return None
    path = m5[(m5.index >= order_time)]
    exit_px, exit_t, how = None, None, None
    for t, r in path.iterrows():
        if t >= hard_exit:
            exit_px, exit_t, how = (r["bid_open"] if direction > 0 else r["ask_open"]), t, "HARD_EXIT"
            break
        lo, hi = (r["bid_low"], r["bid_high"]) if direction > 0 else (r["ask_low"], r["ask_high"])
        op = r["bid_open"] if direction > 0 else r["ask_open"]
        if direction > 0:
            if op <= sl and t > order_time:
                exit_px, exit_t, how = op - slip, t, "SL_GAP"
                break
            if lo <= sl:
                exit_px, exit_t, how = sl - slip, t, "SL"
                break
            if hi >= tp:
                exit_px, exit_t, how = tp, t, "TP"
                break
        else:
            if op >= sl and t > order_time:
                exit_px, exit_t, how = op + slip, t, "SL_GAP"
                break
            if hi >= sl:
                exit_px, exit_t, how = sl + slip, t, "SL"
                break
            if lo <= tp:
                exit_px, exit_t, how = tp, t, "TP"
                break
    if exit_px is None:                                   # data ended: close at last candle
        last = path.iloc[-1]
        exit_px, exit_t, how = (last["bid_close"] if direction > 0 else last["ask_close"]), path.index[-1], "DATA_END"
    r_mult = (exit_px - entry) * direction / risk
    held = path[path.index <= exit_t]
    day = path[path.index < hard_exit]
    def exc(df):
        if df.empty:
            return None, None
        if direction > 0:
            return (df["bid_high"].max() - entry) / risk, (entry - df["bid_low"].min()) / risk
        return (entry - df["ask_low"].min()) / risk, (df["ask_high"].max() - entry) / risk
    mfe, mae = exc(held)
    mfe_day, mae_day = exc(day)
    return {"entry": float(entry), "exit": float(exit_px), "exit_time": exit_t, "exit_how": how, "r": float(r_mult),
            "risk_price": float(risk), "mfe_r": mfe, "mae_r": mae, "mfe_day_r": mfe_day, "mae_day_r": mae_day}


# ------------------------------------------------------------------ one pair-day-direction

def run_one(pair: str, d: date, direction: int, hist: dict[str, Hist], slip_pips: Optional[float] = None) -> list[dict]:
    hard_exit = berlin_dt(d, P["P12_hard_exit"])
    now = hard_exit
    data = {p: h.window(now + pd.Timedelta(minutes=5)) for p, h in hist.items()}
    acc = Account(balance=10000.0, equity=10000.0, equity_high=10000.0, start_day_equity=10000.0,
                  start_week_equity=10000.0)
    m5w = data[pair].m5

    def quote(t):
        if t in m5w.index:
            r = m5w.loc[t]
            return float(r["bid_open"]), float(r["ask_open"])
        raise LookupError("no quote")

    check = make_check(pair, direction, "A", acc, [], quote, median_spread_from_m5(data), conv_to_eur(data, now),
                       Instrument())
    setups = Engine(pair, d, data[pair].frames(now, direction < 0), check, now).run()
    if slip_pips is None:
        slip_pips = P["P32_slippage_pips"].get(pair, 0.5)
    rows = []
    for s in setups:
        reason = next((e.get("reason") for e in reversed(s.log) if e.get("reason")), None)
        states = [e["to"] for e in s.log]
        ev = s.ev
        obj = ev.get("objective")
        row = {"pair": pair, "date": d, "direction": direction, "setup_id": s.setup_id, "state": s.state,
               "code": s.code, "reason": reason, "window_start": s.window[1], "scan_open": s.window[0],
               "pool": ev.get("pool"), "opp_sweep": bool(reason and reason.startswith("opposite-side sweep")),
               "reached": "RETEST" if "RETEST ACTIVE" in states else "TRIGGER" if "TRIGGER CONFIRMED" in states
               else "BOS" if ev.get("bos_time") is not None else "SWEEP" if ev.get("pool") else "NONE",
               "sweep_time": ev.get("sweep_time"), "bos_time": ev.get("bos_time"), "touch_time": ev.get("touch_time"),
               "conf_time": ev.get("conf_time"), "end_time": s.log[-1]["time"],
               "disp_body_atr": ev.get("displacement_body_atr"), "fvg_size_atr": ev.get("fvg_size_atr"),
               "retest_depth_pct": ev.get("retest_depth_pct"), "objective_kind": obj[0] if obj else None,
               "rr": ev.get("rr"), "entry_grade": ev.get("entry_grade"), "stop_pips": ev.get("stop_pips"),
               "sl_floor": ev.get("sl_floor_applied"), "spread": ev.get("spread"), "order_time": None,
               "hypothetical": False}
        if s.state == EXECUTABLE or (s.state == "REJECTED" and ev.get("sl") is not None and ev.get("tp") is not None):
            ot = s.log[-1].get("order_time") or s.log[-1]["time"]
            sl_l, tp_l = ev["sl"], ev["tp"]
            sl, tp = (sl_l, tp_l) if direction > 0 else (-sl_l, -tp_l)
            tr = simulate(hist[pair].m5, direction, ot, sl, tp, hard_exit, slip_pips * pip_size(pair))
            row.update(order_time=ot, sl=sl, tp=tp, hypothetical=s.state != EXECUTABLE, **(tr or {}))
        rows.append(row)
    return rows


def trading_days(start: str, end: str) -> list[date]:
    return [x.date() for x in pd.bdate_range(start, end)]


def run_range(hist: dict[str, Hist], start: str, end: str, pairs=ENGINE_PAIRS, slip_pips: float = 0.0,
              progress: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    setups, gates = [], []
    days = trading_days(start, end)
    for k, d in enumerate(days):
        if progress and k % 20 == 0:
            print(f"{d} ({k}/{len(days)})", flush=True)
        g = daily_gates(d, hist)
        for (p, direction), v in g.items():
            if p in pairs:
                gates.append({"pair": p, "date": d, "direction": direction, **v})
        for p in pairs:
            for direction in (1, -1):
                setups += run_one(p, d, direction, hist, slip_pips)
    return pd.DataFrame(setups), pd.DataFrame(gates)
