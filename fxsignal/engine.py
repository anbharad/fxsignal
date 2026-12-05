"""LS-FVG entry engine (spec §9, §8 windows).

Pure function of closed candles: given frames (mirrored for SHORT) and an evaluation time `now`, it replays the
day from scan open and returns every setup with its state log. Live on-demand use and historical replay call
the same code. Event order: candles processed by close time; at equal close times M15 before M5.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Optional

import pandas as pd

from .indicators import atr_asof, confirmed_by
from .levels import DayFrames, Level, nearest_objective, sell_side_pools, untouched_high, untouched_low
from .params import P
from .timeutil import berlin_dt

WAITING, ARMED, TRIGGER, RETEST = "WAITING FOR PRICE", "ARMED", "TRIGGER CONFIRMED", "RETEST ACTIVE"
EXECUTABLE, EXPIRED, INVALIDATED, REJECTED, MISSED = "EXECUTABLE", "EXPIRED", "INVALIDATED", "REJECTED", "MISSED"
TERMINAL = {EXECUTABLE, EXPIRED, INVALIDATED, REJECTED, MISSED}


@dataclass
class Setup:
    setup_id: str
    window: tuple
    state: str = WAITING
    code: Optional[str] = None
    log: list = field(default_factory=list)
    ev: dict = field(default_factory=dict)       # evidence (long space prices)
    # working fields
    pool: Optional[Level] = None
    breach_open: Optional[pd.Timestamp] = None
    sweep_extreme: Optional[float] = None
    sweep_extreme_time: Optional[pd.Timestamp] = None
    sweep_time: Optional[pd.Timestamp] = None
    bos_level: Optional[float] = None
    clock: int = 0
    bos_idx: Optional[int] = None
    bos_close: Optional[pd.Timestamp] = None
    pending_fvg: bool = False
    fvg: Optional[tuple] = None                  # (lower, upper)
    objective: Optional[Level] = None
    touch_time: Optional[pd.Timestamp] = None
    retest_low: Optional[float] = None
    retest_x_high: Optional[float] = None
    m5_clock: int = 0

    def go(self, t, state, code=None, **kw):
        self.log.append({"time": t, "from": self.state, "to": state, "code": code, **kw})
        self.state, self.code = state, code


@dataclass
class CheckContext:
    """Everything §10–§12 checks need at M5 confirmation (long space)."""
    setup: Setup
    order_time: pd.Timestamp
    atr_m15: float
    atr_h1: float
    window: tuple


CheckFn = Callable[[CheckContext], tuple[bool, Optional[str], dict]]


def _windows(pair: str, d: date):
    out = []
    for start, end, scan in P["windows"][pair]:
        out.append((berlin_dt(d, scan), berlin_dt(d, start), berlin_dt(d, end)))
    return out


def _buy_side_pools(f: DayFrames, d: date, t: pd.Timestamp) -> list[Level]:
    """Opposite-side pools for the invalidation rule (§9C): PDH, Asian high, PWH, H1 swing highs (24h), equal highs."""
    from .levels import _equal_levels, _session_extreme, _trading_day_start
    out = []
    days = f.d1[f.d1["close_time"] <= t]
    if len(days):
        out.append(Level("PDH", float(days["high"].iloc[-1]), days["close_time"].iloc[-1]))
    weeks = f.w1[f.w1["close_time"] <= t]
    if len(weeks):
        out.append(Level("PWH", float(weeks["high"].iloc[-1]), weeks["close_time"].iloc[-1]))
    a = _session_extreme(f.m15, d, "01:00", "08:00", "high")
    if a and a[1] <= t:
        out.append(Level("ASIAN_HIGH", a[0], a[1]))
    for s in f.sw_h1:
        if s.kind == "high" and s.confirmed_at <= t and s.candle_time >= t - pd.Timedelta(hours=24):
            out.append(Level("H1_SWING_HIGH", s.price, s.confirmed_at))
    tol = P["P05_equal_level_tol_atr_h1"] * atr_asof(f.h1, t, f.atr_h1)
    out += _equal_levels(f.sw_h1, "high", tol, t, _trading_day_start(f, t, P["P33_obj_h1_days"]))
    return out


class Engine:
    def __init__(self, pair: str, d: date, f: DayFrames, check: CheckFn, now: pd.Timestamp,
                 hard_exit: Optional[pd.Timestamp] = None):
        self.pair, self.d, self.f, self.check, self.now = pair, d, f, check, now
        self.hard_exit = hard_exit or berlin_dt(d, P["P12_hard_exit"])
        self.setups: list[Setup] = []
        self.entered = False
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ helpers
    def _new_setup(self, win, t):
        s = Setup(f"{self.pair}-{self.d}-{next(self._ids)}", win)
        s.log.append({"time": t, "from": None, "to": WAITING, "code": None})
        self.setups.append(s)
        return s

    def _events(self, t0, t1):
        """Closed M15 and M5 candles with t0 < close_time <= t1, ordered (close_time, M15 first)."""
        ev = []
        for prio, tf, df in ((0, "M15", self.f.m15), (1, "M5", self.f.m5)):
            ct = df["close_time"]
            for i in (((ct > t0) & (ct <= t1)).to_numpy()).nonzero()[0]:
                ev.append((ct.iloc[i], prio, tf, int(i)))
        ev.sort(key=lambda e: (e[0], e[1]))
        return ev

    def _opposite_sweep(self, i: int, since: pd.Timestamp) -> Optional[Level]:
        """Buy-side pool swept (trade above, close back below within breach + 2 M15) with reclaim at candle i."""
        m15 = self.f.m15
        ci = m15.iloc[i]
        for b in range(max(0, i - P["P04_sweep_reclaim_extra_m15"]), i + 1):
            if m15.index[b] < since:
                continue
            for lvl in _buy_side_pools(self.f, self.d, m15.index[b]):
                if not untouched_high(m15, lvl, m15.index[b]):
                    continue
                if m15["high"].iloc[b] > lvl.price and ci["close"] < lvl.price:
                    if b < i and (m15["close"].iloc[b:i] < lvl.price).any():
                        continue  # reclaimed earlier; already handled at that candle
                    return lvl
        return None

    # ------------------------------------------------------------------ main
    def run(self) -> list[Setup]:
        for win in _windows(self.pair, self.d):
            if self.entered:
                break
            self._run_window(win)
        return self.setups

    def _run_window(self, win):
        scan_open, w_start, w_end = win
        if self.now <= scan_open:
            return
        s = self._new_setup(win, scan_open)
        cutoff = min(self.now, w_end)
        m15, m5 = self.f.m15, self.f.m5
        for ct, _, tf, i in self._events(scan_open, cutoff):
            if s.state in TERMINAL:
                if s.state == EXECUTABLE:
                    self.entered = True
                    return
                if ct >= w_end:
                    return
                s = self._new_setup(win, ct)   # §9C reset: new setup id while window open
            if tf == "M15":
                self._on_m15(s, i, scan_open)
            else:
                self._on_m5(s, i, win)
        if s.state == EXECUTABLE:
            self.entered = True
        elif s.state not in TERMINAL and self.now >= w_end:
            s.go(w_end, EXPIRED, "EXP_WINDOW")
        self._check_missed(win)

    # ---------------------------------------------------------------- M15 logic
    def _on_m15(self, s: Setup, i: int, scan_open):
        m15, f = self.f.m15, self.f
        c = m15.iloc[i]
        t_open, t_close = m15.index[i], c["close_time"]
        if s.state == WAITING:
            self._detect_sweep(s, i, scan_open)
            return
        # invalidations common to post-ARMED states
        if s.state in (TRIGGER, RETEST) and c["low"] < s.sweep_extreme:
            s.go(t_close, INVALIDATED, "INV", reason="traded below sweep extreme")
            return
        if s.state in (ARMED, TRIGGER, RETEST):
            opp = self._opposite_sweep(i, s.sweep_time)
            if opp is not None:
                s.go(t_close, INVALIDATED, "INV", reason=f"opposite-side sweep {opp.kind} {opp.price}")
                return
        if s.state == ARMED:
            if s.pending_fvg:
                self._finish_fvg(s, i, final=True)
                return
            if c["close"] < s.pool.price:
                s.log.append({"time": t_close, "from": ARMED, "to": WAITING, "code": "SWEEP_FAILED"})
                s.state, s.pool, s.sweep_extreme = WAITING, None, None
                return
            if c["low"] < s.sweep_extreme:
                s.sweep_extreme, s.sweep_extreme_time, s.clock = float(c["low"]), t_open, 0
                s.ev["sweep_extreme"] = s.sweep_extreme
            else:
                s.clock += 1
            if c["close"] > s.bos_level:
                self._on_bos(s, i)
                return
            if s.clock >= P["P08_sweep_to_bos_m15"]:
                s.go(t_close, EXPIRED, "EXP_BOS")
            return
        if s.state == RETEST and c["close"] < s.fvg[0]:
            s.go(t_close, INVALIDATED, "INV", reason="M15 close below FVG lower bound")

    def _detect_sweep(self, s: Setup, i: int, scan_open):
        m15, f = self.f.m15, self.f
        c = m15.iloc[i]
        best = None
        for b in range(max(0, i - P["P04_sweep_reclaim_extra_m15"]), i + 1):
            b_open = m15.index[b]
            if b_open < scan_open:
                continue
            for lvl in sell_side_pools(f, self.d, b_open):
                if not untouched_low(m15, lvl, b_open):
                    continue
                if m15["low"].iloc[b] >= lvl.price or c["close"] <= lvl.price:
                    continue
                if b < i and (m15["close"].iloc[b:i] > lvl.price).any():
                    continue  # reclaimed earlier; would already have been detected
                if best is None or lvl.price < best[1].price:
                    best = (b, lvl)
        if best is None:
            return
        b, lvl = best
        seg = m15.iloc[b:i + 1]
        s.pool, s.breach_open = lvl, m15.index[b]
        s.sweep_extreme = float(seg["low"].min())
        s.sweep_extreme_time = seg["low"].idxmin()
        s.sweep_time = c["close_time"]
        prior = [w for w in f.sw_m15 if w.kind == "high" and w.confirmed_at < s.breach_open]
        if not prior:
            s.go(s.sweep_time, INVALIDATED, "INV", reason="no confirmed M15 swing high before breach")
            return
        s.bos_level = max(prior, key=lambda w: w.candle_time).price
        s.clock = 0
        s.ev.update(pool=lvl.kind, pool_level=lvl.price, sweep_time=s.sweep_time, sweep_extreme=s.sweep_extreme,
                    bos_level=s.bos_level)
        s.go(s.sweep_time, ARMED)

    def _on_bos(self, s: Setup, i: int):
        m15, f = self.f.m15, self.f
        sx = m15.index.get_loc(s.sweep_extreme_time)
        s.bos_idx, s.bos_close = i, m15["close_time"].iloc[i]
        disp = None
        for j in range(sx, i + 1):
            o, h, l, cl = m15.iloc[j][["open", "high", "low", "close"]]
            body, rng = cl - o, h - l
            a = float(f.atr_m15.iloc[j - 1]) if j >= 1 else float("nan")
            if body > 0 and rng > 0 and body >= P["P06_displacement_body_atr"] * a and body >= P["P06_displacement_body_range"] * rng:
                disp = (j, body / a)
        s.ev.update(bos_time=s.bos_close)
        if disp is None:
            s.go(s.bos_close, INVALIDATED, "NO_DISP")
            return
        s.ev["displacement_body_atr"] = round(disp[1], 3)
        # register target objective at BOS close (§12A)
        after_13 = s.window[1] >= berlin_dt(self.d, "13:00")
        s.objective = nearest_objective(f, self.d, s.bos_close, float(m15["close"].iloc[i]), after_13)
        s.ev["objective"] = (s.objective.kind, s.objective.price) if s.objective else None
        self._finish_fvg(s, i, final=False)

    def _find_fvg(self, s: Setup, last_c3: int):
        m15, f = self.f.m15, self.f
        sx = m15.index.get_loc(s.sweep_extreme_time)
        best = None
        for c2 in range(max(sx, 1), min(s.bos_idx, last_c3 - 1) + 1):
            c1, c3 = c2 - 1, c2 + 1
            if c3 > last_c3:
                continue
            gap = m15["low"].iloc[c3] - m15["high"].iloc[c1]
            a = float(f.atr_m15.iloc[c3 - 1])
            if gap > 0 and gap >= P["P07_fvg_min_atr_m15"] * a:
                best = (float(m15["high"].iloc[c1]), float(m15["low"].iloc[c3]), c3, gap / a)
        return best

    def _finish_fvg(self, s: Setup, i: int, final: bool):
        m15 = self.f.m15
        fvg = self._find_fvg(s, i)
        if fvg is None and not final:
            s.pending_fvg = True           # c2 may be the BOS candle itself; wait one M15 for c3
            return
        s.pending_fvg = False
        if fvg is None:
            s.go(m15["close_time"].iloc[i], INVALIDATED, "NO_FVG")
            return
        lower, upper, c3, size = fvg
        s.fvg = (lower, upper)
        s.ev.update(fvg_lower=lower, fvg_upper=upper, fvg_ce=(lower + upper) / 2, fvg_size_atr=round(size, 3))
        s.go(m15["close_time"].iloc[max(i, c3)], TRIGGER)

    # ---------------------------------------------------------------- M5 logic
    def _on_m5(self, s: Setup, i: int, win):
        m5, f = self.f.m5, self.f
        c = m5.iloc[i]
        t_open, t_close = m5.index[i], c["close_time"]
        if s.state not in (TRIGGER, RETEST):
            return
        if c["low"] < s.sweep_extreme:
            s.go(t_close, INVALIDATED, "INV", reason="traded below sweep extreme")
            return
        trig_t = s.log[-1]["time"]
        deadline = s.bos_close + P["P09_bos_to_touch_m15"] * pd.Timedelta(minutes=15)
        if s.state == TRIGGER:
            if t_open < trig_t:
                return
            if t_close > deadline:
                s.go(deadline, EXPIRED, "EXP_RETEST")
                return
            if c["low"] <= s.fvg[1]:
                s.touch_time = t_open
                s.retest_low, s.retest_x_high = float(c["low"]), float(c["high"])
                s.m5_clock = 0
                s.ev["touch_time"] = t_open
                s.go(t_close, RETEST)
            return
        # RETEST ACTIVE
        s.m5_clock += 1
        if float(c["low"]) <= s.retest_low:
            s.retest_low, s.retest_x_high = float(c["low"]), float(c["high"])
        elif c["close"] > s.retest_x_high and s.retest_low > s.fvg[0]:
            s.ev.update(conf_time=t_close, retest_low=s.retest_low,
                        retest_depth_pct=round(100 * (s.fvg[1] - s.retest_low) / (s.fvg[1] - s.fvg[0]), 1),
                        m5_body_atr=round(float(c["close"] - c["open"]) / float(f.atr_m5.iloc[i - 1]), 3) if i else None)
            ctx = CheckContext(s, t_close, atr_asof(f.m15, t_close, f.atr_m15), atr_asof(f.h1, t_close, f.atr_h1), win)
            ok, code, detail = self.check(ctx)
            s.ev.update(detail)
            if ok:
                s.go(t_close, EXECUTABLE, None, order_time=t_close)
            else:
                s.go(t_close, REJECTED, code)
            return
        if s.m5_clock >= P["P10_touch_to_conf_m5"]:
            s.go(t_close, EXPIRED, "EXP_CONF")

    # ---------------------------------------------------------------- MISSED (§9B)
    def _check_missed(self, win):
        """EXP_RETEST setups where price later reached the objective before 17:00 become MISSED."""
        m5 = self.f.m5
        for s in self.setups:
            if s.window != win or s.code != "EXP_RETEST" or not s.objective:
                continue
            after = m5[(m5.index >= s.bos_close) & (m5["close_time"] <= min(self.now, self.hard_exit))]
            if len(after) and float(after["high"].max()) >= s.objective.price:
                s.go(after.index[after["high"] >= s.objective.price][0], MISSED, "MISSED")
