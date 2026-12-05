"""Phase 0B (v15): rebuild the v11.1 macro inputs point-in-time from history and run the live daily plan.

As pre-registered in research/v15_phase0b_preregistration.md. Scoring and planning reuse the live app's code
(macro.score_currency, signal.daily_plan); this module only assembles the historical inputs.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .macro import CurrencyInputs, Obs
from .macrodata import cot_published, percentile_midrank
from .params import CURRENCIES
from .risk import Account
from .signal import MacroInputs, daily_plan
from .timeutil import berlin_dt


class MacroHistory:
    def __init__(self, yields: pd.DataFrame, rates: pd.DataFrame, cpi: pd.DataFrame, vix: pd.Series, cot: pd.DataFrame):
        self.y = yields.sort_index()
        self.rates = rates.sort_index()
        self.cpi = cpi.sort_index()
        self.vix = vix.sort_index().dropna()
        self.cot = cot.sort_index()
        self.cot_pub = {c: pd.Series([cot_published(t) for t in self.cot[c].dropna().index],
                                     index=self.cot[c].dropna().index) for c in self.cot.columns}

    # --- factors -----------------------------------------------------------------------------------
    def cb(self, c: str, d: date):
        s = self.rates[c].dropna() if c in self.rates else pd.Series(dtype=float)
        a, b = s[s.index <= pd.Timestamp(d - timedelta(days=1))], s[s.index <= pd.Timestamp(d - timedelta(days=46))]
        if not len(a) or not len(b):
            return None
        diff = round(float(a.iloc[-1]) - float(b.iloc[-1]), 4)
        return "hike" if diff > 0 else "cut" if diff < 0 else "hold"

    def y2(self, c: str, d: date):
        cutoff = pd.Timestamp(d) - 2 * pd.offsets.BDay()
        s = self.y[c].dropna() if c in self.y else pd.Series(dtype=float)
        s = s[s.index <= cutoff]
        if len(s) < 21:
            return None, None
        return (float(s.iloc[-1] - s.iloc[-21]) * 100, float(s.iloc[-1] - s.iloc[-6]) * 100)

    def cpi_obs(self, c: str, d: date):
        if c not in self.cpi:
            return None, None
        s = self.cpi[c].dropna()
        if c == "AUD":      # quarterly: quarter ending in month M usable from the 1st of M+2
            avail = [t for t in s.index if pd.Timestamp(d) >= (t + pd.DateOffset(months=2))]
        else:               # monthly: month M usable from the 22nd of M+1
            avail = [t for t in s.index if pd.Timestamp(d) >= (t + pd.DateOffset(months=1) + pd.Timedelta(days=21))]
        if len(avail) < 2:
            return None, None
        return float(s[avail[-1]]), float(s[avail[-2]])

    def vix_state(self, d: date):
        s = self.vix[self.vix.index <= pd.Timestamp(d - timedelta(days=1))]
        if len(s) < 6:
            return None, None
        return float(s.iloc[-1]), float(s.iloc[-1] - s.iloc[-6])

    def cot_pct(self, c: str, d: date):
        if c not in self.cot:
            return None
        pub = self.cot_pub[c]
        ok = pub[pub < pd.Timestamp(d)].index
        s = self.cot[c].dropna().loc[ok]
        if len(s) < 52:
            return None
        return percentile_midrank(s)

    def inputs(self, d: date) -> MacroInputs:
        cur, y5 = {}, {}
        for c in CURRENCIES:
            x = CurrencyInputs()
            x.cb_decision = self.cb(c, d)
            ch20, ch5 = self.y2(c, d)
            x.y2_change_20d_bp = Obs(ch20) if ch20 is not None else None
            y5[c] = ch5
            lat, pri = self.cpi_obs(c, d)
            if lat is not None:
                x.cpi_latest, x.cpi_prior = Obs(lat), Obs(pri)
            p = self.cot_pct(c, d)
            x.cot_pct = Obs(p) if p is not None else None
            cur[c] = x
        vc, vch = self.vix_state(d)
        return MacroInputs(cur, y5, vc, vch, replay=True, pmi_available=False)


def plan_day(d: date, hist: dict, mh: MacroHistory) -> dict:
    """Run the live daily plan for day d. Returns a compact record."""
    t0645 = berlin_dt(d, "06:45")
    data = {p: h.window(t0645) for p, h in hist.items()}
    acc = Account(balance=10000.0, equity=10000.0, equity_high=10000.0, start_day_equity=10000.0, start_week_equity=10000.0)
    plan = daily_plan(d, data, mh.inputs(d), [], set(), acc)
    plans = {p: {"dir": pp.direction, "tier": pp.tier, "score": pp.score, "eligible": pp.eligible, "codes": list(pp.codes)}
             for p, pp in plan["plans"].items()}
    picks = [(plan[r], plans[plan[r]]["dir"]) for r in ("primary", "backup") if plan[r]]
    return {"date": d, "picks": picks, "plans": plans, "vix_regime": plan["vix_regime"],
            "scores": {c: v["score"] for c, v in plan["currency_scores"].items()},
            "missing": {c: v["missing"] for c, v in plan["currency_scores"].items() if v["missing"]}}
