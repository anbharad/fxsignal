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


# ------------------------------------------------------------------ E5: swing on the macro plan

def run_swing(px: dict, plans: list[dict], rates: pd.DataFrame, fee_pa: float = 0.015, random_dirs: dict | None = None,
              keep_tiers: tuple = ("A", "A+")):
    """Pre-registered E5. px: pair -> swing.PairSeries. plans: output of plan_day for consecutive days.
    random_dirs: {(date, pair): dir} for the matched random baseline (exits keep the macro timing)."""
    from .params import pip_size
    from .swing import ATR_MULT, MAX_OPEN, SLIP, TIME_STOP_DAYS

    def rate(c, d):
        s = rates[c].dropna()
        s = s[s.index <= pd.Timestamp(d)]
        return float(s.iloc[-1]) if len(s) else 0.0

    open_, trades = {}, []

    def close(p, pos, k, price, how):
        s = px[p]
        exit_t = pd.Timestamp(s.t[k], tz="UTC")
        nights = max(0, (exit_t.tz_convert("Europe/Berlin").date() - pos["date"]).days)
        fin = pos["entry"] * pos["fin_rate"] / 365 * nights
        trades.append({"pair": p, "date": pos["date"], "direction": pos["dir"], "order_time": pd.Timestamp(s.t[pos["k"]], tz="UTC"),
                       "exit_time": exit_t, "exit_how": how, "nights": nights, "risk_price": pos["risk"],
                       "fin_r": fin / pos["risk"], "spread": pos["spread"], "slip_px": SLIP.get(p, 0.5) * pip_size(p),
                       "r": ((price - pos["entry"]) * pos["dir"] - fin) / pos["risk"]})

    def stops(p, pos, upto):
        s, slip = px[p], SLIP.get(p, 0.5) * pip_size(p)
        for k in range(pos["scan"], upto):
            if pos["dir"] > 0:
                if k > pos["k"] and s.bo[k] <= pos["sl"]:
                    close(p, pos, k, s.bo[k] - slip, "SL_GAP"); return True
                if s.bl[k] <= pos["sl"]:
                    close(p, pos, k, pos["sl"] - slip, "SL"); return True
            else:
                if k > pos["k"] and s.ao[k] >= pos["sl"]:
                    close(p, pos, k, s.ao[k] + slip, "SL_GAP"); return True
                if s.ah[k] >= pos["sl"]:
                    close(p, pos, k, pos["sl"] + slip, "SL"); return True
        pos["scan"] = upto
        return False

    for di, rec in enumerate(plans):
        d = rec["date"]
        t = berlin_dt(d, "09:00")
        for p, pos in list(open_.items()):
            s = px[p]
            k = s.bar_at(t)
            upto = k if k is not None else int(np.searchsorted(s.t, t.to_datetime64(), side="left"))
            if stops(p, pos, upto):
                del open_[p]; continue
            if k is None:
                continue
            pl = rec["plans"].get(p, {})
            flip = pl.get("dir") != pos["plan_dir"] or pl.get("tier") not in keep_tiers
            if flip or di - pos["di"] >= TIME_STOP_DAYS:
                slip = SLIP.get(p, 0.5) * pip_size(p)
                close(p, pos, k, (s.bo[k] - slip) if pos["dir"] > 0 else (s.ao[k] + slip), "SIGNAL_EXIT" if flip else "TIME_STOP")
                del open_[p]
        if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
            continue
        for p, plan_dir in rec["picks"]:
            if p in open_ or len(open_) >= MAX_OPEN or p not in px:
                continue
            s = px[p]
            k, j = s.bar_at(t), s.d1_asof(t)
            if k is None or j < 20 or not np.isfinite(s.atr[j]):
                continue
            direc = random_dirs.get((d, p), plan_dir) if random_dirs is not None else plan_dir
            slip = SLIP.get(p, 0.5) * pip_size(p)
            entry = (s.ao[k] + slip) if direc > 0 else (s.bo[k] - slip)
            risk = ATR_MULT * float(s.atr[j])
            b, q = p.split("/")
            open_[p] = {"dir": direc, "plan_dir": plan_dir, "k": k, "scan": k, "entry": entry, "sl": entry - direc * risk,
                        "risk": risk, "di": di, "date": d, "spread": float(s.ao[k] - s.bo[k]),
                        "fin_rate": fee_pa - direc * (rate(b, d) - rate(q, d)) / 100}
    for p, pos in open_.items():
        s = px[p]
        if not stops(p, pos, len(s.t)):
            k = len(s.t) - 1
            close(p, pos, k, s.bo[k] if pos["dir"] > 0 else s.ao[k], "DATA_END")
    return pd.DataFrame(trades)
