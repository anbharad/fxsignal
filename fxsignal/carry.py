"""v14 diversified FX carry — exactly as pre-registered in research/v14_carry_preregistration.md. Research only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .timeutil import berlin_dt

CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
LEG = {"EUR": ("EUR/USD", 1), "GBP": ("GBP/USD", 1), "AUD": ("AUD/USD", 1), "JPY": ("USD/JPY", -1), "CHF": ("USD/CHF", -1)}
SLIP_PIPS = 0.2


def _pip(pair):
    return 0.01 if pair.endswith("JPY") else 0.0001


def rebalance_dates(start: str, end: str) -> list[pd.Timestamp]:
    days = pd.bdate_range(start, end)
    firsts = days.to_series().groupby([days.year, days.month]).min()
    return [berlin_dt(d.date(), "09:00") for d in firsts]


def quote_at(h1: pd.DataFrame, t: pd.Timestamp):
    k = h1.index.searchsorted(t)
    if k >= len(h1):
        return None
    r = h1.iloc[k]
    return float(r["bid_open"]), float(r["ask_open"])


def yields_asof(y: pd.DataFrame, t: pd.Timestamp) -> dict:
    cutoff = pd.Timestamp(t.tz_convert("Europe/Berlin").date()) - 2 * pd.offsets.BDay()
    out = {}
    for c in CCYS:
        s = y[c].dropna()
        s = s[s.index <= cutoff]
        if len(s):
            out[c] = float(s.iloc[-1])
    return out


def run(h1: dict[str, pd.DataFrame], y: pd.DataFrame, start: str, end: str, fee_pa: float = 0.015,
        costs: bool = True, picker=None) -> pd.DataFrame:
    """Monthly portfolio returns. picker(ranked_ccys, month_index) -> (longs, shorts) overrides the carry rule
    (used for the random baseline)."""
    dates = rebalance_dates(start, end)
    rows, prev = [], {}
    for m in range(len(dates) - 1):
        t0, t1 = dates[m], dates[m + 1]
        ys = yields_asof(y, t0)
        if len(ys) < 6:
            continue
        ranked = sorted(CCYS, key=lambda c: -ys[c])
        longs, shorts = (ranked[:2], ranked[-2:]) if picker is None else picker(ranked, m)
        pos = {**{c: 1 for c in longs}, **{c: -1 for c in shorts}}
        nights = (t1.tz_convert("Europe/Berlin").date() - t0.tz_convert("Europe/Berlin").date()).days
        legs = []
        for c, d in pos.items():
            if c == "USD":
                legs.append({"ccy": c, "dir": d, "spot": 0.0, "carry": 0.0, "fee": 0.0, "cost": 0.0})
                continue
            pair, sgn = LEG[c]
            q0, q1 = quote_at(h1[pair], t0), quote_at(h1[pair], t1)
            if q0 is None or q1 is None:
                continue
            mid0, mid1 = sum(q0) / 2, sum(q1) / 2
            pdir = d * sgn                                   # direction in the pair
            spot = pdir * (mid1 - mid0) / mid0
            carry = d * (ys[c] - ys["USD"]) / 100 * nights / 365
            fee = fee_pa * nights / 365
            cost = 0.0
            if costs:
                half = (q0[1] - q0[0]) / 2 / mid0 + SLIP_PIPS * _pip(pair) / mid0
                half1 = (q1[1] - q1[0]) / 2 / mid1 + SLIP_PIPS * _pip(pair) / mid1
                if prev.get(c) != d:
                    cost += half                             # open (or flip) at this rebalance
                cost += half1                                # provisional close at next rebalance
            legs.append({"ccy": c, "dir": d, "spot": spot, "carry": carry, "fee": fee if costs else 0.0, "cost": cost})
        # legs kept into next month don't pay the provisional close: refund it below when the next month keeps them
        rows.append({"t0": t0, "t1": t1, "longs": ",".join(longs), "shorts": ",".join(shorts), "legs": legs})
        prev = pos
    # second pass: only pay close costs for legs that actually change at t1
    out = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        keep = {}
        if nxt is not None and nxt["t0"] == r["t1"]:
            keep = {l["ccy"]: l["dir"] for l in nxt["legs"]}
        tot = {"spot": 0.0, "carry": 0.0, "fee": 0.0, "cost": 0.0}
        contrib = {}
        for l in r["legs"]:
            cost = l["cost"]
            if costs and l["ccy"] != "USD" and keep.get(l["ccy"]) == l["dir"]:
                pair = LEG[l["ccy"]][0]
                q1 = quote_at(h1[pair], r["t1"])
                mid1 = sum(q1) / 2
                cost -= (q1[1] - q1[0]) / 2 / mid1 + SLIP_PIPS * _pip(pair) / mid1
            net = l["spot"] + l["carry"] - l["fee"] - cost
            contrib[l["ccy"]] = contrib.get(l["ccy"], 0.0) + net / 4
            for k in tot:
                tot[k] += (l[k] if k != "cost" else cost) / 4
        out.append({"t0": r["t0"], "longs": r["longs"], "shorts": r["shorts"], **tot,
                    "net": tot["spot"] + tot["carry"] - tot["fee"] - tot["cost"], "gross": tot["spot"] + tot["carry"],
                    **{f"c_{k}": v for k, v in contrib.items()}})
    return pd.DataFrame(out)


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    ann, vol = r.mean() * 12, r.std(ddof=1) * np.sqrt(12)
    eq = r.cumsum()
    dd = float((eq.cummax() - eq).max())
    return {"months": int(len(r)), "ann_return": round(ann * 100, 2), "ann_vol": round(vol * 100, 2),
            "sharpe": round(ann / vol, 2) if vol > 0 else None, "max_dd": round(dd * 100, 2),
            "worst_month": round(float(r.min()) * 100, 2), "dd_over_vol": round(dd / vol, 2) if vol > 0 else None}


def block_bootstrap_sharpe(r: pd.Series, block: int = 3, n: int = 2000, seed: int = 5):
    r = r.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(r) / block))
    sh = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, len(r) - block + 1, nb)])[:len(r)]
        x = r[idx]
        sh.append(x.mean() * 12 / (x.std(ddof=1) * np.sqrt(12)))
    return [round(float(np.percentile(sh, 2.5)), 2), round(float(np.percentile(sh, 97.5)), 2)]
