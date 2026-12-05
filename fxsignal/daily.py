"""Daily-layer gates computed at 06:45 Berlin: market strength (§7), HTF (§5), freshness (§5A), JPY proxy (§8A)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import adr, swings
from .params import CURRENCIES, P, split

# ---------------------------------------------------------------- §7 market strength

USD_PAIRS = {"EUR": ("EUR/USD", 1), "GBP": ("GBP/USD", 1), "AUD": ("AUD/USD", 1), "JPY": ("USD/JPY", -1), "CHF": ("USD/CHF", -1)}


def strength_table(d1_closes: dict[str, pd.Series]) -> pd.DataFrame:
    """d1_closes: closes of completed D1 for the 5 USD pairs, aligned on the same dates.
    S_c(w) = mean over d != c of Δw log(c/d) = Δw lp_c − mean_{d≠c} Δw lp_d, lp_c = log(USD per unit c)."""
    lp = {"USD": None}
    ref = None
    for c, (pair, sgn) in USD_PAIRS.items():
        s = np.log(d1_closes[pair]) * sgn
        lp[c] = s
        ref = s.index if ref is None else ref.intersection(s.index)
    lp["USD"] = pd.Series(0.0, index=ref)
    lp = {c: v.reindex(ref) for c, v in lp.items()}
    rows = {}
    for c in CURRENCIES:
        r = {}
        for w in P["P31_strength_windows"]:
            if len(ref) <= w:
                r[f"S{w}"] = np.nan
                continue
            delta = {x: float(lp[x].iloc[-1] - lp[x].iloc[-1 - w]) for x in CURRENCIES}
            others = [delta[d] for d in CURRENCIES if d != c]
            r[f"S{w}"] = delta[c] - float(np.mean(others))
        rows[c] = r
    t = pd.DataFrame(rows).T
    t["composite"] = t[[f"S{w}" for w in P["P31_strength_windows"]]].mean(axis=1)
    t["rank"] = t["composite"].rank(ascending=False, method="min").astype("Int64")
    return t


def market_confirmation(pair: str, direction: int, table: pd.DataFrame) -> bool:
    base, quote = split(pair)
    rb, rq = table.loc[base, "rank"], table.loc[quote, "rank"]
    return bool(rb < rq) if direction > 0 else bool(rq < rb)


# ---------------------------------------------------------------- §5 HTF

def structure_state(df: pd.DataFrame, lookback: int = P["P29_htf_lookback"]) -> int:
    """+1 BULLISH / -1 BEARISH / 0 NEUTRAL from the latest close beyond the latest confirmed swing,
    scanning the last `lookback` closed candles. Swings only count from their confirmation time."""
    sw = swings(df)
    tail = df.iloc[-lookback:]
    state = 0
    for t, row in tail.iterrows():
        known = [s for s in sw if s.confirmed_at <= t]  # confirmed before this candle opened
        hi = [s for s in known if s.kind == "high"]
        lo = [s for s in known if s.kind == "low"]
        last_hi = max(hi, key=lambda s: s.candle_time) if hi else None
        last_lo = max(lo, key=lambda s: s.candle_time) if lo else None
        if last_hi and row["close"] > last_hi.price:
            state = 1
        elif last_lo and row["close"] < last_lo.price:
            state = -1
    return state


def htf_gate(direction: int, d1_state: int, h4_state: int) -> bool:
    """Conflict matrix §5."""
    d1 = d1_state * direction   # +1 aligned, 0 neutral, -1 opposed
    h4 = h4_state * direction
    if h4 == 1:
        return True
    if h4 == 0:
        return d1 >= 0
    return False


# ---------------------------------------------------------------- §5A freshness

@dataclass
class Freshness:
    flags: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return int(sum(self.flags.values()))

    @property
    def passed(self) -> bool:
        return self.count < P["P27_fresh_fail_count"]


def freshness(direction: int, d1: pd.DataFrame, h4: pd.DataFrame, w1: pd.DataFrame,
              rate_diff_5d_bp: float | None) -> Freshness:
    """Five flags on CLOSED candles (LONG; SHORT mirrored via direction). rate_diff_5d_bp = 5D change in
    (base 2Y − quote 2Y) in bp; None means the input is missing -> flag cannot be computed -> treated as stale (1)."""
    f = Freshness()
    a = adr(d1)
    rng = d1["high"] - d1["low"]
    bull = (d1["close"] - d1["open"]) * direction > 0
    # F1 catalyst age: most recent D1 in last 10 with range >= 1.3*ADR(prior 20) and close in direction
    look = P["P28_catalyst_lookback_d1"]
    age = None
    n = len(d1)
    for back in range(0, min(look, n - 1)):
        i = n - 1 - back
        prior_adr = a.iloc[i - 1] if i >= 1 else np.nan
        if np.isfinite(prior_adr) and rng.iloc[i] >= P["P28_catalyst_adr"] * prior_adr and bool(bull.iloc[i]):
            age = back
            break
    f.raw["catalyst_age_d1"] = age
    f.flags["F1"] = int(age is not None and age > P["P28_catalyst_max_age_d1"])
    # F2 extension
    k = P["P28_extension_days"]
    net = (d1["close"].iloc[-1] - d1["close"].iloc[-1 - k]) * direction if n > k else np.nan
    f.raw["net_5d"] = float(net)
    f.raw["adr20"] = float(a.iloc[-1])
    f.flags["F2"] = int(np.isfinite(net) and net >= P["P28_extension_adr"] * a.iloc[-1])
    # F3 rates divergence
    f.raw["rate_diff_5d_bp"] = rate_diff_5d_bp
    if rate_diff_5d_bp is None:
        f.flags["F3"] = 1
        f.raw["F3_missing"] = True
    else:
        f.flags["F3"] = int(rate_diff_5d_bp * direction <= -P["P28_rates_bp"])
    # F4 weekly extreme: last D1 close beyond previous completed week's high/low
    last_close_t = d1["close_time"].iloc[-1]
    prev_weeks = w1[w1["close_time"] <= d1.index[-1]]
    if len(prev_weeks):
        pw = prev_weeks.iloc[-1]
        lvl = pw["high"] if direction > 0 else pw["low"]
        f.raw["prev_week_extreme"] = float(lvl)
        f.flags["F4"] = int((d1["close"].iloc[-1] - lvl) * direction > 0)
    else:
        f.flags["F4"] = 0
    # F5 no pullback in last 6 closed H4
    m = P["P28_pullback_h4"]
    last6 = h4.iloc[-m:]
    against = ((last6["close"] - last6["open"]) * direction < 0).any()
    f.flags["F5"] = int(not against)
    return f


# ---------------------------------------------------------------- §8A JPY intervention proxy

def jpy_intervention_proxy(usdjpy_d1: pd.DataFrame) -> bool:
    c = usdjpy_d1["close"]
    if len(c) < 21:
        return False
    return (c.iloc[-1] / c.iloc[-21] - 1) * 100 >= P["P30_jpy_intervention_pct"]
