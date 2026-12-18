"""Currency Intelligence v10-R — display/research module (research/v10R_preregistration.md).

Information only: it ranks currencies and shows fundamental vs market strength. It does NOT feed the signal engine,
does not change frozen strategies and must never be used to place orders. The 2013–2023 prediction test found no
predictive value for any of the four models (reports/v10r/v10r_result.json) — the UI says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
USD_PAIRS = {"EUR": ("EUR/USD", False), "GBP": ("GBP/USD", False), "AUD": ("AUD/USD", False),
             "JPY": ("USD/JPY", True), "CHF": ("USD/CHF", True)}
# cross-sectional RMS of k-day relative strength, Dukascopy 2013–2023 (median of trailing 252-day values)
SIGMA = {1: 0.00358, 5: 0.00788, 20: 0.01613}
PRICE_W = {1: 0.15, 5: 0.35, 20: 0.50}
FUND = ("CB", "2Y", "INF", "GRO")
SENT = ("RSK", "POS")
MODELS = {
    "M02 Hybrid 50/35/15 (proposed)": {"CB": .10, "2Y": .15, "INF": .10, "GRO": .15, "PRICE": .35, "RSK": .05, "POS": .10},
    "M01 Original v10/v11 macro": {"CB": .25, "2Y": .25, "INF": .15, "GRO": .15, "PRICE": 0.0, "RSK": .10, "POS": .10},
    "M03 Price only": {"CB": 0, "2Y": 0, "INF": 0, "GRO": 0, "PRICE": 1.0, "RSK": 0, "POS": 0},
    "M04 Equal factors": {k: 1 / 7 for k in ("CB", "2Y", "INF", "GRO", "PRICE", "RSK", "POS")},
}
VALIDATION_NOTE = ("Not predictive in the pre-registered 2013–2020 test: 5-day rank correlation −0.02 to −0.03 for all "
                   "four models, strongest-vs-weakest negative after retail costs, adding price strength added nothing "
                   "(p = 0.39). Use as market context only — not a trade signal.")


def ny_daily_closes(h1: pd.DataFrame) -> pd.Series:
    """Last H1 close of each New-York trading day (17:00 NY roll)."""
    c = h1["close"].copy()
    idx = c.index.tz_convert("America/New_York") + pd.Timedelta(hours=7)  # 17:00 NY -> next day 00:00
    c.index = idx
    d = c.groupby(c.index.date).last()
    d.index = pd.to_datetime(d.index)
    return d[pd.DatetimeIndex(d.index).dayofweek < 5]


def currency_levels(data: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Daily log value of each currency in USD (USD = 0) and the latest intraday level."""
    daily, latest = {}, {}
    for c, (p, inv) in USD_PAIRS.items():
        if p not in data or data[p].h1 is None or not len(data[p].h1):
            continue
        h1 = data[p].h1
        s = -1 if inv else 1
        daily[c] = s * np.log(ny_daily_closes(h1))
        latest[c] = s * np.log(float(h1["close"].iloc[-1]))
    D = pd.DataFrame(daily)
    D["USD"] = 0.0
    lat = pd.Series(latest)
    lat["USD"] = 0.0
    return D.reindex(columns=CCY), lat.reindex(CCY)


def price_strength(data: dict) -> pd.DataFrame:
    """Per currency: RS over 1/5/20 days (latest vs daily close k days back), scores −2…+2 and the weighted block."""
    D, lat = currency_levels(data)
    D = D.dropna(how="all")
    rows = {}
    for k in (1, 5, 20):
        if len(D) <= k:
            rows[f"RS{k}d"] = pd.Series(np.nan, index=CCY)
            continue
        rs = lat - D.iloc[-1 - k] if len(D) > k else np.nan
        rs = rs - rs.mean()
        rows[f"RS{k}d"] = rs
        rows[f"s{k}d"] = (rs / SIGMA[k]).clip(-2, 2)
    out = pd.DataFrame(rows)
    out["PRICE"] = sum(PRICE_W[k] * out[f"s{k}d"] for k in (1, 5, 20) if f"s{k}d" in out)
    return out


def score_table(currency_scores: dict, price: pd.DataFrame, weights: dict, allow_partial: bool = False) -> pd.DataFrame:
    """Factor table + pillar scores + combined score.

    - A factor missing for EVERY currency (e.g. GRO without PMI) is a structural gap: its weight is removed and the
      rest renormalised; reported in t.attrs["structural_gaps"].
    - A factor missing for only some currencies blocks those currencies' combined score (no neutral fill, no silent
      redistribution). Market strength stays visible for every currency.
    """
    rows = []
    for c in CCY:
        v = currency_scores.get(c, {}) or {}
        f = dict(v.get("factors") or {})
        r = {"ccy": c, **{k: f.get(k) for k in FUND + SENT},
             "PRICE": float(price.loc[c, "PRICE"]) if c in price.index else np.nan,
             "missing": ", ".join(v.get("missing") or [])}
        fv = [f[k] for k in FUND if f.get(k) is not None]
        sv = [f[k] for k in SENT if f.get(k) is not None]
        r["Fundamental"] = float(np.mean(fv)) if fv else np.nan
        r["Market"] = r["PRICE"]
        r["Sentiment"] = float(np.mean(sv)) if sv else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("ccy")
    for k in FUND + SENT + ("PRICE",):
        t[k] = pd.to_numeric(t[k], errors="coerce")
    used = {k: w for k, w in weights.items() if w > 0}
    structural = [k for k in used if t[k].isna().all()]
    eff = {k: w for k, w in used.items() if k not in structural}
    tot = sum(eff.values()) or 1.0
    comb = sum(t[k] * (w / tot) for k, w in eff.items()) if eff else pd.Series(np.nan, index=t.index)
    blocked = t[list(eff)].isna().any(axis=1) if eff else pd.Series(True, index=t.index)
    if allow_partial and eff:
        # display mode: score each currency from the factors it has, weights renormalised per currency, and say
        # which are missing. The frozen journal (tools/v10r_journal.py) keeps allow_partial=False.
        num = sum(t[k].fillna(0.0) * w for k, w in eff.items())
        den = sum(t[k].notna() * w for k, w in eff.items())
        part = (num / den.replace(0, np.nan))
        t["Combined"] = part
        miss = [", ".join(k for k in eff if pd.isna(t.loc[c, k])) for c in t.index]
        t["status"] = ["ok" if not m else f"partial (no {m})" for m in miss]
        t.loc[den == 0, "status"] = "no data"
    else:
        t["Combined"] = comb.where(~blocked)
        t["status"] = np.where(blocked, "BLOCKED", "ok")
    t.attrs["structural_gaps"] = structural
    return t


def divergence(fund: float, mkt: float, thr: float = 0.5) -> str:
    if pd.isna(fund) or pd.isna(mkt):
        return "—"
    if fund >= thr and mkt >= thr:
        return "Aligned strength"
    if fund <= -thr and mkt <= -thr:
        return "Aligned weakness"
    if fund >= thr and mkt <= -thr:
        return "Macro bullish / market bearish"
    if fund <= -thr and mkt >= thr:
        return "Macro bearish / market bullish"
    return "Mixed / weak"


def pair_class(x: float) -> str:
    if pd.isna(x):
        return "BLOCKED"
    a = abs(x)
    if a < 0.5: return "Neutral"
    if a < 1.0: return "Mild divergence"
    if a < 1.5: return "Moderate divergence"
    if a < 2.0: return "Strong divergence"
    return "Very strong divergence"


def pair_matrix(comb: pd.Series) -> pd.DataFrame:
    """Row = base, column = quote, value = base − quote."""
    c = comb.reindex(CCY)
    return pd.DataFrame(c.to_numpy()[:, None] - c.to_numpy()[None, :], index=CCY, columns=CCY)


def snapshot(t: pd.DataFrame, model: str, now: pd.Timestamp) -> pd.DataFrame:
    """One row per currency for the forward prediction log (download; no server-side storage)."""
    s = t[["Fundamental", "Market", "Sentiment", "Combined", "status"]].copy()
    s.insert(0, "model", model)
    s.insert(0, "timestamp_utc", now.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"))
    return s.reset_index()


# ------------------------------------------------------------------ context panels (observation only)
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _trend(close: pd.Series) -> str:
    if len(close) < 50:
        return "—"
    f, s, last = _ema(close, 20).iloc[-1], _ema(close, 50).iloc[-1], close.iloc[-1]
    if last > f > s:
        return "Up"
    if last < f < s:
        return "Down"
    return "Mixed"


def technical_context(data: dict) -> pd.DataFrame:
    """Per loaded pair: D1 and H4 trend (close vs EMA20 vs EMA50) and position in the 20-day range."""
    rows = []
    for p, pdx in data.items():
        h1 = getattr(pdx, "h1", None)
        if h1 is None or len(h1) < 24:
            continue
        d1 = ny_daily_closes(h1)
        h4 = h1["close"].resample("4h").last().dropna()
        rng = d1.tail(20)
        pos = (d1.iloc[-1] - rng.min()) / (rng.max() - rng.min()) if len(rng) >= 5 and rng.max() > rng.min() else np.nan
        rows.append({"pair": p, "D1 trend": _trend(d1), "H4 trend": _trend(h4),
                     "20d range position": pos, "D1 days": len(d1)})
    return pd.DataFrame(rows)


def cb_table(currencies: dict) -> pd.DataFrame:
    rows = []
    for c in CCY:
        x = currencies.get(c)
        if x is None:
            rows.append({"ccy": c})
            continue
        y = getattr(x, "y2_change_20d_bp", None)
        rows.append({"ccy": c, "last decision": x.cb_decision or "—",
                     "hold bias": {1: "tightening", -1: "easing", 0: "neutral"}.get(getattr(x, "cb_hold_bias", 0), "—"),
                     "2Y change 20d (bp)": (y.value if y is not None and y.usable else None)})
    return pd.DataFrame(rows).set_index("ccy")


def power_note(ic_target: float = 0.05) -> str:
    """Rough days needed before a true rank IC of ic_target is distinguishable from 0 (2 SE), 6 currencies."""
    sd = 1 / np.sqrt(5)  # sd of a 6-point Spearman under the null ≈ 0.447
    neff = (2 * sd / ic_target) ** 2
    return (f"Detecting a true rank IC of {ic_target:.2f} needs ≈{neff:.0f} independent observations: "
            f"≈{neff / 250:.1f} years at the 1-day horizon, ≈{neff * 5 / 250:.1f} years at 5 days.")
