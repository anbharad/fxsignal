"""Macro scoring (§1–§4, §6). Only status-A, non-stale inputs are scored. Missing -> currency DATA BLOCKED."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .params import CURRENCIES, P, split

# Threshold convention for the spec's interval gaps (e.g. 14.9 vs 15): thresholds are lower bounds on the
# unrounded value. This is a pending open decision (blueprint §5.1 "threshold precision").


@dataclass
class Obs:
    value: Optional[float]
    status: str = "A"          # A actual / F forecast / P pending
    stale: bool = False
    timestamp: Optional[str] = None
    source: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self.value is not None and self.status == "A" and not self.stale


@dataclass
class CurrencyInputs:
    cb_decision: Optional[str] = None      # "hike" | "hold" | "cut"
    cb_hold_bias: int = 0                  # live only: +1 tightening / 0 / -1 easing
    y2_change_20d_bp: Optional[Obs] = None
    cpi_latest: Optional[Obs] = None
    cpi_prior: Optional[Obs] = None
    pmi: Optional[Obs] = None              # AUD: average of AU composite and China NBS mfg, computed upstream
    cot_pct: Optional[Obs] = None          # 0..100 percentile over 156 weeks


def score_cb(decision, bias, replay: bool):
    if decision == "hike":
        return 2
    if decision == "cut":
        return -2
    if decision == "hold":
        return 0 if replay else int(max(-1, min(1, bias)))
    return None


def score_2y(bp):
    if bp >= 15: return 2
    if bp >= 5: return 1
    if bp > -5: return 0
    if bp > -15: return -1
    return -2


def score_inf(ccy, latest, prior):
    lo, hi = P["inflation_bands"][ccy]
    if latest > hi:
        return 2 if latest > prior else 1
    if latest < lo:
        return -2 if latest < prior else -1
    return 0


def score_gro(pmi):
    if pmi >= 53: return 2
    if pmi >= 51: return 1
    if pmi >= 49: return 0
    if pmi >= 47: return -1
    return -2


def score_pos(pct):
    if pct <= 10: return 1
    if pct >= 90: return -1
    return 0


RSK_TABLE = {
    "RISK-OFF": {"USD": 1, "EUR": -1, "GBP": -1, "JPY": 2, "CHF": 2, "AUD": -2},
    "NEUTRAL": {c: 0 for c in CURRENCIES},
    "RISK-ON": {"USD": -1, "EUR": 1, "GBP": 1, "JPY": -1, "CHF": -1, "AUD": 2},
}


def vix_regime(vix_close: float, vix_5d_change: float) -> str:
    if vix_close >= 20 and vix_5d_change >= 2.0:
        return "RISK-OFF"
    if vix_close <= 16 and vix_5d_change <= 0:
        return "RISK-ON"
    return "NEUTRAL"


@dataclass
class CurrencyScore:
    factors: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    score: Optional[float] = None

    @property
    def blocked(self) -> bool:
        return bool(self.missing)


def score_currency(ccy: str, x: CurrencyInputs, regime: Optional[str], replay: bool = False,
                   pmi_available: bool = True) -> CurrencyScore:
    cs = CurrencyScore()
    f = cs.factors
    f["CB"] = score_cb(x.cb_decision, x.cb_hold_bias, replay)
    f["2Y"] = score_2y(x.y2_change_20d_bp.value) if x.y2_change_20d_bp and x.y2_change_20d_bp.usable else None
    if x.cpi_latest and x.cpi_prior and x.cpi_latest.usable and x.cpi_prior.usable:
        f["INF"] = score_inf(ccy, x.cpi_latest.value, x.cpi_prior.value)
    else:
        f["INF"] = None
    if pmi_available:
        f["GRO"] = score_gro(x.pmi.value) if x.pmi and x.pmi.usable else None
    f["RSK"] = RSK_TABLE[regime][ccy] if regime else None
    f["POS"] = score_pos(x.cot_pct.value) if x.cot_pct and x.cot_pct.usable else None
    cs.missing = [k for k, v in f.items() if v is None]
    if cs.blocked:
        return cs
    w = P["macro_weights"]
    total = sum(w[k] * v for k, v in f.items())
    if not pmi_available:  # replay limitation §24B: omit F-GRO and renormalise
        total /= (1 - w["GRO"])
    cs.score = round(total, 4)
    return cs


def tier(abs_score: float) -> str:
    s = round(abs_score, 2)
    t1, t2, t3, t4 = P["P26_tiers"]
    if s <= t1: return "SKIP"
    if s <= t2: return "WATCH"
    if s <= t3: return "STRONG WATCH"
    if s <= t4: return "A"
    return "A+"


@dataclass
class PairScore:
    pair: str
    score: Optional[float]
    direction: int
    tier: str
    code: Optional[str] = None


def pair_score(pair: str, scores: dict[str, CurrencyScore]) -> PairScore:
    b, q = split(pair)
    if scores[b].blocked or scores[q].blocked:
        return PairScore(pair, None, 0, "SKIP", "DATA")
    s = scores[b].score - scores[q].score
    d = 1 if s > 0 else (-1 if s < 0 else 0)
    ps = PairScore(pair, round(s, 4), d, tier(abs(s)))
    if pair == "EUR/AUD":  # §6 independent leg filter
        e, a = scores["EUR"].score, scores["AUD"].score
        ok = (d > 0 and e > 0 and a < 0) or (d < 0 and e < 0 and a > 0)
        if not ok:
            ps.code = "SKIP_EURAUD_LEG"
    return ps
