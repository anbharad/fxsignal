"""v13 rate-differential swing — exactly as pre-registered in research/v13_rate_swing_preregistration.md.

Research replay only (dev 2021–2023). Causality: yields dated D used from D + 2 business days; D1/ATR/EMA from the last
New York close before 09:00 Berlin; exits and stops evaluated on M5 bid/ask after entry only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .candles import resample_ny, with_close_time
from .indicators import atr_wilder
from .macro import score_2y
from .params import P, pip_size
from .replay import resample
from .timeutil import berlin_dt

PAIRS = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF", "EUR/CHF", "EUR/AUD"]
SLIP = {**P["P32_slippage_pips"], "AUD/USD": 0.2}
MAX_OPEN, TIME_STOP_DAYS, ATR_MULT, MARKUP = 3, 20, 1.5, 0.025


class PairSeries:
    def __init__(self, m5: pd.DataFrame):
        self.m5 = m5
        self.t = m5.index.tz_convert("UTC").tz_localize(None).to_numpy()
        self.bo, self.bl, self.bh = m5["bid_open"].to_numpy(), m5["bid_low"].to_numpy(), m5["bid_high"].to_numpy()
        self.ao, self.al, self.ah = m5["ask_open"].to_numpy(), m5["ask_low"].to_numpy(), m5["ask_high"].to_numpy()
        d1 = resample_ny(resample(m5, "1h"), "D1")
        self.d1_ct = pd.DatetimeIndex(d1["close_time"]).tz_convert("UTC").tz_localize(None).to_numpy()
        self.d1_close = d1["close"].to_numpy()
        self.atr = atr_wilder(d1).to_numpy()
        self.ema20 = d1["close"].ewm(span=20, adjust=False).mean().to_numpy()

    def d1_asof(self, t: pd.Timestamp) -> int:
        return int(np.searchsorted(self.d1_ct, t.to_datetime64(), side="right")) - 1

    def bar_at(self, t: pd.Timestamp, max_wait_min: int = 30) -> int | None:
        k = int(np.searchsorted(self.t, t.to_datetime64(), side="left"))
        if k < len(self.t) and (self.t[k] - t.to_datetime64()) <= np.timedelta64(max_wait_min, "m"):
            return k
        return None


def yield_state(y: pd.DataFrame, d: date) -> dict:
    """Per currency: (delta20_bp, latest_level) from yields dated <= d - 2 business days."""
    cutoff = pd.Timestamp(d) - 2 * pd.offsets.BDay()
    out = {}
    for c in y.columns:
        s = y[c].dropna()
        s = s[s.index <= cutoff]
        if len(s) >= 21:
            out[c] = ((s.iloc[-1] - s.iloc[-21]) * 100, float(s.iloc[-1]))
    return out


@dataclass
class Pos:
    pair: str
    direction: int
    entry_k: int
    entry: float
    sl: float
    risk: float
    entry_day_idx: int
    entry_date: date
    carry_rate: float
    score: int
    spread: float
    scan_k: int = field(default=0)


def run(m5_by_pair: dict[str, pd.DataFrame], yields: pd.DataFrame, start: str, end: str, mode: str = "v13",
        exclude_ccy: tuple = (), credit_carry: bool = False, markup: float = MARKUP) -> pd.DataFrame:
    """mode: "v13" (pre-registered) or diagnostic benchmarks "ema_only" (direction = D1 close vs EMA20, no yields),
    "yield_only" (no EMA20 filter). exclude_ccy drops currencies' yields (e.g. CHF point-in-time audit).
    credit_carry / markup: financing sensitivity only."""
    ps = {p: PairSeries(m) for p, m in m5_by_pair.items()}
    days = [x.date() for x in pd.bdate_range(start, end)]
    open_: dict[str, Pos] = {}
    trades = []

    def close(pos: Pos, k: int, price: float, how: str):
        s = ps[pos.pair]
        exit_t = pd.Timestamp(s.t[k]).tz_localize("UTC") if pd.Timestamp(s.t[k]).tzinfo is None else pd.Timestamp(s.t[k])
        nights = max(0, (exit_t.tz_convert("Europe/Berlin").date() - pos.entry_date).days)
        fin = pos.entry * pos.carry_rate / 365 * nights
        r = ((price - pos.entry) * pos.direction - fin) / pos.risk
        trades.append({"pair": pos.pair, "date": pos.entry_date, "direction": pos.direction, "score": pos.score,
                       "order_time": pd.Timestamp(s.t[pos.entry_k]).tz_localize("UTC") if pd.Timestamp(s.t[pos.entry_k]).tzinfo is None else pd.Timestamp(s.t[pos.entry_k]),
                       "exit_time": exit_t, "entry": pos.entry, "exit": price, "sl": pos.sl, "risk_price": pos.risk,
                       "stop_pips": pos.risk / pip_size(pos.pair), "nights": nights, "fin_r": fin / pos.risk, "r": r,
                       "exit_how": how, "spread": pos.spread, "slip_px": SLIP.get(pos.pair, 0.5) * pip_size(pos.pair)})

    def scan_stops(pos: Pos, upto_k: int) -> bool:
        """Check stop on bars [scan_k, upto_k). Returns True if closed."""
        s = ps[pos.pair]
        slip = SLIP.get(pos.pair, 0.5) * pip_size(pos.pair)
        for k in range(pos.scan_k, upto_k):
            if pos.direction > 0:
                op, lo = s.bo[k], s.bl[k]
                if k > pos.entry_k and op <= pos.sl:
                    close(pos, k, op - slip, "SL_GAP"); return True
                if lo <= pos.sl:
                    close(pos, k, pos.sl - slip, "SL"); return True
            else:
                op, hi = s.ao[k], s.ah[k]
                if k > pos.entry_k and op >= pos.sl:
                    close(pos, k, op + slip, "SL_GAP"); return True
                if hi >= pos.sl:
                    close(pos, k, pos.sl + slip, "SL"); return True
        pos.scan_k = upto_k
        return False

    for di, d in enumerate(days):
        t = berlin_dt(d, "09:00")
        ys = {c: v for c, v in yield_state(yields, d).items() if c not in exclude_ccy}
        sig = {}
        for p in ps:
            b, q = p.split("/")
            if mode == "ema_only":
                s_ = ps[p]
                j = s_.d1_asof(t)
                if j >= 20:
                    S = 2 if s_.d1_close[j] > s_.ema20[j] else -2
                    lvl = (ys[b][1] - ys[q][1]) if (b in ys and q in ys) else 0.0
                    sig[p] = (S, 0.0, lvl)
            elif b in ys and q in ys:
                S = score_2y(ys[b][0]) - score_2y(ys[q][0])
                sig[p] = (S, abs(ys[b][0] - ys[q][0]), ys[b][1] - ys[q][1])
        # 1) manage open positions up to 09:00 today, then 09:00 exits
        for p, pos in list(open_.items()):
            s = ps[p]
            k = s.bar_at(t)
            upto = k if k is not None else int(np.searchsorted(s.t, t.to_datetime64(), side="left"))
            if scan_stops(pos, upto):
                del open_[p]
                continue
            if k is None:
                continue
            S = sig.get(p, (0,))[0]
            disagree = (S <= 0) if pos.direction > 0 else (S >= 0)
            if disagree or di - pos.entry_day_idx >= TIME_STOP_DAYS:
                slip = SLIP.get(p, 0.5) * pip_size(p)
                px = (s.bo[k] - slip) if pos.direction > 0 else (s.ao[k] + slip)
                close(pos, k, px, "SIGNAL_EXIT" if disagree else "TIME_STOP")
                del open_[p]
        # 2) new entries
        if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2):
            continue
        cands = []
        for p, (S, spread_bp, lvl_diff) in sig.items():
            if p in open_ or abs(S) < 2:
                continue
            s = ps[p]
            j = s.d1_asof(t)
            if j < 20 or not np.isfinite(s.atr[j]):
                continue
            direction = 1 if S > 0 else -1
            if mode != "yield_only" and (s.d1_close[j] - s.ema20[j]) * direction <= 0:
                continue
            cands.append((abs(S), spread_bp, p, direction, S, lvl_diff, j))
        cands.sort(key=lambda c: (-c[0], -c[1]))
        for _, _, p, direction, S, lvl_diff, j in cands:
            if len(open_) >= MAX_OPEN:
                break
            s = ps[p]
            k = s.bar_at(t)
            if k is None:
                continue
            slip = SLIP.get(p, 0.5) * pip_size(p)
            entry = (s.ao[k] + slip) if direction > 0 else (s.bo[k] - slip)
            risk = ATR_MULT * float(s.atr[j])
            carry = (markup - direction * lvl_diff / 100) if credit_carry else max(0.0, markup - direction * lvl_diff / 100)
            open_[p] = Pos(p, direction, k, entry, entry - direction * risk, risk, di, d, carry, S,
                           float(s.ao[k] - s.bo[k]), scan_k=k)
    # close anything still open at the end of data
    for p, pos in open_.items():
        s = ps[p]
        if not scan_stops(pos, len(s.t)):
            k = len(s.t) - 1
            close(pos, k, s.bo[k] if pos.direction > 0 else s.ao[k], "DATA_END")
    return pd.DataFrame(trades)
