"""Learning/sensitivity run (NOT a pre-registered candidate): ML02 out-of-sample signals traded with a fixed 1:3
stop/target instead of the 5-day hold.

Entry: 07:00 UTC on a signal day (p >= 0.55 long base / p <= 0.45 short base), one open position per pair.
Stop = 1 x trailing 20-day std of daily (07:00->07:00) pair log returns; target = 3 x that.
Path: H1 closes of each currency vs USD (crosses synthetic from the legs) -> stop/target checked on H1 closes.
Max hold 5 trading days (primary) or 20 (info). Costs: CFD as ML02 (half spread at entry and exit + 0.2 bp slippage
each side + 1.5% p.a. financing per calendar night).
usage: python research/lab/ml02_13_run.py <h1_dir> <ml02_predictions.csv.gz> <out_json>
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1, PRED, OUT = sys.argv[1:4]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
PAIRS = list(itertools.combinations(CCY, 2))
SLIP, FEE = 0.2e-4, 0.015
rng = np.random.default_rng(13)

raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
op = {p: h["m_open"].reindex(idx) for p, h in raw.items()}
hsp = {p: ((h["a_open"] - h["b_open"]) / 2 / h["m_open"]).reindex(idx).ffill() for p, h in raw.items()}
LC = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                   "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
LEG = {"USD": 0 * hsp["EURUSD"], "EUR": hsp["EURUSD"], "GBP": hsp["GBPUSD"], "JPY": hsp["USDJPY"], "CHF": hsp["USDCHF"],
       "AUD": hsp["EURUSD"] + hsp["EURAUD"]}
DIRECT = {("EUR", "CHF"): hsp["EURCHF"], ("EUR", "AUD"): hsp["EURAUD"]}
tnum = idx.asi8 if idx.asi8.max() > 1e17 else idx.as_unit("ns").asi8

pr = pd.read_csv(PRED, parse_dates=["date"])
days = pd.DatetimeIndex(sorted(pr.date.unique()))
t07 = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} 07:00", tz="UTC") for d in days])
pos07 = np.searchsorted(idx, t07)                      # first H1 bar at/after 07:00
pos07 = np.minimum(pos07, len(idx) - 1)
ROLL = pd.date_range("2013-01-01", "2024-03-01", freq="D")
ROLL = ROLL[ROLL.dayofweek < 5]
roll_t = (ROLL + pd.Timedelta(hours=23)).tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="shift_forward") \
    .tz_convert("UTC").as_unit("ns").asi8
roll_c = np.cumsum(np.where(ROLL.dayofweek == 2, 3, 1))


def nights(a, b):
    def cum(t):
        i = np.searchsorted(roll_t, t, side="right")
        return np.where(i > 0, roll_c[np.maximum(i - 1, 0)], 0)
    return cum(b) - cum(a)


def run(model, hold_days, rand_dir=None):
    res = []
    for k, (b, q) in enumerate(PAIRS):
        name = f"{b}{q}"
        path = (LC[b] - LC[q]).to_numpy()
        hs = (DIRECT.get((b, q), LEG[b] + LEG[q])).to_numpy()
        g = pr[pr.pair == name].set_index("date").reindex(days)
        p = g[model].to_numpy()
        lv07 = path[pos07]
        d07 = pd.Series(lv07, index=days).diff()
        sig20 = d07.rolling(20, min_periods=15).std().shift(1).to_numpy()
        sig = np.where(p >= 0.55, 1, np.where(p <= 0.45, -1, 0))
        if rand_dir is not None:
            sig = np.where(sig != 0, rand_dir[k][: len(sig)], 0)
        busy_until = -1
        for i, d in enumerate(days):
            if sig[i] == 0 or not np.isfinite(sig20[i]) or pos07[i] <= busy_until or i + hold_days >= len(days):
                continue
            j0 = pos07[i]
            jend = pos07[i + hold_days]
            e = lv07[i]
            R = sig20[i]
            dr = sig[i]
            stop, tgt = e - dr * R, e + dr * 3 * R
            seg = path[j0:jend + 1] * dr
            hit_s = np.flatnonzero(seg <= stop * dr)
            hit_t = np.flatnonzero(seg >= tgt * dr)
            js = hit_s[0] if len(hit_s) else 10 ** 9
            jt = hit_t[0] if len(hit_t) else 10 ** 9
            if js == 10 ** 9 and jt == 10 ** 9:
                jx, et = len(seg) - 1, 2
            elif js <= jt:
                jx, et = js, 0
            else:
                jx, et = jt, 1
            xi = j0 + jx
            gross = (path[xi] - e) * dr / R
            cost = (hs[j0] + hs[xi] + 2 * SLIP) / R + nights(tnum[j0:j0 + 1], tnum[xi:xi + 1])[0] * FEE / 365 / R
            res.append((d, name, dr, gross, gross - cost, et))
            busy_until = xi
    return pd.DataFrame(res, columns=["date", "pair", "d", "R_gross", "R_cfd", "etype"])


def summ(t):
    t = t[(t.date >= "2016-01-01") & (t.date < "2021-01-01")]
    if not len(t):
        return {}
    w = t.R_cfd > 0
    ex = t.etype.value_counts(normalize=True)
    m = t.groupby(t.date.dt.to_period("M")).R_cfd.agg(["sum", "count"])
    s, c = m["sum"].to_numpy(), m["count"].to_numpy()
    ii = rng.integers(0, len(m), (2000, len(m)))
    bm = s[ii].sum(1) / c[ii].sum(1)
    return {"n": int(len(t)), "win": float(w.mean()), "target": float(ex.get(1, 0)), "stop": float(ex.get(0, 0)),
            "timeout": float(ex.get(2, 0)), "avg_win": float(t.R_cfd[w].mean()), "avg_loss": float(-t.R_cfd[~w].mean()),
            "gross": float(t.R_gross.mean()), "cfd": float(t.R_cfd.mean()),
            "cfd_ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            "subs": {k: float(t[(t.date >= a) & (t.date < b)].R_cfd.mean()) for k, (a, b) in
                     {"2016-17": ("2016", "2018"), "2018-19": ("2018", "2020"), "2020": ("2020", "2021")}.items()}}


out = {}
for model in ("p_logit", "p_lgbm"):
    for hd in (5, 20):
        t = run(model, hd)
        s = summ(t)
        cmp = t[t.date >= "2021-01-01"]
        s["cmp_cfd"] = float(cmp.R_cfd.mean()) if len(cmp) else None
        # random-direction baseline: same entry days/pairs, random sides (300 draws), gross mean R in dev
        base = []
        for _ in range(300):
            rd = [rng.choice([-1, 1], len(days)) for _ in PAIRS]
            tb = run(model, hd, rd)
            tb = tb[(tb.date >= "2016-01-01") & (tb.date < "2021-01-01")]
            base.append(tb.R_gross.mean())
        s["random_p95_gross"] = float(np.percentile(base, 95))
        s["random_p50_gross"] = float(np.percentile(base, 50))
        out[f"{model}_hold{hd}"] = s
        print(model, hd, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "subs"},
              {k: round(v, 3) for k, v in s["subs"].items()}, flush=True)
json.dump(out, open(OUT, "w"), indent=1)
