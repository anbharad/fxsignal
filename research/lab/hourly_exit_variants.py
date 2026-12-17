"""Exploratory: hourly algos built on the next-hour pull-back finding (rulebook parked).
A1 rule:  at 17, 20, 21, 22 Berlin, short the last hour's strongest currency vs long the weakest, hold 1 hour.
A2 ML:    LightGBM regression predicts each currency's next-hour move vs the 6-currency average from hourly features;
          trade strongest-vs-weakest PREDICTED pair only if the predicted gap > the trade's cost. Walk-forward: retrain
          every January on all earlier hours (2010 ..), test 2013 .. 2026.
Costs per round trip (bp of notional): pair spread at entry (direct quote if we have it, else both USD legs) plus
  Capital.com: +0.3 pip markup and 0.2 pip slippage per side;  raw ECN best: half spread + 0.35 bp/side commission.
Data: Dukascopy H1 bid/ask 2009-07 .. 2026-12-16.
usage: python research/lab/hourly_algo.py <h1_dir> OUT_TXT"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1, OUT = sys.argv[1], sys.argv[2]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
hs = {p: ((h["a_close"] - h["b_close"]) / 2 / h["m_close"]).reindex(idx).ffill() for p, h in raw.items()}  # half spread
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
keep = (L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy()
L = L[keep]
HS = {k: v[keep] for k, v in hs.items()}
LEG = {"USD": 0 * HS["EURUSD"], "EUR": HS["EURUSD"], "GBP": HS["GBPUSD"], "JPY": HS["USDJPY"], "CHF": HS["USDCHF"],
       "AUD": HS["EURUSD"] + HS["EURAUD"]}
DIRECT = {("EUR", "CHF"): HS["EURCHF"], ("EUR", "AUD"): HS["EURAUD"]}
PAIR_HS = {}
for a, b in itertools.permutations(CCY, 2):
    PAIR_HS[(a, b)] = (DIRECT.get((a, b)) if (a, b) in DIRECT else DIRECT.get((b, a)) if (b, a) in DIRECT
                       else LEG[a] + LEG[b]).to_numpy()
rel = lambda d: d.sub(d.mean(axis=1), axis=0)
R1 = rel(L - L.shift(1))
NEXT = rel(L.shift(-1) - L).to_numpy()
loc = L.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(L.index.year)
T = len(L)
PIP_BP = 1.0                          # ~1 pip ~ 1 bp for majors (0.01 JPY on ~110-150 ~ 0.7-0.9 bp)


def cost_bp(t, a, b, broker):
    spread = 2 * PAIR_HS[(a, b)][t] * 1e4                     # full spread, round trip
    if broker == "capital":
        return spread + 2 * (0.3 + 0.2) * PIP_BP
    if broker == "raw":
        return 0.5 * spread + 2 * 0.35 + 2 * 0.1 * PIP_BP
    return 0.0


def report(name, trades, lines):
    df = pd.DataFrame(trades, columns=["t", "long", "short", "gross_bp", "cap_bp", "raw_bp"])
    if not len(df):
        lines.append(f"{name}: no trades")
        return
    yrs = YEAR[df.t]
    n_years = len(np.unique(yrs))
    lines.append(f"\n== {name} == {len(df):,} trades ({len(df) / n_years:,.0f}/yr) | win (gross) {(df.gross_bp > 0).mean():.1%}")
    for col, lab in (("gross_bp", "no costs"), ("cap_bp", "Capital.com"), ("raw_bp", "raw ECN best")):
        per = df[col].mean()
        yr_sum = df.groupby(yrs)[col].sum()
        lines.append(f"   {lab:13}: {per:+.2f} bp/trade | {yr_sum.mean():+.0f} bp/yr at 1x notional "
                     f"(= {yr_sum.mean() / 100 * 10:+.1f}%/yr at 10x leverage) | positive years {(yr_sum > 0).sum()}/{len(yr_sum)}")
    lines.append("   by year, Capital.com bp/yr at 1x: " + ", ".join(f"{y}: {v:+.0f}" for y, v in df.groupby(yrs).cap_bp.sum().items()))



lines = [f"H1 {L.index[0].date()} .. {L.index[-1].date()} | exits: take profit once gross >= Capital.com cost + 0.5 bp"]
Lv = L.to_numpy() * 1e4
BERLIN_H, BERLIN_WD = HOUR, WDAY
roll = ((BERLIN_H == 23) * np.where(BERLIN_WD == 2, 3, 1)).astype(float)       # rollover nights crossed (Wed x3)
roll_cum = np.r_[0, np.cumsum(roll)]
FIN_BP = 1.5 / 365 * 100                                                         # 1.5% p.a. per night = 0.41 bp


def run_exit(entries, max_h, stop_bp):
    out = []
    for t, a, b in entries:
        ia, ib = CCY.index(a), CCY.index(b)
        c = cost_bp(t, a, b, "capital")
        end = min(t + max_h, T - 1)
        path = (Lv[t + 1:end + 1, ia] - Lv[t + 1:end + 1, ib]) - (Lv[t, ia] - Lv[t, ib])
        if len(path) == 0 or np.isnan(path).any():
            continue
        hit_tp = np.flatnonzero(path >= c + 0.5)
        hit_sl = np.flatnonzero(path <= -stop_bp) if stop_bp else np.array([], int)
        k_tp = hit_tp[0] if len(hit_tp) else 10 ** 9
        k_sl = hit_sl[0] if len(hit_sl) else 10 ** 9
        k = min(k_tp, k_sl, len(path) - 1)
        why = "tp" if k == k_tp else ("stop" if k == k_sl else "timeout")
        nights = roll_cum[t + k + 2] - roll_cum[t + 1]
        fill = (c + 0.5) if why == "tp" and max_h > 1 else path[k]     # take-profit limit order fills at its level
        net = fill - c - nights * FIN_BP
        out.append((t, k + 1, fill, net, why))
    return pd.DataFrame(out, columns=["t", "hours", "gross", "net", "why"])


def summarise(name, df):
    w = df.net > 0
    yrs = YEAR[df.t]
    ys = df.groupby(yrs).net.sum()
    lines.append(f"   {name:34} win {w.mean():5.1%} | avg win {df.net[w].mean():+6.2f} / avg loss {df.net[~w].mean():+7.2f} bp | "
                 f"net {df.net.mean():+6.2f} bp/trade | worst {df.net.min():+7.0f} bp | avg hold {df.hours.mean():5.1f} h | "
                 f"tp {(df.why == 'tp').mean():.0%} timeout {(df.why == 'timeout').mean():.0%} | +years {(ys > 0).sum()}/{len(ys)}")


r1 = R1.to_numpy()
A1 = []
for t in np.flatnonzero(np.isin(HOUR, [17, 20, 21, 22]) & (YEAR >= 2013)):
    if t + 1 >= T or np.isnan(r1[t]).any():
        continue
    A1.append((t, CCY[int(np.argmin(r1[t]))], CCY[int(np.argmax(r1[t]))]))
# ---------------------------------------------------------------- A2 ML
feat = {}
for k, lab in ((1, "m1"), (4, "m4"), (24, "m24")):
    feat[lab] = rel(L - L.shift(k)) * 1e4
first = L.groupby(L.index.floor("D")).transform("first")
feat["mday"] = rel(L - first) * 1e4
vol = (R1 * 1e4).abs().rolling(24, min_periods=12).mean()
feat["vol24"] = vol
feat["m1_over_vol"] = feat["m1"] / vol.replace(0, np.nan)
rows = []
for j, c in enumerate(CCY):
    d = pd.DataFrame({k: v[c].to_numpy() for k, v in feat.items()})
    d["hour"], d["wday"], d["year"], d["t"], d["ci"] = HOUR, WDAY, YEAR, np.arange(T), j
    d["spread_leg"] = LEG[c].to_numpy() * 1e4
    d["y"] = NEXT[:, j] * 1e4
    rows.append(d)
D = pd.concat(rows, ignore_index=True).dropna()
FE = ["m1", "m4", "m24", "mday", "vol24", "m1_over_vol", "hour", "wday", "spread_leg"]
pred = np.full((T, 6), np.nan)
for yr in range(2013, 2027):
    tr = D[D.year < yr]
    te = D[D.year == yr]
    m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
    m.fit(tr[FE], tr.y.clip(-50, 50))
    pred[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[FE])
    print("trained", yr, flush=True)

A2 = []
for t in np.flatnonzero(YEAR >= 2013):
    p = pred[t]
    if t + 1 >= T or np.isnan(p).any():
        continue
    a, b = CCY[int(np.argmax(p))], CCY[int(np.argmin(p))]
    if (p.max() - p.min()) > cost_bp(t, a, b, "capital"):
        A2.append((t, a, b))
for name, ent in (("A1 rule", A1), ("A2 ML", A2)):
    lines.append(f"\n== {name}: {len(ent):,} entries 2013-2026 (Capital.com costs + overnight fee) ==")
    base = run_exit(ent, 1, None)
    summarise("original: exit after 1 hour", base)
    for lab, mh, sl in (("TP at cost, no stop, max 1 day", 24, None), ("TP at cost, no stop, max 5 days", 120, None),
                        ("TP at cost, no stop, max 20 days", 480, None), ("TP at cost, stop -20 bp, max 1 day", 24, 20)):
        summarise(lab, run_exit(ent, mh, sl))
Path(OUT).write_text("\n".join(lines))
print("\n".join(lines))
