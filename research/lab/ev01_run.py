"""EV01 (exploratory): scheduled events vs hourly currency strength.
Calendar: US NFP + CPI (BLS release lists), FOMC decisions (federalreserve.gov), elections/referendums (hard-coded).
Questions: (1) how much bigger are event-hour moves, (2) after an event hour does strength continue or reverse,
(3) do event features improve next-hour strength prediction, (4) does skipping event hours change the edge,
(5) elections: size of moves in the result window.
usage: python research/lab/ev01_run.py <fx_h1_dir> OUT_TXT"""
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1, OUT = sys.argv[1], sys.argv[2]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------- calendar
NFP = """2014-01-10 2014-02-07 2014-03-07 2014-04-04 2014-05-02 2014-06-06 2014-07-03 2014-08-01 2014-09-05 2014-10-03
2014-11-07 2014-12-05 2015-01-09 2015-02-06 2015-03-06 2015-04-03 2015-05-08 2015-06-05 2015-07-02 2015-08-07 2015-09-04
2015-10-02 2015-11-06 2015-12-04 2016-01-08 2016-02-05 2016-03-04 2016-04-01 2016-05-06 2016-06-03 2016-07-08 2016-08-05
2016-09-02 2016-10-07 2016-11-04 2016-12-02 2017-01-06 2017-02-03 2017-03-10 2017-04-07 2017-05-05 2017-06-02 2017-07-07
2017-08-04 2017-09-01 2017-10-06 2017-11-03 2017-12-08 2018-01-05 2018-02-02 2018-03-09 2018-04-06 2018-05-04 2018-06-01
2018-07-06 2018-08-03 2018-09-07 2018-10-05 2018-11-02 2018-12-07 2019-01-04 2019-02-01 2019-03-08 2019-04-05 2019-05-03
2019-06-07 2019-07-05 2019-08-02 2019-09-06 2019-10-04 2019-11-01 2019-12-06 2020-01-10 2020-02-07 2020-03-06 2020-04-03
2020-05-08 2020-06-05 2020-07-02 2020-08-07 2020-09-04 2020-10-02 2020-11-06 2020-12-04 2021-01-08 2021-02-05 2021-03-05
2021-04-02 2021-05-07 2021-06-04 2021-07-02 2021-08-06 2021-09-03 2021-10-08 2021-11-05 2021-12-03 2022-01-07 2022-02-04
2022-03-04 2022-04-01 2022-05-06 2022-06-03 2022-07-08 2022-08-05 2022-09-02 2022-10-07 2022-11-04 2022-12-02 2023-01-06
2023-02-03 2023-03-10 2023-04-07 2023-05-05 2023-06-02 2023-07-07 2023-08-04 2023-09-01 2023-10-06 2023-11-03 2023-12-08
2024-01-05 2024-02-02 2024-03-08 2024-04-05 2024-05-03 2024-06-07 2024-07-05 2024-08-02 2024-09-06 2024-10-04 2024-11-01
2024-12-06 2025-01-10 2025-02-07 2025-03-07 2025-04-04 2025-05-02 2025-06-06 2025-07-03 2025-08-01 2025-09-05 2025-11-20
2025-12-16 2026-01-09 2026-02-11 2026-03-06 2026-04-03 2026-05-08 2026-06-05 2026-07-02 2026-08-07 2026-09-04 2026-10-02
2026-11-06 2026-12-04""".split()
CPI = """2014-01-16 2014-02-20 2014-03-18 2014-04-15 2014-05-15 2014-06-17 2014-07-22 2014-08-19 2014-09-17 2014-10-22
2014-11-20 2014-12-17 2015-01-16 2015-02-26 2015-03-24 2015-04-17 2015-05-22 2015-06-18 2015-07-17 2015-08-19 2015-09-16
2015-10-15 2015-11-17 2015-12-15 2016-01-20 2016-02-19 2016-03-16 2016-04-14 2016-05-17 2016-06-16 2016-07-15 2016-08-16
2016-09-16 2016-10-18 2016-11-17 2016-12-15 2017-01-18 2017-02-15 2017-03-15 2017-04-14 2017-05-12 2017-06-14 2017-07-14
2017-08-11 2017-09-14 2017-10-13 2017-11-15 2017-12-13 2018-01-12 2018-02-14 2018-03-13 2018-04-11 2018-05-10 2018-06-12
2018-07-12 2018-08-10 2018-09-13 2018-10-11 2018-11-14 2018-12-12 2019-01-11 2019-02-13 2019-03-12 2019-04-10 2019-05-10
2019-06-12 2019-07-11 2019-08-13 2019-09-12 2019-10-10 2019-11-13 2019-12-11 2020-01-14 2020-02-13 2020-03-11 2020-04-10
2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12 2020-12-10 2021-01-13 2021-02-10 2021-03-10
2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10 2022-01-12 2022-02-10
2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13 2023-01-12
2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13
2024-12-11 2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24
2025-12-18 2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14
2026-11-10""".split()
FOMC = """2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16 2016-01-27 2016-03-16
2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26
2017-09-20 2017-11-01 2017-12-13 2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10
2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03
2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22
2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31
2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()
FED_UNSCHED = [("2020-03-03 10:00", "emergency cut"), ("2020-03-15 17:00", "emergency cut (Sunday)"),
               ("2020-03-23 08:00", "unlimited QE"), ("2020-08-27 09:00", "Jackson Hole framework"),
               ("2025-08-22 10:00", "Jackson Hole speech")]
# elections / referendums: (ccy, vote day, label). Reaction window: from 20:00 Berlin on vote day (or Friday 20:00
# before a weekend vote) to 12:00 Berlin on the next trading day
ELECT = [("GBP", "2015-05-07", "UK general election"), ("GBP", "2016-06-23", "Brexit referendum"),
         ("USD", "2016-11-08", "US presidential"), ("EUR", "2016-12-04", "Italy referendum"),
         ("EUR", "2017-04-23", "France pres. round 1"), ("EUR", "2017-05-07", "France pres. round 2"),
         ("GBP", "2017-06-08", "UK general election"), ("EUR", "2017-09-24", "German federal"),
         ("JPY", "2017-10-22", "Japan general"), ("EUR", "2018-03-04", "Italy general"),
         ("USD", "2018-11-06", "US midterms"), ("AUD", "2019-05-18", "Australia federal"),
         ("GBP", "2019-12-12", "UK general election"), ("USD", "2020-11-03", "US presidential"),
         ("EUR", "2021-09-26", "German federal"), ("JPY", "2021-10-31", "Japan general"),
         ("EUR", "2022-04-10", "France pres. round 1"), ("EUR", "2022-04-24", "France pres. round 2"),
         ("AUD", "2022-05-21", "Australia federal"), ("USD", "2022-11-08", "US midterms"),
         ("EUR", "2024-06-30", "France legislative r1"), ("GBP", "2024-07-04", "UK general election"),
         ("EUR", "2024-07-07", "France legislative r2"), ("JPY", "2024-09-27", "LDP leadership (Ishiba)*"),
         ("JPY", "2024-10-27", "Japan general"), ("USD", "2024-11-05", "US presidential"),
         ("EUR", "2025-02-23", "German federal"), ("AUD", "2025-05-03", "Australia federal"),
         ("JPY", "2025-07-20", "Japan upper house"), ("JPY", "2025-10-04", "LDP leadership (Takaichi)")]
NY = ZoneInfo("America/New_York")


def et(day, hm):
    return pd.Timestamp(f"{day} {hm}", tz=NY).tz_convert("UTC").floor("h")


EV = pd.DataFrame([("NFP", et(d, "08:30")) for d in NFP] + [("CPI", et(d, "08:30")) for d in CPI] +
                  [("FOMC", et(d, "14:00")) for d in FOMC] + [("FED_X", et(*s.split())) for s, _ in FED_UNSCHED],
                  columns=["type", "bar"])

# ---------------- currency strength index (bp vs equal basket)
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
sp = (raw["EURUSD"]["a_close"] - raw["EURUSD"]["b_close"]).reindex(idx) / raw["EURUSD"]["m_close"].reindex(idx) * 1e4
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2013-01-01")]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
MOVE = SI.diff()                       # move during bar t
NEXT = SI.shift(-1) - SI               # move during bar t+1
T = len(SI)
loc = SI.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(SI.index.year)
pos = pd.Series(np.arange(T), index=SI.index)
EV["t"] = EV.bar.map(lambda b: pos.index.searchsorted(b))       # first bar at/after the release hour
EV = EV[EV.t < T]
EV = EV[(SI.index[EV.t.to_numpy()] - EV.bar.to_numpy()) <= pd.Timedelta("2D")]  # Sunday release -> Monday open
log(f"Calendar: {EV.type.value_counts().to_dict()} | US events 2014-2026; elections {len(ELECT)}")

usd = MOVE["USD"].to_numpy()
mask_ev = np.zeros(T, bool)
mask_ev[EV.t.to_numpy()] = True

# ---------------- 1. event-hour size + spread
log("\n1) Event hour vs the same clock hour on non-event days (USD strength move, absolute, bp)")
for ty in ["NFP", "CPI", "FOMC", "FED_X"]:
    t = EV[EV.type == ty].t.to_numpy()
    same = np.isin(HOUR, np.unique(HOUR[t])) & ~mask_ev & np.isin(WDAY, np.unique(WDAY[t]))
    log(f"  {ty:6} n={len(t):3} | event hour |move| {np.nanmean(np.abs(usd[t])):5.1f} bp vs normal "
        f"{np.nanmean(np.abs(usd[same])):4.1f} bp (x{np.nanmean(np.abs(usd[t])) / np.nanmean(np.abs(usd[same])):.1f})"
        f" | EURUSD spread at bar close {np.nanmedian(sp.reindex(SI.index).to_numpy()[t]):.2f} vs "
        f"{np.nanmedian(sp.reindex(SI.index).to_numpy()[same]):.2f} bp")

# ---------------- 2. continuation vs reversal after the event hour
log("\n2) After the event hour: does USD keep going (continuation) or give back (reversal)?")
log("   (+) = moves further in the event-hour direction, bp; baseline = non-event hours with a move of similar size")
absu = np.abs(usd)
for ty in ["NFP", "CPI", "FOMC", "ALL"]:
    t = EV.t.to_numpy() if ty == "ALL" else EV[EV.type == ty].t.to_numpy()
    t = t[t + 4 < T]
    s = np.sign(usd[t])
    h1 = s * usd[t + 1]
    h24 = s * (SI["USD"].to_numpy()[t + 4] - SI["USD"].to_numpy()[t + 1])
    # size-matched baseline
    lo, hi = np.nanpercentile(absu[t], 25), np.nanpercentile(absu[t], 75)
    base = np.where(~mask_ev & (absu >= lo) & (absu <= hi) & (np.arange(T) + 4 < T))[0]
    bs = np.sign(usd[base])
    b1 = bs * usd[base + 1]
    b24 = bs * (SI["USD"].to_numpy()[base + 4] - SI["USD"].to_numpy()[base + 1])
    log(f"  {ty:5} n={len(t):3} | next hour {np.nanmean(h1):+5.2f} bp (keeps going {np.nanmean(h1 > 0):.0%}) | hours 2-4 "
        f"{np.nanmean(h24):+5.2f} bp || same-size normal hours: next {np.nanmean(b1):+5.2f}, 2-4h {np.nanmean(b24):+5.2f}"
        f" (keeps going {np.nanmean(b1 > 0):.0%})")
    yrs = pd.Series(h1).groupby(YEAR[t]).mean()
    if ty == "ALL":
        log(f"        per year next-hour continuation >0 in {(yrs > 0).sum()}/{len(yrs)} years; t-stat "
            f"{np.nanmean(h1) / (np.nanstd(h1) / np.sqrt(len(h1))):+.2f}")

# ---------------- 3./4. model with event features
ev_next = np.zeros(T)
ev_next[np.clip(EV.t.to_numpy() - 1, 0, None)] = 1          # a scheduled US event falls in the NEXT hour (known ahead)
ev_now = mask_ev.astype(float)                               # the hour just closed was an event hour
since = np.full(T, 99.0)
last = -999
for i in range(T):
    if mask_ev[i]:
        last = i
    since[i] = min(i - last, 99)
clean = {f"m{k}": SI - SI.shift(k) for k in (1, 2, 4, 8, 24, 120)}
rows = []
for j, c in enumerate(CCY):
    d = pd.DataFrame({k: v[c].to_numpy() for k, v in clean.items()})
    d["hour"], d["wday"], d["year"], d["t"], d["ci"] = HOUR, WDAY, YEAR, np.arange(T), j
    d["is_usd"] = float(c == "USD")
    d["ev_next"], d["ev_now"], d["since_ev"] = ev_next, ev_now, since
    d["ev_move"] = ev_now * usd * (1.0 if c == "USD" else -0.2)   # signed USD event-hour move as seen by this ccy
    d["y"] = NEXT[c].to_numpy()
    rows.append(d)
D = pd.concat(rows, ignore_index=True).dropna(subset=["y"])
BASE = list(clean.keys()) + ["hour", "wday"]
EVF = ["is_usd", "ev_next", "ev_now", "since_ev", "ev_move"]


def walk(fe):
    pred = np.full((T, 6), np.nan)
    for yr in range(2015, 2027):
        tr, te = D[D.year < yr], D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-50, 50))
        pred[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    return pred


A = NEXT.to_numpy()


def score(P, label, sel):
    ok = sel & (YEAR >= 2015) & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    p, a = P[ok], A[ok]
    i = np.arange(len(p))
    edge = a[i, p.argmax(1)] - a[i, p.argmin(1)]
    yrs = pd.Series(edge).groupby(YEAR[ok]).mean()
    log(f"  {label:44} n={ok.sum():6} corr {np.corrcoef(p.ravel(), a.ravel())[0, 1]:+.3f} | strongest-minus-weakest "
        f"{edge.mean():+.2f} bp | yrs>0 {(yrs > 0).sum()}/{len(yrs)}")


log("\n3) Next-hour strength model, walk-forward 2015-2026: does knowing the event schedule help?")
p0 = walk(BASE)
p1 = walk(BASE + EVF)
allh = np.ones(T, bool)
after = np.zeros(T, bool)
after[EV.t.to_numpy()] = True                    # predicting the hour right after an event hour
before = ev_next.astype(bool)                    # predicting the event hour itself
for P, lab in [(p0, "CLEAN+TIME"), (p1, "CLEAN+TIME+EVENTS")]:
    score(P, f"{lab} | all hours", allh)
    score(P, f"{lab} | predicting the event hour", before)
    score(P, f"{lab} | predicting the hour after", after)
log("\n4) Skip rule: no new trade for the event hour and the hour after")
skip = before | after
score(p0, "CLEAN+TIME | all hours except event windows", ~skip)

# ---------------- 5. elections
log("\n5) Elections/referendums: own-currency strength move over the result window (vote-day 20:00 Berlin, or the "
    "Friday before a weekend vote, to 12:00 Berlin next trading day)")
big = []
for c, day, lab in ELECT:
    d = pd.Timestamp(day, tz="Europe/Berlin")
    start = d + pd.Timedelta(hours=20)
    if lab.endswith("*"):                      # result known during the Berlin morning of the vote day
        start = d + pd.Timedelta(hours=7)
    elif d.dayofweek >= 5:
        start = d - pd.Timedelta(days=d.dayofweek - 4) + pd.Timedelta(hours=20)
    nxt = d + pd.offsets.BDay(1)
    end = pd.Timestamp(nxt.date(), tz="Europe/Berlin") + pd.Timedelta(hours=12)
    a, b = SI.index.searchsorted(start), SI.index.searchsorted(end)
    if b >= T or a >= b:
        continue
    mv = SI[c].iloc[b] - SI[c].iloc[a - 1]
    # typical same-length window move for that currency
    n = b - a + 1
    typ = (SI[c] - SI[c].shift(n)).abs().median()
    big.append(abs(mv) / typ)
    log(f"  {day} {lab:28} {c}: {mv:+7.1f} bp over {n:2}h (typical |move| for {n}h {typ:4.1f} bp, x{abs(mv) / typ:.1f})")
log(f"  median size vs typical: x{np.median(big):.1f}; elections bigger than 3x typical: {np.mean(np.array(big) > 3):.0%}")
Path(OUT).write_text("\n".join(lines))
