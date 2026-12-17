"""EV02 (exploratory): full economic calendar (Forex Factory 2007-2025-04, user-supplied CSV) vs hourly currency strength.
Calendar cleaning: the CSV's clock time is a placeholder (00:00 Tehran) for ~35% of rows; those get the event's usual
local release time (mode of correctly-timed rows of the same event, same year if possible). Each event gets a 3-hour
window (bar before, scheduled bar, bar after) to absorb +-1h timing errors. Surprise z = (actual - forecast) / std of
that event's PAST surprises (expanding, >= 6 prior), signed by Forex Factory's 'usual effect' (good for currency = +).
Follow-through is measured only from the END of the window (entry 1-2h after the release): no look-ahead.
usage: python research/lab/ev02_run.py <fx_h1_dir> <calendar_csv> OUT_TXT"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

H1, CAL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
TZ = {"USD": "America/New_York", "EUR": "Europe/Berlin", "GBP": "Europe/London", "JPY": "Asia/Tokyo",
      "CHF": "Europe/Zurich", "AUD": "Australia/Sydney"}
COST = 4.3      # bp per trade at Capital.com, from the HOURLY test (gross +1.17 -> net -3.09 ... per leg pair)
CB = re.compile(r"Rate$|Rate Statement|Statement|Press Conference|Policy Assessment|Bank Rate|Cash Rate|"
                r"Overnight Call|Refinancing|Funds Rate|Libor Rate|Monetary Policy Summary|Outlook Report", re.I)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------- calendar
c = pd.read_csv(CAL)
c = c[c.Currency.isin(CCY) & c.Impact.isin(["High Impact Expected", "Medium Impact Expected"])].copy()
c["ld"] = c.DateTime.str[:10]
c = c[c.ld >= "2012-06-01"]
c["placeholder"] = c.DateTime.str[11:19].eq("00:00:00")
c["utc_raw"] = pd.to_datetime(c.DateTime, utc=True, format="ISO8601")
c["lt"] = ""
for ccy, g in c.groupby("Currency"):
    c.loc[g.index, "lt"] = g.utc_raw.dt.tz_convert(TZ[ccy]).dt.strftime("%H:%M")
c["yr"] = c.ld.str[:4]
ok = c[~c.placeholder]
mode_y = ok.groupby(["Currency", "Event", "yr"])["lt"].agg(lambda x: x.mode().iloc[0])
mode_a = ok.groupby(["Currency", "Event"])["lt"].agg(lambda x: x.mode().iloc[0])
fill = []
for i, r in c[c.placeholder].iterrows():
    k = (r.Currency, r.Event, r.yr)
    fill.append(mode_y.get(k, mode_a.get((r.Currency, r.Event), np.nan)))
c.loc[c.placeholder, "lt"] = fill
n_drop = c["lt"].isna().sum()
c = c.dropna(subset=["lt"])
c["utc"] = [pd.Timestamp(f"{d} {t}", tz=TZ[k]).tz_convert("UTC") if r else u
            for d, t, k, r, u in zip(c.ld, c["lt"], c.Currency, c.placeholder, c.utc_raw)]
log(f"Calendar rows (high+medium, 6 ccys, 2012-06..2025-04): {len(c)} | placeholder times filled "
    f"{int(c.placeholder.sum())} | dropped (no usual time known) {n_drop}")


# surprise
def num(s):
    if not isinstance(s, str):
        return np.nan
    s = s.strip().replace(",", "").replace("<", "").replace(">", "")
    m = re.match(r"^(-?[\d.]+)\s*([%KMBT]?)", s)
    return float(m.group(1)) * {"": 1, "%": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)] if m else np.nan


c["act"], c["fc"] = c.Actual.map(num), c.Forecast.map(num)
c["sgn"] = np.where(c.Detail.fillna("").str.contains("'Actual' less than 'Forecast' is good"), -1.0, 1.0)
c["raw"] = (c.act - c.fc) * c.sgn
c = c.sort_values("utc")
c["sd"] = c.groupby(["Currency", "Event"]).raw.transform(lambda x: x.shift(1).expanding(6).std())
c["z"] = (c.raw / c.sd).clip(-5, 5)
c.loc[c.sd <= 0, "z"] = np.nan
c["cb"] = c.Event.str.contains(CB)
c["high"] = c.Impact.eq("High Impact Expected")

# ---------------- currency strength index
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2013-01-01")]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
T = len(SI)
S = SI.to_numpy()
loc = SI.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(SI.index.year)
END = pd.Timestamp("2025-04-07", tz="UTC")
c = c[(c.utc >= SI.index[0]) & (c.utc < END)]
c["t"] = SI.index.searchsorted(c.utc.dt.floor("h"))          # scheduled bar
c = c[(c.t >= 2) & (c.t + 26 < T)]
c = c[(SI.index[c.t.to_numpy()] - c.utc.dt.floor("h").to_numpy()) < pd.Timedelta("3D")]
c["ci"] = c.Currency.map({k: i for i, k in enumerate(CCY)})
t0, t1 = c.t.to_numpy() - 2, c.t.to_numpy() + 1               # window = bars t-1, t, t+1 ; S[t0] = level before it
ci = c.ci.to_numpy()
c["win"] = S[t1, ci] - S[t0, ci]
for h in (1, 4, 24):
    c[f"f{h}"] = S[t1 + h, ci] - S[t1, ci]
log(f"Events in FX sample 2013-01..2025-04: {len(c)} (high {int(c.high.sum())}, central-bank {int(c.cb.sum())}) | "
    f"with surprise z: {int(c.z.notna().sum())}")

# ---------------- 1. sanity: size of own-currency move in the window
log("\n1) Own-currency 3h window move vs the same 3h clock window on days with no own-currency event (abs bp)")
own_ev = np.zeros((T, 6), bool)
own_ev[c.t.to_numpy(), ci] = True
for k, cc in enumerate(CCY):
    for lab, sel in [("high data", c.high & ~c.cb), ("central bank", c.cb & c.high)]:
        e = c[sel & (c.ci == k)]
        if len(e) < 10:
            continue
        hrs = np.unique(HOUR[e.t.to_numpy()])
        base = np.where(np.isin(HOUR, hrs) & ~own_ev[:, k])[0]
        base = base[(base >= 2) & (base + 1 < T)]
        bm = np.abs(S[base + 1, k] - S[base - 2, k]).mean()
        log(f"  {cc} {lab:12} n={len(e):4} | window |move| {e.win.abs().mean():5.1f} bp vs normal {bm:4.1f} "
            f"(x{e.win.abs().mean() / bm:.1f})")

# ---------------- 2. surprise explains the window move
z = c[c.z.notna()]
log("\n2) Does the surprise explain the move? corr(surprise z, own-currency window move)")
for k, cc in enumerate(CCY):
    e = z[z.ci == k]
    eh = e[e.high]
    log(f"  {cc} all n={len(e):4} corr {np.corrcoef(e.z, e.win)[0, 1]:+.2f} | high-impact n={len(eh):4} corr "
        f"{np.corrcoef(eh.z, eh.win)[0, 1]:+.2f} | |z|>1 moves with surprise {np.mean(np.sign(eh[eh.z.abs() > 1].z) == np.sign(eh[eh.z.abs() > 1].win)):.0%}")
top = z[z.high].groupby(["Currency", "Event"]).apply(lambda g: pd.Series({"n": len(g), "corr": np.corrcoef(g.z, g.win)[0, 1] if len(g) > 20 else np.nan, "bp_per_z": np.polyfit(g.z, g.win, 1)[0] if len(g) > 20 else np.nan})).dropna()
log("  strongest market-moving releases (bp of own-currency move per 1 unit of surprise z):")
for (cc, ev), r in top.sort_values("bp_per_z", ascending=False).head(12).iterrows():
    log(f"    {cc} {ev:36} n={int(r.n):3} corr {r['corr']:+.2f}  {r.bp_per_z:+5.1f} bp per z")

# ---------------- 3. follow-through after the window
log("\n3) After the window (entry 1-2h after the release): does the own currency keep moving with the surprise?")
log(f"   bp in the surprise direction; reference cost ~{COST} bp per trade (Capital.com, from the HOURLY test)")


def drift(e, label, sign):
    out = [f"  {label:40} n={len(e):4}"]
    for h in (1, 4, 24):
        x = sign * e[f"f{h}"]
        tt = x.mean() / (x.std() / np.sqrt(len(x)))
        out.append(f"{h:2}h {x.mean():+5.2f} (t {tt:+4.1f})")
    yrs = (sign * e.f4).groupby(e.utc.dt.year).mean()
    out.append(f"| 4h >0 in {(yrs > 0).sum()}/{len(yrs)} yrs")
    log(" ".join(out))


zh = z[z.high]
drift(zh, "high impact, any surprise", np.sign(zh.z))
for th in (1, 2):
    e = zh[zh.z.abs() > th]
    drift(e, f"high impact, |z| > {th}", np.sign(e.z))
for k, cc in enumerate(CCY):
    e = zh[(zh.ci == k) & (zh.z.abs() > 1)]
    if len(e) > 30:
        drift(e, f"  {cc} high, |z| > 1", np.sign(e.z))
e = c[c.high & c.cb]
drift(e, "central bank: with the window move", np.sign(e.win))
e = c[c.high & ~c.cb]
drift(e, "high data: with the window move", np.sign(e.win))
big = c[c.high & (c.win.abs() > c.win.abs().quantile(0.8))]
drift(big, "biggest 20% window moves: continue?", np.sign(big.win))

# ---------------- 4. simple surprise-following rule after costs (pre-set variants only)
log("\n4) Rule: after a high-impact release with |z| > threshold, buy the currency (sell if negative) vs the basket at the"
    " end of the window, hold H hours")
for th in (1.0, 2.0):
    for h in (4, 24):
        e = zh[zh.z.abs() > th]
        g = np.sign(e.z) * e[f"f{h}"]
        yrs = g.groupby(e.utc.dt.year).mean()
        log(f"  |z|>{th:.0f} hold {h:2}h: trades {len(g):4} ({len(g) / 12.25:.0f}/yr) | gross {g.mean():+5.2f} bp | net "
            f"{g.mean() - COST:+5.2f} bp | win rate gross {np.mean(g > 0):.0%} | yrs gross>0 {(yrs > 0).sum()}/{len(yrs)}")

# ---------------- 5. next-hour strength model with calendar features
log("\n5) Next-hour strength model (walk-forward 2015..2025-03) with calendar features")
ev_next = np.zeros((T, 6))     # own high-impact event scheduled in the next hour (known in advance)
for t, k in zip(c[c.high].t, c[c.high].ci):
    if t - 1 >= 0:
        ev_next[t - 1, k] = 1
zsum = np.zeros((T, 6))        # own surprises known by now (released in the bar that just closed), summed
zz = c[c.high & c.z.notna()]
np.add.at(zsum, (zz.t.to_numpy(), zz.ci.to_numpy()), zz.z.to_numpy())
z4 = pd.DataFrame(zsum).rolling(4, min_periods=1).sum().to_numpy()
since = np.full((T, 6), 99.0)
for k in range(6):
    last = -999
    for i in range(T):
        if own_ev[i, k]:
            last = i
        since[i, k] = min(i - last, 99)
anyn = ev_next.max(1)
NEXT = SI.shift(-1) - SI
clean = {f"m{k}": SI - SI.shift(k) for k in (1, 2, 4, 8, 24, 120)}
rows = []
for k, cc in enumerate(CCY):
    d = pd.DataFrame({n: v[cc].to_numpy() for n, v in clean.items()})
    d["hour"], d["wday"], d["year"], d["t"], d["ci"] = HOUR, WDAY, YEAR, np.arange(T), k
    d["ev_next"], d["any_next"], d["z_now"], d["z_4h"], d["since"] = ev_next[:, k], anyn, zsum[:, k], z4[:, k], since[:, k]
    d["y"] = NEXT[cc].to_numpy()
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D = D[(D.t < SI.index.searchsorted(END))].dropna(subset=["y"])
BASE = list(clean) + ["hour", "wday"]
CALF = ["ev_next", "any_next", "z_now", "z_4h", "since"]
A = NEXT.to_numpy()


def walk(fe):
    P = np.full((T, 6), np.nan)
    for yr in range(2015, 2026):
        tr, te = D[D.year < yr], D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-50, 50))
        P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    return P


def score(P, label, sel):
    okk = sel & (YEAR >= 2015) & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    p, a = P[okk], A[okk]
    i = np.arange(len(p))
    edge = a[i, p.argmax(1)] - a[i, p.argmin(1)]
    yrs = pd.Series(edge).groupby(YEAR[okk]).mean()
    log(f"  {label:46} n={okk.sum():6} corr {np.corrcoef(p.ravel(), a.ravel())[0, 1]:+.3f} | strongest-minus-weakest "
        f"{edge.mean():+.2f} bp | yrs>0 {(yrs > 0).sum()}/{len(yrs)}")


p0, p1 = walk(BASE), walk(BASE + CALF)
allh = np.ones(T, bool)
evh = ev_next.max(1) > 0
post = np.zeros(T, bool)
post[np.clip(c[c.high].t.to_numpy() + 1, 0, T - 1)] = True
for P, lab in [(p0, "CLEAN+TIME"), (p1, "CLEAN+TIME+CALENDAR")]:
    score(P, f"{lab} | all hours", allh)
    score(P, f"{lab} | predicting an event hour", evh)
    score(P, f"{lab} | hour after an event hour", post)
score(p0, "CLEAN+TIME | skip event + following hour", ~(evh | post))
Path(OUT).write_text("\n".join(lines))
