"""v10.2-close (exploratory): same as v102_run.py but WITHOUT the 07:00 snapshot - strength is derived at each
day's close with everything known by then (same-day 2Y/VIX closes, released CPI/COT, price through the close), and
the outcome is measured from that close (next day, next 5 days). "Describe" = same-day move explained by same-day data.

Original notes:

Candidate pool (25, all point-in-time with the v15 publication lags):
  current v10 factors  F_CB F_2Y F_INF F_RSK F_POS (discrete -2..+2, live scoring code)
  rates                pol_level pol_chg90 y2_level y2_chg1 y2_chg5 y2_chg20   (2Y usable from d-2 business days)
  macro                cpi_yoy cpi_chg3 unemp_chg3 ip_yoy retail_yoy gdp_yoy   (CPI from the 22nd of M+1; OECD M+2; GDP Q+3m)
  market               s1 s5 s20 s60 (price strength from D1 closes of d-1)
  risk                 vix_haven vixchg_haven (VIX d-1 x pre-set haven weight: JPY 1, CHF 1, USD .5, EUR 0, GBP -.5, AUD -1)
  positioning          cot_z cot_chg4 (published COT only)
Every feature is standardised across the 6 currencies each day (cross-sectional z-score).
Target: currency return vs the 6-currency average, 07:00 UTC d -> 07:00 d+1 ("that day"), and -> d+5; vol-scaled.
Model: Lasso (L1) on pooled currency-days, penalty chosen by inner time-series CV on the training years only, capped at
  <= 8 non-zero parameters. Walk-forward: train 2013-11 .. Y-1 (purged), test year Y = 2016 .. 2023.
Benchmarks: current v10 weights M01 (macro) and M02 (hybrid 50/35/15).
Extra "describe" model (NOT tradable): adds the same-day 2Y yield change (d-1 -> d close) to show how well
  fundamentals explain the day's move after the fact.
usage: python research/lab/v102_run.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Lasso, lasso_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402
from fxsignal.macrodata import cot_published  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
H1D, D1D = "/home/claude/h1data/out/h1", "/home/claude/lab/data-lab-fx/out/fx"
P0B, MSEL = "/home/claude/lab/p0bfull/macro", "/home/claude/lab/macro_sel"
HAVEN = {"JPY": 1.0, "CHF": 1.0, "USD": 0.5, "EUR": 0.0, "GBP": -0.5, "AUD": -1.0}
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


fac = pd.read_parquet("reports/v10r/factors.parquet")
days = pd.DatetimeIndex(sorted(fac.date.unique()))
F = {}
for f in ("CB", "2Y", "INF", "RSK", "POS"):
    F[f"F_{f}"] = fac.pivot(index="date", columns="ccy", values=f)[CCY].astype(float).reindex(days).shift(-1)
sc = pd.read_parquet("reports/v10r/v10r_result_scores.parquet")
M01 = sc["M01_original"].unstack()[CCY].reindex(days).shift(-1)
M02 = sc["M02_hybrid"].unstack()[CCY].reindex(days).shift(-1)


def asof(series, when):
    """value of a (sorted) series at the last index <= when, for an array of timestamps"""
    s = series.dropna()
    i = np.searchsorted(s.index.to_numpy(), when.to_numpy(), side="right") - 1
    out = np.where(i >= 0, s.to_numpy()[np.maximum(i, 0)], np.nan)
    return out


# --- rates
pol = pd.read_parquet(f"{P0B}/policy_rates.parquet")
y2 = pd.read_parquet("/home/claude/lab/y2_all.parquet")
d1 = days  # known at the close of d
cut2 = days
for c in CCY:
    pass
F["pol_level"] = pd.DataFrame({c: asof(pol[c], d1) for c in CCY}, index=days)
F["pol_chg90"] = F["pol_level"] - pd.DataFrame({c: asof(pol[c], d1 - pd.Timedelta(days=90)) for c in CCY}, index=days)
Y = {}
for c in CCY:
    s = y2[c].dropna()
    i = np.searchsorted(s.index.to_numpy(), cut2.to_numpy(), side="right") - 1
    v = s.to_numpy()

    def at(k):
        j = i - k
        return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)
    Y[c] = (at(0), at(1), at(5), at(20))
F["y2_level"] = pd.DataFrame({c: Y[c][0] for c in CCY}, index=days)
F["y2_chg1"] = pd.DataFrame({c: (Y[c][0] - Y[c][1]) * 100 for c in CCY}, index=days)
F["y2_chg5"] = pd.DataFrame({c: (Y[c][0] - Y[c][2]) * 100 for c in CCY}, index=days)
F["y2_chg20"] = pd.DataFrame({c: (Y[c][0] - Y[c][3]) * 100 for c in CCY}, index=days)
# same-day 2Y change (d-1 -> d close): ONLY for the "describe" model
F_same = None  # replaced below by same-day explain set

# --- macro
cpi = pd.read_parquet(f"{P0B}/cpi_yoy.parquet")


def avail_monthly(s, lag_months, lag_days, quarterly=False):
    s = s.dropna()
    av = s.index + pd.DateOffset(months=lag_months) + pd.Timedelta(days=lag_days)
    order = np.argsort(av.to_numpy())
    return pd.Series(s.to_numpy()[order], index=av[order])


cat = json.load(open(f"{MSEL}/catalog.json"))


def oecd(c, var):
    p = cat[f"{c}:{var}"]["primary"]
    s = pd.read_csv(f"{MSEL}/{p['id']}.csv", parse_dates=["date"]).set_index("date")["value"]
    return s, p["freq"] == "Q"


cpiv, cpi3 = {}, {}
for c in CCY:
    s = cpi[c].dropna()
    a = avail_monthly(s, 2, 0) if c == "AUD" else avail_monthly(s, 1, 14)
    cpiv[c] = asof(a, days)
    a3 = avail_monthly(s.shift(3 if c != "AUD" else 1), 2, 0) if c == "AUD" else avail_monthly(s.shift(3), 1, 21)
    cpi3[c] = cpiv[c] - asof(a3, days)
F["cpi_yoy"] = pd.DataFrame(cpiv, index=days)
F["cpi_chg3"] = pd.DataFrame(cpi3, index=days)
for var, name, kind in (("unemp", "unemp_chg3", "chg3"), ("ip", "ip_yoy", "yoy"), ("retail", "retail_yoy", "yoy"),
                        ("gdp", "gdp_yoy", "yoy")):
    cols = {}
    for c in CCY:
        s, q = oecd(c, var)
        s = s.sort_index()
        if kind == "yoy":
            v = 100 * (s / s.shift(4 if q else 12) - 1)
        else:
            v = s - s.shift(1 if q else 3)
        a = avail_monthly(v, 3 if q else 2, 0)
        cols[c] = asof(a, days)
    F[name] = pd.DataFrame(cols, index=days)

# --- price strength (v10-R definition) + s60
PAIRD1 = {"EUR": ("eurusd", False), "GBP": ("gbpusd", False), "AUD": ("audusd", False), "JPY": ("usdjpy", True),
          "CHF": ("usdchf", True)}
dd = {}
for c, (p, inv) in PAIRD1.items():
    b = pd.read_csv(f"{D1D}/{p}-d1-bid.csv")
    a = pd.read_csv(f"{D1D}/{p}-d1-ask.csv")
    mid = (b.set_index("timestamp")["close"] + a.set_index("timestamp")["close"]) / 2
    mid.index = pd.to_datetime(mid.index, unit="ms")
    dd[c] = (-1 if inv else 1) * np.log(mid[mid.index.dayofweek < 5])
D = pd.DataFrame(dd)
D["USD"] = 0.0
D = D[CCY].dropna()
pos = np.searchsorted(D.index.to_numpy(), days.to_numpy() + np.timedelta64(23, "h"), side="right") - 1
Dd = pd.DataFrame(D.to_numpy()[pos], index=days, columns=CCY)
for k in (1, 5, 20, 60):
    rs = Dd - pd.DataFrame(D.to_numpy()[pos - k], index=days, columns=CCY)
    F[f"s{k}"] = rs.sub(rs.mean(axis=1), axis=0)

# --- risk and positioning
vix = pd.read_parquet(f"{P0B}/vix.parquet")["vix"]
vl = asof(vix, d1)
vlag = asof(vix, d1 - pd.Timedelta(days=7))
F["vix_haven"] = pd.DataFrame({c: vl * HAVEN[c] for c in CCY}, index=days)
F["vixchg_haven"] = pd.DataFrame({c: (vl - vlag) * HAVEN[c] for c in CCY}, index=days)
cot = pd.read_parquet(f"{P0B}/cot_net.parquet")
cz, cc4 = {}, {}
for c in CCY:
    s = cot[c].dropna()
    z = (s - s.rolling(52, min_periods=26).mean()) / s.rolling(52, min_periods=26).std()
    ch = s.diff(4) / s.diff(4).rolling(52, min_periods=26).std()
    pubidx = pd.DatetimeIndex([cot_published(t) for t in s.index])
    cz[c] = asof(pd.Series(z.to_numpy(), index=pubidx), days)
    cc4[c] = asof(pd.Series(ch.to_numpy(), index=pubidx), days)
F["cot_z"] = pd.DataFrame(cz, index=days)
F["cot_chg4"] = pd.DataFrame(cc4, index=days)
FEATS = list(F.keys())


def xs_z(df):
    m, s = df.mean(axis=1), df.std(axis=1)
    return df.sub(m, axis=0).div(s.replace(0, np.nan), axis=0).fillna(0.0).where(df.notna().all(axis=1), np.nan)


Z = {k: xs_z(v) for k, v in F.items()}

# --- targets: close-to-close from D1, measured from the close of d
Lc = pd.DataFrame(D.to_numpy()[pos], index=days, columns=CCY)
TGT = {}
for h in (1, 5):
    r = Lc.shift(-h) - Lc
    rel = r.sub(r.mean(axis=1), axis=0)
    scale = rel.stack().groupby(level=0).std().rolling(60, min_periods=20).mean().shift(h)
    TGT[h] = (rel, rel.div(scale, axis=0))
# describe set: same-day changes (d-1 close -> d close) explaining the same day's move
r0 = Lc - Lc.shift(1)
REL0 = r0.sub(r0.mean(axis=1), axis=0)
Zsame = xs_z(pd.DataFrame({c: (asof(y2[c], days) - asof(y2[c], days - pd.Timedelta(days=1))) * 100 for c in CCY}, index=days))
vix_same = asof(vix, days) - asof(vix, days - pd.Timedelta(days=1))
Zvix_same = xs_z(pd.DataFrame({c: vix_same * HAVEN[c] for c in CCY}, index=days))
# long format
rows = []
for c in CCY:
    d = pd.DataFrame({k: Z[k][c] for k in FEATS})
    d["same_y2"] = Zsame[c]
    d["same_vix"] = Zvix_same[c]
    d["rel0"] = REL0[c].to_numpy()
    d["y0"] = (REL0[c] / REL0.stack().groupby(level=0).std().rolling(60, min_periods=20).mean().shift(1)).to_numpy()
    d["ccy"], d["date"] = c, days
    d["M01"], d["M02"] = M01[c].to_numpy(), M02[c].to_numpy()
    for h in (1, 5):
        d[f"rel{h}"] = TGT[h][0][c].to_numpy()
        d[f"y{h}"] = TGT[h][1][c].to_numpy()
    rows.append(d.reset_index(drop=True))
X = pd.concat(rows, ignore_index=True)
X = X[(X.date >= "2014-01-01")].dropna(subset=FEATS + ["y1", "y5", "y0"]).reset_index(drop=True)
X["yr"] = X.date.dt.year
log(f"v10.2 dataset: {len(X):,} currency-days, {X.date.nunique()} days {X.date.min().date()} .. {X.date.max().date()}, "
    f"{len(FEATS)} candidate parameters")


def fit_lasso(tr, feats, ycol, max_nz=8):
    dates = np.sort(tr.date.unique())
    folds = np.array_split(dates, 6)
    alphas = np.logspace(-4, -0.5, 30)
    err = np.zeros(len(alphas))
    for k in range(1, 6):
        trd = tr[tr.date < folds[k][0] - np.timedelta64(7, "D")]
        vad = tr[tr.date.isin(folds[k])]
        for j, a in enumerate(alphas):
            m = Lasso(alpha=a, fit_intercept=False, max_iter=5000).fit(trd[feats], trd[ycol])
            err[j] += ((vad[ycol] - m.predict(vad[feats])) ** 2).mean()
    a_best = alphas[int(np.argmin(err))]
    m = Lasso(alpha=a_best, fit_intercept=False, max_iter=5000).fit(tr[feats], tr[ycol])
    while (m.coef_ != 0).sum() > max_nz:
        a_best *= 1.25
        m = Lasso(alpha=a_best, fit_intercept=False, max_iter=5000).fit(tr[feats], tr[ycol])
    return m, a_best


def evaluate(df, score, h):
    """daily cross-sectional Spearman IC, top/bottom hit rates, top-minus-bottom bp/day."""
    ics, top_hit, bot_hit, tmb = [], [], [], []
    for d, g in df.groupby("date"):
        s, r = g[score].to_numpy(), g[f"rel{h}"].to_numpy()
        if np.std(s) == 0 or np.isnan(r).any():
            continue
        ics.append(spearmanr(s, r)[0])
        t, b = np.argmax(s), np.argmin(s)
        top_hit.append(r[t] > 0)
        bot_hit.append(r[b] < 0)
        tmb.append((r[t] - r[b]) * 1e4 / h)
    ic = np.array(ics)
    ic = ic[~np.isnan(ic)]
    if len(ic) == 0:
        return {"IC": np.nan, "t": np.nan, "top_up": np.nan, "bottom_down": np.nan, "top_minus_bottom_bp_day": np.nan, "days": 0}
    t_ic = ic.mean() / (ic.std() / np.sqrt(len(ic) / h))
    return {"IC": ic.mean(), "t": t_ic, "top_up": np.mean(top_hit), "bottom_down": np.mean(bot_hit),
            "top_minus_bottom_bp_day": np.mean(tmb), "days": len(ic)}


preds = {k: pd.Series(np.nan, index=X.index) for k in ("LASSO_1d", "LASSO_5d", "DESCRIBE_1d")}
sel = []
for yr in range(2016, 2024):
    s0 = pd.Timestamp(f"{yr}-01-01")
    te = X[X.yr == yr]
    for name, ycol, feats, purge in (("LASSO_1d", "y1", FEATS, 3), ("LASSO_5d", "y5", FEATS, 8),
                                     ("DESCRIBE_1d", "y0", ["same_y2", "same_vix"], 3)):
        tr = X[X.date < s0 - pd.Timedelta(days=purge)]
        m, a = fit_lasso(tr, feats, ycol)
        preds[name].loc[te.index] = m.predict(te[feats])
        if name != "DESCRIBE_1d":
            nz = {f: round(float(w), 4) for f, w in zip(feats, m.coef_) if w != 0}
            sel.append({"year": yr, "model": name, "alpha": a, "n": len(nz), "weights": nz})
            log(f"{name} {yr}: {len(nz)} parameters chosen: " + ", ".join(f"{k} {v:+.3f}" for k, v in
                                                                         sorted(nz.items(), key=lambda kv: -abs(kv[1]))))
for k, v in preds.items():
    X[k] = v

T = X[X.yr >= 2016].copy()
log("\nOut-of-sample 2016-2023 (walk-forward), strength derived at each close. IC = rank correlation with the move AFTER that close (describe: the same day's move)")
res = {}
for score in ("M01", "M02", "LASSO_1d", "LASSO_5d", "DESCRIBE_1d"):
    for h in (1, 5):
        if score == "DESCRIBE_1d" and h == 5:
            continue
        r = evaluate(T.assign(rel1=T.rel0) if score == "DESCRIBE_1d" else T, score, h)
        res[f"{score}_h{h}"] = r
        log(f"  {score:12} horizon {h}d: IC {r['IC']:+.4f} (t {r['t']:+.1f}) | #1 currency up {r['top_up']:.1%} | "
            f"#6 down {r['bottom_down']:.1%} | top-minus-bottom {r['top_minus_bottom_bp_day']:+.2f} bp/day")
# per currency: when ranked #1 by the model, how often did it outperform that day
log("\nWhen ranked #1 at the close, share of days the currency outperformed over the next day:")
for score in ("M02", "LASSO_1d"):
    out = {}
    for c in CCY:
        hits = []
        for d, g in T.groupby("date"):
            if g[score].std() == 0:
                continue
            top = g.loc[g[score].idxmax()]
            if top.ccy == c:
                hits.append(top.rel1 > 0)
        out[c] = f"{np.mean(hits):.0%} of {len(hits)}" if hits else "-"
    log(f"  {score:9}: " + " | ".join(f"{c} {v}" for c, v in out.items()))
by_year = T.groupby("yr").apply(lambda g: pd.Series({s: evaluate(g.assign(rel1=g.rel0) if s == "DESCRIBE_1d" else g, s, 1)["IC"] for s in ("M02", "LASSO_1d", "DESCRIBE_1d")}))
log("\nIC by year (1-day):\n" + by_year.round(3).to_string())
# stability: how often each parameter was chosen
cnt = {}
for s_ in sel:
    if s_["model"] == "LASSO_1d":
        for k, w in s_["weights"].items():
            cnt.setdefault(k, []).append(w)
log("\nParameters chosen by LASSO_1d across the 8 walk-forward years (count, average weight):")
for k, ws in sorted(cnt.items(), key=lambda kv: -len(kv[1])):
    log(f"  {k:14} {len(ws)}/8  avg {np.mean(ws):+.4f}  signs {'+' if min(ws) > 0 else '-' if max(ws) < 0 else 'mixed'}")
# final fit on all data (descriptive weight table)
mfin, afin = fit_lasso(X, FEATS, "y1")
fw = {f: float(w) for f, w in zip(FEATS, mfin.coef_) if w != 0}
tot = sum(abs(v) for v in fw.values()) or 1
log("\nFinal weights fitted on all 2014-2023 (share of total |weight|):")
for k, v in sorted(fw.items(), key=lambda kv: -abs(kv[1])):
    log(f"  {k:14} {v / tot:+.0%}")
json.dump({"oos": res, "selection": sel, "final": fw}, open(OUT / "v102_result.json", "w"), indent=1, default=float)
(OUT / "v102_result.txt").write_text("\n".join(log_lines))
