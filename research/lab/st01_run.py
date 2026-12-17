"""ST01 (exploratory, rulebook parked by Anil 17 Dec 2026): v10 currency strength as a direction filter on top of the
technical entries T1 / T3 / T6 (original exits), plus ML variants.

Filters (trade kept only if the bias agrees with the trade direction):
  F_M01   fixed v10-R M01 macro score difference (base - quote) of the latest 07:00 UTC score before entry; 0 -> skip
  F_M02   fixed v10-R M02 hybrid score difference
  F_ML    ML02 LightGBM walk-forward probability that base beats quote (>= 0.5 long / <= 0.5 short)
Meta-labeling (ML trade selector, walk-forward by year, purge = trades must have exited before the test year):
  META_logit / META_lgbm  label = R_gross > 0; features = direction-oriented v10 factor differences + technical context
  at the signal bar; take a trade if p >= the strategy's training-set win rate.
Random-filter baseline: keep the same share of trades at random, 300 draws -> p95 of gross mean R.
Window 2016-2023 (ML needs 2014-15 to train); reported 2016-19 / 2020-23.

usage: python research/lab/st01_run.py <t_trades.csv.gz> <factors.parquet> <scores.parquet> <ml02_predictions.csv.gz>
                                        <d1_fx_dir> <h1_dir> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

TR, FAC, SCO, PRED, D1, H1, OUT = sys.argv[1:8]
rng = np.random.default_rng(1701)
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
BQ = {"EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "USDJPY": ("USD", "JPY"), "USDCHF": ("USD", "CHF"),
      "EURCHF": ("EUR", "CHF"), "EURAUD": ("EUR", "AUD")}
STR = ["T1", "T3", "T6"]

tr = pd.read_csv(TR)
tr = tr[tr.strategy.isin(STR)].copy()
tr["t_entry"] = pd.to_datetime(tr["t_entry"], utc=True)
tr = tr[tr.t_entry >= "2014-01-01"].reset_index(drop=True)

# ---------------- v10 scores and factors, available at 07:00 UTC of day d
fac = pd.read_parquet(FAC)
days = pd.DatetimeIndex(sorted(fac.date.unique()))
avail = days.tz_localize("UTC") + pd.Timedelta(hours=7)
ix = np.searchsorted(avail.to_numpy(), tr.t_entry.to_numpy(), side="right") - 1
tr = tr[ix >= 0].reset_index(drop=True)
ix = ix[ix >= 0]
tr["sday"] = days[ix]
sc = pd.read_parquet(SCO)
F = {f: fac.pivot(index="date", columns="ccy", values=f)[CCY].astype(float) for f in ("CB", "2Y", "INF", "RSK", "POS")}
regime = fac.drop_duplicates("date").set_index("date")["regime"]

# price strength s1/s5/s20 (v10-R definition)
PAIRD1 = {"EUR": ("eurusd", False), "GBP": ("gbpusd", False), "AUD": ("audusd", False), "JPY": ("usdjpy", True),
          "CHF": ("usdchf", True)}
d1 = {}
for c, (p, inv) in PAIRD1.items():
    b = pd.read_csv(f"{D1}/{p}-d1-bid.csv")
    a = pd.read_csv(f"{D1}/{p}-d1-ask.csv")
    mid = (b.set_index("timestamp")["close"] + a.set_index("timestamp")["close"]) / 2
    mid.index = pd.to_datetime(mid.index, unit="ms")
    d1[c] = (-1 if inv else 1) * np.log(mid[mid.index.dayofweek < 5])
D = pd.DataFrame(d1)
D["USD"] = 0.0
D = D[CCY].dropna()
pos = np.searchsorted(D.index.to_numpy(), days.to_numpy()) - 1
Dd = pd.DataFrame(D.to_numpy()[pos], index=days, columns=CCY)
for k in (1, 5, 20):
    rs = Dd - pd.DataFrame(D.to_numpy()[pos - k], index=days, columns=CCY)
    rs = rs.sub(rs.mean(axis=1), axis=0)
    sg = np.sqrt((rs ** 2).mean(axis=1).rolling(252, min_periods=120).mean())
    F[f"S{k}"] = rs.div(sg, axis=0).clip(-2, 2)

base = tr.pair.map(lambda p: BQ[p][0])
quote = tr.pair.map(lambda p: BQ[p][1])


def diff(frame):
    return np.array([frame.at[d, b] - frame.at[d, q] for d, b, q in zip(tr.sday, base, quote)])


m01 = sc["M01_original"].unstack()
m02 = sc["M02_hybrid"].unstack()
tr["bias_M01"] = np.sign(diff(m01))
tr["bias_M02"] = np.sign(diff(m02))
pr = pd.read_csv(PRED, parse_dates=["date"]).set_index(["date", "pair"])["p_lgbm"]


def p_base_up(d, b, q):
    if (d, b + q) in pr.index:
        return pr.at[(d, b + q)]
    if (d, q + b) in pr.index:
        v = pr.at[(d, q + b)]
        return 1 - v if v == v else np.nan
    return np.nan


tr["p_ml"] = [p_base_up(d, b, q) for d, b, q in zip(tr.sday, base, quote)]
tr["bias_ML"] = np.where(tr.p_ml.isna(), 0, np.where(tr.p_ml >= 0.5, 1, -1))

# oriented factor features for meta-labeling
for f in ("CB", "2Y", "INF", "RSK", "POS", "S1", "S5", "S20"):
    tr[f"o_{f}"] = diff(F[f]) * tr.d
tr["risk_on"] = (tr.sday.map(regime) == "RISK-ON").astype(float)
tr["risk_off"] = (tr.sday.map(regime) == "RISK-OFF").astype(float)

# technical context at the signal bar
ctx = []
for pair in tr.pair.unique():
    b = tech.build_bars(tech.load_h1(H1, pair), pair)
    h4 = b.h4
    c, h, l = h4["close"], h4["high"], h4["low"]
    A = tech.atr(h, l, c, 14)
    df = pd.DataFrame({"rsi14": tech.rsi(c, 14), "adx": tech.adx(h, l, c, 14),
                       "atr_pct": (A / c).rolling(500, min_periods=100).rank(pct=True),
                       "dist200": (c - tech.ema(c, 200)) / A, "bbw_pct": None})
    m, up, lo = tech.bollinger(c)
    df["bbw_pct"] = ((up - lo) / m).rolling(500, min_periods=100).rank(pct=True)
    df["hour"] = pd.DatetimeIndex(h4.index).hour
    g = tr[tr.pair == pair]
    x = df.iloc[g.t.to_numpy()].copy()
    x.index = g.index
    ctx.append(x)
ctx = pd.concat(ctx).sort_index()
tr = tr.join(ctx)
tr["o_rsi14"] = (tr.rsi14 - 50) * tr.d
tr["o_dist200"] = tr.dist200 * tr.d
for s in STR:
    tr[f"is_{s}"] = (tr.strategy == s).astype(float)
FEATS = [f"o_{f}" for f in ("CB", "2Y", "INF", "RSK", "POS", "S1", "S5", "S20")] + \
    ["risk_on", "risk_off", "o_rsi14", "adx", "atr_pct", "o_dist200", "bbw_pct", "hour", "is_T1", "is_T3", "is_T6"]
tr["y"] = (tr.R_gross > 0).astype(int)
tr["t_exit"] = pd.to_datetime(tr["t_exit"], utc=True)
tr["yr"] = tr.t_entry.dt.year

MODELS = {
    "META_logit": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "META_lgbm": lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=7,
                                        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        random_state=42, verbose=-1, deterministic=True, n_jobs=2),
}
for name, make in MODELS.items():
    keep = pd.Series(np.nan, index=tr.index)
    for yr in range(2016, 2024):
        start = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        trn = tr[(tr.t_exit < start)].dropna(subset=FEATS)
        te = tr[tr.yr == yr]
        ok = te[FEATS].notna().all(axis=1)
        m = make().fit(trn[FEATS], trn.y)
        p = pd.Series(np.nan, index=te.index)
        p[ok] = m.predict_proba(te.loc[ok, FEATS])[:, 1]
        thr = trn.groupby("strategy").y.mean()
        keep.loc[te.index] = (p >= te.strategy.map(thr)).astype(float).where(p.notna())
    tr[name] = keep

# ---------------- evaluation (2016-2023)
W = tr[tr.t_entry >= "2016-01-01"].copy()
VARIANTS = {"ALL (no filter)": pd.Series(True, index=W.index),
            "F_M01 macro": W.bias_M01 == W.d, "F_M02 hybrid": W.bias_M02 == W.d, "F_ML LightGBM bias": W.bias_ML == W.d,
            "META_logit": W.META_logit == 1, "META_lgbm": W.META_lgbm == 1}


def st(g):
    if len(g) == 0:
        return {"n": 0}
    w = g.R_gross > 0
    return {"n": int(len(g)), "per_yr": round(len(g) / (g.t_entry.dt.year.nunique() or 1), 1),
            "win": float(w.mean()), "payoff": float(g.R_gross[w].mean() / -g.R_gross[~w].mean()) if (~w).any() else None,
            "gross": float(g.R_gross.mean()), "cfd": float(g.R_cfd.mean())}


res = {}
for s in STR:
    Ws = W[W.strategy == s]
    res[s] = {}
    for vname, mask in VARIANTS.items():
        msk = mask.loc[Ws.index].fillna(False).astype(bool)
        kept, dropped = Ws[msk], Ws[~msk]
        r = {"all": st(kept), "2016-19": st(kept[kept.t_entry < "2020-01-01"]),
             "2020-23": st(kept[kept.t_entry >= "2020-01-01"]), "removed_gross": st(dropped).get("gross")}
        if vname != "ALL (no filter)" and 0 < msk.mean() < 1:
            share = msk.mean()
            g = Ws.R_gross.to_numpy()
            base_ = [g[rng.random(len(g)) < share].mean() for _ in range(300)]
            r["random_filter_p95"] = float(np.percentile(base_, 95))
            r["kept_share"] = float(share)
        res[s][vname] = r
        a = r["all"]
        print(f"{s} {vname:20} n {a['n']:5} win {a.get('win', 0):.2f} payoff {a.get('payoff') or 0:.2f} "
              f"gross {a.get('gross', np.nan):+.3f} cfd {a.get('cfd', np.nan):+.3f} | 16-19 {r['2016-19'].get('gross', np.nan):+.3f} "
              f"20-23 {r['2020-23'].get('gross', np.nan):+.3f} | removed {r['removed_gross'] if r['removed_gross'] is not None else float('nan'):+.3f} "
              f"| rnd p95 {r.get('random_filter_p95', float('nan')):+.3f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1, default=float)
tr.to_csv(OUT.replace(".json", "_trades.csv.gz"), index=False)
