"""ML13 (exploratory, rulebook parked): every ML model that showed ~50% win rate at 1:1, re-tested at 1:3 R:R with
3% risk per trade. Learning run only — exits are changed after seeing results.

Models: ML01 logistic + LightGBM (re-run walk-forward), ML03 decision tree / random forest / neural net (saved preds),
LSTM / GRU (saved preds, trained on GitHub Actions). Same H4 dataset, 6 pairs, OOS 2013-2023.
A  same entries (p >= 0.55 long / <= 0.45 short), exits changed: stop 1.5 ATR (1R), target 3R, max hold 30 / 90 H4
   bars (5 / 15 trading days).
B  retrained for 1:3: logistic + LightGBM learn P(long hits +3R before -1R) and P(short hits +3R before -1R) within
   90 bars; trade the side with p >= 0.30 (expected +0.2R at the fitted probability; breakeven at 1:3 is 25%).
Filters as ML01 (skip ATR percentile > 0.80 or spread > 1.2x median). Account: EUR 10k, 3% risk, max 10 open,
compounding. Costs: none / Capital.com / raw ECN best. Random baseline: random bars and directions per pair, same
count and exits (200 draws).
usage: python tools/ml13_run.py <h1_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech, mlfeat  # noqa: E402
import t_run  # noqa: E402

H1 = sys.argv[1]
OUT = Path("reports/ml13")
OUT.mkdir(parents=True, exist_ok=True)
RISK, START, MAXO, TR_R = 0.03, 10000.0, 10, 3.0
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


bars, arr, feats, X, FE, seq = mlfeat.build(H1, t_run)
log(f"Dataset: {len(X):,} H4 bar-samples, 6 pairs; OOS 2013-2023; risk {RISK:.0%}, target {TR_R:.0f}R")
MAKE = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, num_leaves=15,
                                           min_child_samples=200, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)}


def walk(make, ycol):
    pr = pd.Series(np.nan, index=X.index)
    for yr in range(2013, 2024):
        s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        trn = X[(X.time < s0 - pd.Timedelta(days=20)) & X[ycol].notna()]      # purge >= 90 H4 bars
        te = X[X.yr == yr]
        pr.loc[te.index] = make().fit(trn[FE], trn[ycol].astype(int)).predict_proba(te[FE])[:, 1]
    return pr


# ---------------- predictions: version A inputs (1:1-trained)
P = X[["pair", "t", "time", "y"]].copy()
for name, mk in MAKE.items():
    P[f"p_{name}"] = walk(mk, "y")
tab = pd.read_csv("reports/ml03/preds_tab.csv.gz")
rnn = pd.read_csv("reports/ml03/preds_rnn.csv.gz")
P = P.merge(tab.drop(columns=["time", "y"]), on=["pair", "t"], how="left").merge(rnn, on=["pair", "t"], how="left")
MODELS_A = ["logistic", "LightGBM", "DecisionTree", "RandomForest", "NeuralNet", "LSTM", "GRU"]

# ---------------- version B labels: 1:3 outcome for long and short from every bar (90-bar max hold)
for side, d in (("L", 1), ("S", -1)):
    col = np.full(len(X), np.nan)
    for p in tech.PAIRS:
        A = arr[p]
        m = (X.pair == p).to_numpy()
        ts = X.t.to_numpy()[m].astype(np.int64)
        F0 = np.zeros(len(bars[p].h4), bool)
        r = tech.run_random(ts, np.full(len(ts), d, np.int64), 1.5, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"],
                            A["h1s"], A["h1e"], A["mo"], A["mh"], A["ml"], F0, F0, 0, 0.0, TR_R, 90)
        col[m] = (r >= TR_R - 0.25).astype(float)
        col[m][np.isnan(r)] = np.nan
    X[f"y3{side}"] = col
log(f"1:3 label base rate (target hit within 15 days): long {X.y3L.mean():.1%}, short {X.y3S.mean():.1%} (breakeven 25%)")
for name, mk in MAKE.items():
    for side in ("L", "S"):
        P[f"p3{side}_{name}"] = walk(mk, f"y3{side}").to_numpy()
        msk = P[f"p3{side}_{name}"].notna() & X[f"y3{side}"].notna()
        log(f"  B {name:8} {side}: OOS AUC {roc_auc_score(X[f'y3{side}'][msk], P[f'p3{side}_{name}'][msk]):.3f} | "
            f"bars with p >= 0.30: {(P[f'p3{side}_{name}'] >= 0.30).mean():.1%}")

# ---------------- trading
orig_rs = tech.run_strategy


def entries(model, version, b):
    n = len(b.h4)
    g = P[P.pair == b.pair]
    el, es = np.zeros(n, bool), np.zeros(n, bool)
    if version == "A":
        pv = np.full(n, np.nan)
        pv[g.t.to_numpy()] = g[f"p_{model}"].to_numpy()
        with np.errstate(invalid="ignore"):
            el, es = pv >= 0.55, pv <= 0.45
    else:
        pl, ps = np.full(n, np.nan), np.full(n, np.nan)
        pl[g.t.to_numpy()] = g[f"p3L_{model}"].to_numpy()
        ps[g.t.to_numpy()] = g[f"p3S_{model}"].to_numpy()
        with np.errstate(invalid="ignore"):
            el = (pl >= 0.30) & (pl >= ps)
            es = (ps >= 0.30) & (ps > pl)
    return el, es


def trades(model, version, max_hold):
    def spec(name, b):
        el, es = entries(model, version, b)
        F0 = np.zeros(len(b.h4), bool)
        return tech.Spec(el, es, np.full(len(b.h4), np.inf), np.full(len(b.h4), -np.inf), 1.5, F0, F0, 0, 0.0, TR_R)
    tech.make_spec = spec
    tech.run_strategy = lambda *a, **k: orig_rs(*a, max_hold=max_hold)
    TR = pd.concat([t_run.trades_for(p, bars[p], arr[p], model) for p in tech.PAIRS], ignore_index=True)
    tech.run_strategy = orig_rs
    if not len(TR):
        return TR
    TR["t_entry"] = pd.to_datetime(TR.t_entry, utc=True)
    TR["t_exit"] = pd.to_datetime(TR.t_exit, utc=True)
    TR = TR[TR.t_entry >= "2013-01-01"].reset_index(drop=True)
    ap, sr = np.full(len(TR), np.nan), np.full(len(TR), np.nan)
    for p in tech.PAIRS:
        b = bars[p]
        mm = (TR.pair == p).to_numpy()
        ap[mm] = feats[p]["atr_pct"].to_numpy()[TR.t.to_numpy()[mm]]
        hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
        ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
        sr[mm] = ratio[b.h4_h1_start[TR.t.to_numpy()[mm] + 1]]
    TR = TR[~((ap > 0.80) | (sr > 1.2))].reset_index(drop=True)
    TR["stop_frac"] = TR.R / TR.entry
    TR["markup_R"] = 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R
    return TR


def sim(df, fixed, bp):
    ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                    pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
    ev = ev.sort_values(["t", "k"])
    eq, peak, dd, open_r = START, START, 0.0, {}
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = RISK * eq
        elif i in open_r:
            r = open_r.pop(i)
            eq += r * (df.at[i, "R_gross"] - fixed[i]) - (2 * bp * r / df.at[i, "stop_frac"] if bp else 0.0)
            if eq <= 0:
                return 0.0, -1.0
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
    return eq, dd


def random_p95(TR, max_hold, draws=200):
    rng = np.random.default_rng(7)
    cnt = TR.pair.value_counts()
    means = []
    for _ in range(draws):
        rs = []
        for p, n in cnt.items():
            A = arr[p]
            tt = pd.DatetimeIndex(bars[p].h4["t_open"].values)
            tt = tt.tz_localize("UTC") if tt.tz is None else tt
            lo, hi = int(np.searchsorted(tt, pd.Timestamp("2013-01-01", tz="UTC"))), len(tt) - max_hold - 2
            ts = rng.integers(lo, hi, n).astype(np.int64)
            ds = rng.choice(np.array([-1, 1], np.int64), n)
            F0 = np.zeros(len(tt), bool)
            rs.append(tech.run_random(ts, ds, 1.5, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"], A["h1s"], A["h1e"],
                                      A["mo"], A["mh"], A["ml"], F0, F0, 0, 0.0, TR_R, max_hold))
        means.append(np.nanmean(np.concatenate(rs)))
    return float(np.percentile(means, 95))


log("\nmodel | version | max hold | trades/yr | win | target hit | gross R/trade (random p95) | Capital.com net R/trade"
    " | EUR 10k @ 3% -> 2023: no costs / Capital.com / raw ECN best | max DD (no costs / Capital.com)")
rows = []
plan = [(m, "A", h) for m in MODELS_A for h in (30, 90)] + [(m, "B", 90) for m in ("logistic", "LightGBM")]
for model, ver, mh in plan:
    TR = trades(model, ver, mh)
    if len(TR) < 20:
        log(f"{model:12} {ver} {mh:3} bars: only {len(TR)} trades")
        continue
    sp, fin, mk = TR.cost_spread_R.to_numpy(), TR.cost_fin_R.to_numpy(), TR.markup_R.to_numpy()
    e0, d0 = sim(TR, np.zeros(len(TR)), 0)
    e1, d1 = sim(TR, sp + mk + fin, 0)
    e2, _ = sim(TR, 0.5 * sp + fin / 3, 0.35e-4)
    win = (TR.R_gross > 0).mean()
    hit = (TR.etype == 1).mean()
    net = (TR.R_gross - sp - mk - fin).mean()
    p95 = random_p95(TR, mh)
    f = lambda e: "wiped out" if e == 0 else f"EUR {e:,.0f}"
    log(f"{model:12} | {ver} | {mh // 6:2} d | {len(TR) / 11:5.0f} | {win:4.0%} | {hit:4.0%} | {TR.R_gross.mean():+.3f} "
        f"({p95:+.3f}) | {net:+.3f} | {f(e0)} / {f(e1)} / {f(e2)} | {d0:.0%} / {d1:.0%}")
    rows.append({"model": model, "version": ver, "hold_days": mh // 6, "trades_yr": len(TR) / 11, "win": win,
                 "target_hit": hit, "gross_R": TR.R_gross.mean(), "random_p95": p95, "capcom_net_R": net,
                 "eq_nocost": e0, "eq_capcom": e1, "eq_raw": e2, "dd_nocost": d0, "dd_capcom": d1})
pd.DataFrame(rows).to_csv(OUT / "ml13_result.csv", index=False)
(OUT / "ml13_result.txt").write_text("\n".join(lines))

# ---------------- robustness for variants above the random p95: per-year gross / net, multiple-testing note
log("\nVariants with gross R above the random p95 (16 variants tested -> ~0.8 expected by chance at p95):")
for r in rows:
    if r["gross_R"] > r["random_p95"]:
        TR = trades(r["model"], r["version"], r["hold_days"] * 6)
        net_cc = TR.R_gross - TR.cost_spread_R - TR.markup_R - TR.cost_fin_R
        net_raw = TR.R_gross - 0.5 * TR.cost_spread_R - TR.cost_fin_R / 3 - 2 * 0.35e-4 / TR.stop_frac
        yr = TR.t_entry.dt.year
        g = pd.DataFrame({"gross": TR.R_gross.groupby(yr).mean(), "raw_ECN": net_raw.groupby(yr).mean(),
                          "CapCom": net_cc.groupby(yr).mean(), "n": TR.R_gross.groupby(yr).size()})
        log(f"  {r['model']} {r['version']} {r['hold_days']}d: gross >0 in {(g.gross > 0).sum()}/{len(g)} years, "
            f"raw ECN net >0 in {(g.raw_ECN > 0).sum()}/{len(g)}, Capital.com net >0 in {(g.CapCom > 0).sum()}/{len(g)}; "
            f"avg cost per trade Capital.com {(TR.R_gross - net_cc).mean():.3f}R, raw ECN {(TR.R_gross - net_raw).mean():.3f}R")
        log("    " + g.round(3).T.to_string().replace("\n", "\n    "))
(OUT / "ml13_result.txt").write_text("\n".join(lines))
