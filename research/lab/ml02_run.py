"""ML02: ML on v10 currency-strength factors -> pair direction. Implements research/ML02_currency_strength_ml_preregistration.md

usage: python research/lab/ml02_run.py <factors.parquet> <scores.parquet> <d1_fx_dir> <h1_dir> <out_dir> [nshift]
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402

FAC, SCO, D1, H1, OUT = sys.argv[1:6]
NSHIFT = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261217)
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
PAIRS = list(itertools.combinations(CCY, 2))            # (b, q)
NP = len(PAIRS)
FEATS = ["dCB", "d2Y", "dINF", "dRSK", "dPOS", "dS1", "dS5", "dS20", "risk_on", "risk_off"]
DEV_YEARS, CMP_YEARS = range(2016, 2021), range(2021, 2024)
SUBS = {"2016-17": ("2016", "2017"), "2018-19": ("2018", "2019"), "2020": ("2020", "2020")}
SLIP, FEE, FUT = 0.2e-4, 0.015, 1.5e-4

# ------------------------------------------------------------------ factors and price strength (v10-R definitions)
fac = pd.read_parquet(FAC)
days = pd.DatetimeIndex(sorted(fac.date.unique()))
F = {f: fac.pivot(index="date", columns="ccy", values=f)[CCY].astype(float) for f in ("CB", "2Y", "INF", "RSK", "POS")}
regime = fac.drop_duplicates("date").set_index("date")["regime"].reindex(days)
PAIRD1 = {"EUR": ("eurusd", False), "GBP": ("gbpusd", False), "AUD": ("audusd", False), "JPY": ("usdjpy", True),
          "CHF": ("usdchf", True)}
d1 = {}
for c, (p, inv) in PAIRD1.items():
    b = pd.read_csv(f"{D1}/{p}-d1-bid.csv")
    a = pd.read_csv(f"{D1}/{p}-d1-ask.csv")
    mid = (b.set_index("timestamp")["close"] + a.set_index("timestamp")["close"]) / 2
    mid.index = pd.to_datetime(mid.index, unit="ms")
    mid = mid[mid.index.dayofweek < 5]
    d1[c] = (-1 if inv else 1) * np.log(mid)
D = pd.DataFrame(d1)
D["USD"] = 0.0
D = D[CCY].dropna()
pos = np.searchsorted(D.index.to_numpy(), days.to_numpy()) - 1
Dd = pd.DataFrame(D.to_numpy()[pos], index=days, columns=CCY)
for k in (1, 5, 20):
    rs = Dd - pd.DataFrame(D.to_numpy()[pos - k], index=days, columns=CCY)
    rs = rs.sub(rs.mean(axis=1), axis=0)
    sig = np.sqrt((rs ** 2).mean(axis=1).rolling(252, min_periods=120).mean())
    F[f"S{k}"] = rs.div(sig, axis=0).clip(-2, 2)
SC = pd.read_parquet(SCO)["M02_hybrid"].unstack()[CCY].reindex(days)

# ------------------------------------------------------------------ 07:00 UTC prices and spreads from H1
def at07(pair):
    h = tech.load_h1(H1, pair)
    t = pd.DatetimeIndex([pd.Timestamp(f"{x.date()} 07:00", tz="UTC") for x in days])
    m = h["m_open"].reindex(t)
    hs = ((h["a_open"] - h["b_open"]) / 2 / h["m_open"]).reindex(t)
    # fallback: close of the last H1 bar that started before 07:00 (holiday / missing bar)
    closes = h["m_close"]
    idx = np.searchsorted(closes.index.to_numpy(), t.to_numpy()) - 1
    fb = pd.Series(np.where(idx >= 0, closes.to_numpy()[np.maximum(idx, 0)], np.nan), index=t)
    m = m.fillna(fb)
    hs = hs.fillna(hs.median())
    return pd.Series(m.to_numpy(), index=days), pd.Series(hs.to_numpy(), index=days)


px, hs = {}, {}
for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURCHF", "EURAUD"]:
    px[p], hs[p] = at07(p)
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(px["EURUSD"]), "GBP": np.log(px["GBPUSD"]), "JPY": -np.log(px["USDJPY"]),
                  "CHF": -np.log(px["USDCHF"]), "AUD": np.log(px["EURUSD"]) - np.log(px["EURAUD"])}, index=days)[CCY]
LEG_HS = {"USD": 0 * hs["EURUSD"], "EUR": hs["EURUSD"], "GBP": hs["GBPUSD"], "JPY": hs["USDJPY"], "CHF": hs["USDCHF"],
          "AUD": hs["EURUSD"] + hs["EURAUD"]}
DIRECT = {("EUR", "CHF"): hs["EURCHF"], ("EUR", "AUD"): hs["EURAUD"]}
pair_hs = pd.DataFrame({f"{b}{q}": DIRECT.get((b, q), LEG_HS[b] + LEG_HS[q]) for b, q in PAIRS}, index=days)
legs = np.array([(b != "USD") + (q != "USD") for b, q in PAIRS])
r1 = pd.DataFrame({f"{b}{q}": (L[b] - L[q]).shift(-1) - (L[b] - L[q]) for b, q in PAIRS})        # d -> d+1
f5 = pd.DataFrame({f"{b}{q}": (L[b] - L[q]).shift(-5) - (L[b] - L[q]) for b, q in PAIRS})        # d -> d+5
cal = pd.Series(np.r_[np.diff(days.to_numpy()).astype("timedelta64[D]").astype(int), 1], index=days)
PN = list(r1.columns)

# ------------------------------------------------------------------ dataset (day x pair)
rows = []
for j, (b, q) in enumerate(PAIRS):
    df = pd.DataFrame({"date": days, "pair": PN[j],
                       "dCB": (F["CB"][b] - F["CB"][q]).to_numpy(), "d2Y": (F["2Y"][b] - F["2Y"][q]).to_numpy(),
                       "dINF": (F["INF"][b] - F["INF"][q]).to_numpy(), "dRSK": (F["RSK"][b] - F["RSK"][q]).to_numpy(),
                       "dPOS": (F["POS"][b] - F["POS"][q]).to_numpy(), "dS1": (F["S1"][b] - F["S1"][q]).to_numpy(),
                       "dS5": (F["S5"][b] - F["S5"][q]).to_numpy(), "dS20": (F["S20"][b] - F["S20"][q]).to_numpy(),
                       "risk_on": (regime == "RISK-ON").astype(float).to_numpy(),
                       "risk_off": (regime == "RISK-OFF").astype(float).to_numpy(),
                       "f5": f5[PN[j]].to_numpy(), "l0": np.sign((SC[b] - SC[q]).to_numpy())})
    absf = df["f5"].abs()
    df["vol_med"] = absf.shift(5).rolling(252, min_periods=120).median().to_numpy()
    rows.append(df)
X = pd.concat(rows, ignore_index=True)
X = X.dropna(subset=FEATS + ["f5"]).reset_index(drop=True)
X["y"] = (X["f5"] > 0).astype(int)
X["yv"] = (X["f5"].abs() > X["vol_med"]).astype(float).where(X["vol_med"].notna())
X["year"] = X["date"].dt.year
X.to_parquet(out / "ml02_dataset.parquet")
print("dataset", X.shape, X.date.min().date(), X.date.max().date(), "label mean", round(X.y.mean(), 3), flush=True)


def flip(df, lab):
    g = df.copy()
    for f in FEATS[:8]:
        g[f] = -g[f]
    g[lab] = 1 - g[lab]
    return g


MODELS = {
    "ML_A_logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "ML_B_lightgbm": lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=7,
                                            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                            random_state=42, verbose=-1, deterministic=True, n_jobs=2),
}


def walk_forward(make, label="y", sym=True):
    pred = pd.Series(np.nan, index=X.index)
    imp = []
    for yr in list(DEV_YEARS) + list(CMP_YEARS):
        tr_days = days[days < pd.Timestamp(f"{yr}-01-01")]
        cut = tr_days[-11]                                  # purge last 10 trading days
        tr = X[(X.date <= cut)].dropna(subset=[label])
        te = X[X.year == yr]
        if sym and label == "y":
            trs = pd.concat([tr, flip(tr, "y")], ignore_index=True)
        else:
            trs = tr
        m = make()
        m.fit(trs[FEATS], trs[label].astype(int))
        p = m.predict_proba(te[FEATS])[:, 1]
        if sym and label == "y":
            p = (p + 1 - m.predict_proba(flip(te, "y")[FEATS])[:, 1]) / 2
        pred.loc[te.index] = p
        if hasattr(m, "feature_importances_"):
            imp.append(pd.Series(m.booster_.feature_importance("gain"), index=FEATS))
    return pred, (pd.concat(imp, axis=1).mean(axis=1) if imp else None)


# ------------------------------------------------------------------ portfolio
oos_days = days[(days >= "2016-01-01") & (days <= "2023-12-31")]


def sig_matrix(s):
    M = X.assign(s=s).pivot(index="date", columns="pair", values="s").reindex(index=oos_days, columns=PN).fillna(0.0)
    return M


def pnl(S, cols=None):
    S = S if cols is None else S[cols]
    W = S.rolling(5, min_periods=1).sum() / 5 / NP
    R = r1.reindex(index=S.index, columns=S.columns)
    gross = (W * R).sum(axis=1)
    dW = W.diff().abs().fillna(W.abs())
    hsx = pair_hs.reindex(index=S.index, columns=S.columns)
    lg = pd.Series(legs, index=PN)[S.columns]
    cfd = gross - (dW * (hsx + SLIP)).sum(axis=1) - W.abs().sum(axis=1) * FEE * cal.reindex(S.index) / 365
    fut = gross - (dW * lg * FUT).sum(axis=1)
    ok = R.notna().any(axis=1)
    return {"gross": gross[ok], "futures": fut[ok], "cfd": cfd[ok]}


def stats(r):
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {"n": int(len(r))}
    ann, vol = r.mean() * 252, r.std() * np.sqrt(252)
    eq = r.cumsum()
    dd = (eq - eq.cummax()).min()
    return {"n": int(len(r)), "ann": ann, "vol": vol, "sharpe": ann / vol, "maxdd": dd, "dd_over_vol": -dd / vol}


def dev(r):
    return r["2016":"2020"]


def boot_p(r, block=20, n=3000):
    r = r.dropna().to_numpy()
    T = len(r)
    nb = int(np.ceil(T / block))
    means = np.empty(n)
    for i in range(n):
        st = rng.integers(0, T - block, nb)
        means[i] = np.concatenate([r[s:s + block] for s in st])[:T].mean()
    return float((means <= 0).mean())


res = {"prereg": "research/ML02_currency_strength_ml_preregistration.md", "models": {}, "n_rows": int(len(X))}
sigs = {"L0_fixed_M02": X["l0"].fillna(0.0)}
preds = {}
for name, make in MODELS.items():
    p, imp = walk_forward(make)
    preds[name] = p
    sigs[name] = pd.Series(np.where(p >= 0.55, 1.0, np.where(p <= 0.45, -1.0, 0.0)), index=X.index).where(p.notna(), 0.0)
    res["models"][name] = {"importance_gain": None if imp is None else (imp / imp.sum()).round(3).to_dict()}

for name, s in sigs.items():
    S = sig_matrix(s)
    P = pnl(S)
    m = res["models"].setdefault(name, {})
    m["activity"] = float((S.loc["2016":"2020"] != 0).mean().mean())
    m["layers"] = {lay: {"dev": stats(dev(v)), **{k: stats(v[a:b]) for k, (a, b) in SUBS.items()},
                         "cmp_2021_23": stats(v["2021":"2023"])} for lay, v in P.items()}
    if name in preds:
        p = preds[name]
        for per, yrs in (("dev", DEV_YEARS), ("cmp", CMP_YEARS)):
            mask = X.year.isin(list(yrs)) & p.notna()
            m[f"acc_{per}"] = float(((p[mask] >= 0.5).astype(int) == X.y[mask]).mean())
            m[f"auc_{per}"] = float(roc_auc_score(X.y[mask], p[mask]))
            act = mask & ((p >= 0.55) | (p <= 0.45))
            m[f"hit_active_{per}"] = float(((p[act] >= 0.5).astype(int) == X.y[act]).mean()) if act.any() else None
        # random circular shifts of each pair's signal series (dev)
        Sd = S.loc["2016":"2020"]
        Rd = {lay: v for lay, v in P.items()}
        base = []
        Sv = Sd.to_numpy()
        for _ in range(NSHIFT):
            sh = np.column_stack([np.roll(Sv[:, j], rng.integers(60, len(Sv) - 60)) for j in range(NP)])
            base.append(stats(pnl(pd.DataFrame(sh, index=Sd.index, columns=PN))["cfd"]).get("sharpe", np.nan))
        m["random_p95"] = float(np.nanpercentile(base, 95))
        m["random_p50"] = float(np.nanpercentile(base, 50))
        m["loo"] = {c: stats(dev(pnl(S, [pn for (b, q), pn in zip(PAIRS, PN) if c not in (b, q)])["cfd"])).get("sharpe")
                    for c in CCY}
        m["p_raw"] = boot_p(dev(P["cfd"]))
    print(name, "dev SR gross %.2f fut %.2f cfd %.2f | active %.2f" % (
        m["layers"]["gross"]["dev"].get("sharpe", np.nan), m["layers"]["futures"]["dev"].get("sharpe", np.nan),
        m["layers"]["cfd"]["dev"].get("sharpe", np.nan), m["activity"]),
        {k: round(v, 3) for k, v in m.items() if k.startswith(("acc", "auc", "hit", "random"))}, flush=True)

# Holm over the two ML models + verdicts
ps = {k: res["models"][k]["p_raw"] for k in MODELS}
order = sorted(ps, key=ps.get)
run = 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, ps[k] * (len(order) - i)))
    res["models"][k]["p_holm"] = run
l0 = res["models"]["L0_fixed_M02"]["layers"]["cfd"]["dev"].get("sharpe", np.nan)
for k in MODELS:
    m = res["models"][k]
    d = m["layers"]["cfd"]
    crit = {
        "1_sharpe_ge_0.40": bool(d["dev"].get("sharpe", -9) >= 0.40),
        "2_pos_2_of_3": bool(sum(d[s].get("ann", -1) > 0 for s in SUBS) >= 2),
        "3_above_random_p95": bool(d["dev"].get("sharpe", -9) > m["random_p95"]),
        "4_loo_never_negative": bool(all((v if v is not None else -1) >= 0 for v in m["loo"].values())),
        "5_maxdd_le_3x_vol": bool(d["dev"].get("dd_over_vol", 99) <= 3),
        "6_holm_p_lt_0.05": bool(m["p_holm"] < 0.05),
        "7_beats_L0": bool(d["dev"].get("sharpe", -9) > l0),
    }
    m["criteria"], m["n_pass"] = crit, int(sum(crit.values()))
    m["verdict"] = "PASS" if all(crit.values()) else "FAIL"
    print(k, m["verdict"], m["n_pass"], "/7", crit, flush=True)

# volatility control (diagnostic): can the same pipeline learn |5d move| > trailing median?
pv, _ = walk_forward(MODELS["ML_B_lightgbm"], label="yv", sym=False)
for per, yrs in (("dev", DEV_YEARS), ("cmp", CMP_YEARS)):
    mask = X.year.isin(list(yrs)) & pv.notna() & X.yv.notna()
    res[f"vol_control_auc_{per}"] = float(roc_auc_score(X.yv[mask].astype(int), pv[mask]))
print("volatility control AUC dev %.3f cmp %.3f" % (res["vol_control_auc_dev"], res["vol_control_auc_cmp"]))
json.dump(res, open(out / "ml02_result.json", "w"), indent=1, default=float)
X.assign(p_logit=preds["ML_A_logistic"], p_lgbm=preds["ML_B_lightgbm"])[
    ["date", "pair", "y", "f5", "p_logit", "p_lgbm"]].to_csv(out / "ml02_predictions.csv.gz", index=False)
