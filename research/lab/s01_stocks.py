"""S01 — ML direction models on NVDA/GOOGL/MSFT (research/S01_stocks_ml_preregistration.md).
usage:
  python research/lab/s01_stocks.py features <data_dir> <out.parquet>          (env CUTOFF=YYYY-MM-DD for the leak test)
  python research/lab/s01_stocks.py test     <panel.parquet> <out_dir> [models]
  python research/lab/s01_stocks.py holdout  <panel.parquet> <out_dir> <model>
  python research/lab/s01_stocks.py latest   <panel.parquet> <out_dir> <model>
"""
import os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
STOCKS = ["NVDA", "GOOGL", "MSFT"]
COST = 5.0  # bp per side per position change


def load(d, name):
    df = pd.read_csv(Path(d) / f"{name}.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated()].sort_index()
    if "Adj Close" in df.columns and df["Close"].notna().all():
        f = df["Adj Close"] / df["Close"]
        for c in ["Open", "High", "Low"]:
            df[c] = df[c] * f
        df["Close"] = df["Adj Close"]
    cut = os.environ.get("CUTOFF")
    if cut:
        df = df[df.index < pd.Timestamp(cut)]
    return df[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]].dropna(subset=["Close"])


def features(d):
    import ta
    ctx = {k: load(d, k) for k in ["SPY", "QQQ", "SMH", "VIX", "TNX"]}
    parts = []
    for s in STOCKS:
        x = load(d, s)
        o, h, l, c, v = x.Open, x.High, x.Low, x.Close, x.Volume
        F = pd.DataFrame(index=x.index)
        lr = np.log(c)
        for n in (1, 2, 3, 5, 10, 20, 60, 120, 250):
            F[f"ret{n}"] = (lr - lr.shift(n)) * 100
        r1 = lr.diff()
        for n in (5, 20, 60):
            F[f"vol{n}"] = r1.rolling(n).std() * np.sqrt(252) * 100
        F["vol_ratio"] = F.vol5 / F.vol60
        atr = ta.volatility.average_true_range(h, l, c, 14)
        F["atr_pct"] = atr / c * 100
        F["rsi2"], F["rsi14"] = ta.momentum.rsi(c, 2), ta.momentum.rsi(c, 14)
        F["macd_hist"] = ta.trend.macd_diff(c) / atr
        bb = ta.volatility.BollingerBands(c, 20, 2)
        F["bb_pct"], F["bb_width"] = bb.bollinger_pband(), bb.bollinger_wband()
        F["stoch"] = ta.momentum.stoch(h, l, c, 14, 3)
        F["cci"] = ta.trend.cci(h, l, c, 20)
        F["willr"] = ta.momentum.williams_r(h, l, c, 14)
        adx = ta.trend.ADXIndicator(h, l, c, 14)
        F["adx"], F["di_diff"] = adx.adx(), adx.adx_pos() - adx.adx_neg()
        F["aroon"] = ta.trend.AroonIndicator(h, l, 25).aroon_indicator()
        for n in (20, 50, 200):
            F[f"ema{n}_dist"] = (c / c.ewm(span=n, adjust=False).mean() - 1) * 100
        F["dist_52w_high"] = (c / h.rolling(252).max() - 1) * 100
        F["dist_52w_low"] = (c / l.rolling(252).min() - 1) * 100
        F["body"] = (c - o) / atr
        F["upwick"] = (h - np.maximum(o, c)) / atr
        F["dnwick"] = (np.minimum(o, c) - l) / atr
        F["gap"] = (np.log(o) - lr.shift()) * 100
        dv = c * v
        F["vol_z"] = (v - v.rolling(60).mean()) / v.rolling(60).std()
        F["dollar_vol_z"] = (np.log(dv) - np.log(dv).rolling(250).mean()) / np.log(dv).rolling(250).std()
        F["obv_slope"] = ta.volume.on_balance_volume(c, v).diff(20) / v.rolling(20).sum()
        F["mfi"] = ta.volume.money_flow_index(h, l, c, v, 14)
        F["cmf"] = ta.volume.chaikin_money_flow(h, l, c, v, 20)
        # market context (aligned to the stock's dates, same-day closes)
        for k in ["SPY", "QQQ", "SMH"]:
            cc = np.log(ctx[k].Close.reindex(x.index).ffill())
            for n in (1, 5, 20):
                F[f"{k}_ret{n}"] = (cc - cc.shift(n)) * 100
        q = np.log(ctx["QQQ"].Close.reindex(x.index).ffill()).diff()
        F["rel_qqq20"] = F.ret20 - F.QQQ_ret20
        beta = r1.rolling(250).cov(q) / q.rolling(250).var()
        resid = r1 - beta.shift() * q
        F["beta250"] = beta
        F["resid5"] = resid.rolling(5).sum() * 100
        F["resid20"] = resid.rolling(20).sum() * 100
        vix = ctx["VIX"].Close.reindex(x.index).ffill()
        F["vix"], F["vix_chg5"] = vix, vix - vix.shift(5)
        tnx = ctx["TNX"].Close.reindex(x.index).ffill()
        F["tnx_chg5"], F["tnx_chg20"] = tnx - tnx.shift(5), tnx - tnx.shift(20)
        F["wday"], F["month"] = x.index.weekday, x.index.month
        F["turn_of_month"] = ((x.index.day >= 26) | (x.index.day <= 3)).astype(int)
        F["y1"] = (lr.shift(-1) - lr) * 100
        F["y5"] = (lr.shift(-5) - lr) * 100
        F["stock"] = s
        parts.append(F)
    P = pd.concat(parts).set_index("stock", append=True)
    P.index.names = ["date", "stock"]
    return P[P.index.get_level_values("date") >= pd.Timestamp("2011-01-01")]


def make(name):
    import lightgbm as lgb, xgboost as xgb
    from catboost import CatBoostClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC
    return {
        "logistic": lambda: LogisticRegression(C=0.05, max_iter=500),
        "naive_bayes": lambda: GaussianNB(),
        "knn": lambda: KNeighborsClassifier(n_neighbors=100),
        "linear_svm": lambda: CalibratedClassifierCV(LinearSVC(C=0.01, dual=False), cv=3),
        "rbf_svm": lambda: CalibratedClassifierCV(SVC(C=1.0, gamma="scale"), cv=3),
        "random_forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=2, random_state=0),
        "extra_trees": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=2, random_state=0),
        "lightgbm": lambda: lgb.LGBMClassifier(learning_rate=0.03, n_estimators=300, num_leaves=15, min_child_samples=100,
                                               subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0),
        "xgboost": lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=50, subsample=0.7,
                                             colsample_bytree=0.7, reg_lambda=5.0, tree_method="hist", n_jobs=2, verbosity=0, random_state=0),
        "catboost": lambda: CatBoostClassifier(iterations=300, learning_rate=0.05, depth=5, l2_leaf_reg=5, verbose=0, thread_count=2, random_seed=0),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, learning_rate_init=5e-4, batch_size=128,
                                     early_stopping=True, max_iter=200, random_state=0),
    }[name]()


ALL = ["logistic", "naive_bayes", "knn", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "lightgbm", "xgboost", "catboost", "mlp"]
TREES = {"random_forest", "extra_trees", "lightgbm", "xgboost", "catboost"}
ENS = ["logistic", "lightgbm", "xgboost", "catboost", "mlp"]


def fit_predict(name, P, feats, tr, te, target):
    X = P[feats]
    med, sd = X[tr].median(), X[tr].std().replace(0, 1)
    oh = pd.get_dummies(pd.Categorical(P.index.get_level_values("stock"), categories=STOCKS)).to_numpy(float)
    if name in TREES:
        A = np.hstack([X.fillna(med).to_numpy(), oh])
    else:
        A = np.hstack([((X - med) / sd).clip(-5, 5).fillna(0).to_numpy(), oh])
    y = (P[target] > 0).astype(int).to_numpy()
    m = make(name); m.fit(A[tr], y[tr])
    return m.predict_proba(A[te])[:, 1]


def label_known(P, target, before):
    h = 1 if target == "y1" else 5
    d = P.index.get_level_values("date")
    # last label-known date: date + h trading days < before; approximate with calendar purge of h+3 days
    return (d < before - pd.Timedelta(days=h + 3)) & P[target].notna().to_numpy()


def run_models(P, models, years, target, train_start="2011-01-01"):
    feats = [c for c in P.columns if c not in ("y1", "y5")]
    d = P.index.get_level_values("date")
    out = {}
    for name in models:
        t0 = time.time(); p = pd.Series(np.nan, index=P.index)
        for Y in years:
            s = pd.Timestamp(f"{Y}-01-01")
            tr = label_known(P, target, s) & (d >= pd.Timestamp(train_start))
            te = (d.year == Y) & P[target].notna().to_numpy()
            if te.sum() == 0: continue
            p[te] = fit_predict(name, P, feats, tr, te, target)
        out[name] = p.dropna()
        print(f"  {target} {name}: {time.time() - t0:.0f}s", flush=True)
    if all(m in out for m in ENS):
        out["ensemble"] = pd.concat([out[m] for m in ENS], axis=1).mean(axis=1)
    return out


def boot_auc_p(y, p, dates, B=1000, block=20):
    from sklearn.metrics import roc_auc_score
    ud = np.array(sorted(set(dates))); nb = int(np.ceil(len(ud) / block))
    blocks = [ud[i * block:(i + 1) * block] for i in range(nb)]
    idx_by_date = pd.Series(np.arange(len(dates))).groupby(np.asarray(dates)).apply(list)
    rng = np.random.default_rng(0); aucs = []
    for _ in range(B):
        sel = rng.integers(0, nb, nb)
        ii = [i for b in sel for dd in blocks[b] for i in idx_by_date[dd]]
        aucs.append(roc_auc_score(y[ii], p[ii]))
    return float(np.mean(np.array(aucs) <= 0.5))


def strat(P, p):
    """long if p>0.5 else cash; long/short secondary; buy & hold benchmark. Per stock and equal-weight."""
    df = pd.DataFrame({"p": p, "r": P.loc[p.index, "y1"] / 100}).dropna()
    rows, eq = [], {}
    for s, g in list(df.groupby(level="stock")) + [("EQUAL-WEIGHT", None)]:
        if g is None:
            dd = {k: pd.DataFrame({s2: eq[s2][k] for s2 in STOCKS}).mean(axis=1) for k in ["long_flat", "long_short", "buy_hold"]}
        else:
            g = g.droplevel("stock").sort_index()
            simple = np.expm1(g.r)
            pos = (g.p > 0.5).astype(float); ls = np.where(g.p > 0.5, 1.0, -1.0)
            lf = pos * simple - COST / 1e4 * pos.diff().abs().fillna(pos.iloc[0])
            lsr = ls * simple - COST / 1e4 * pd.Series(ls, index=g.index).diff().abs().fillna(1)
            bh = simple
            dd = {"long_flat": lf, "long_short": lsr, "buy_hold": bh}
            eq[s] = dd
        for k, x in dd.items():
            n = len(x); cagr = (1 + x).prod() ** (252 / n) - 1
            curve = (1 + x).cumprod(); mdd = (curve / curve.cummax() - 1).min()
            rows.append({"stock": s, "strategy": k, "CAGR": cagr, "Sharpe": x.mean() / x.std() * np.sqrt(252), "maxDD": mdd,
                         "time_in_mkt": float((x != 0).mean()) if k != "buy_hold" else 1.0})
    return pd.DataFrame(rows)


def classif(P, preds, target):
    from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score
    rows, cms = [], {}
    for name, p in preds.items():
        y = (P.loc[p.index, target] > 0).astype(int).to_numpy(); pp = np.clip(p.to_numpy(), 1e-6, 1 - 1e-6)
        base = y.mean(); yp = (pp > 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        yrs = p.index.get_level_values("date").year
        auc_y = pd.Series({Y: roc_auc_score(y[yrs == Y], pp[yrs == Y]) for Y in sorted(set(yrs))})
        rows.append({"model": name, "n": len(y), "base_up": base, "pred_up": yp.mean(), "accuracy": (tp + tn) / len(y),
                     "acc_always_up": base, "prec_up": tp / max(tp + fp, 1), "recall_up": tp / max(tp + fn, 1),
                     "recall_down": tn / max(tn + fp, 1), "AUC": roc_auc_score(y, pp), "AUC_by_year": auc_y.round(3).to_dict(),
                     "logloss": log_loss(y, pp), "logloss_base": log_loss(y, np.full(len(y), base))})
        cms[name] = (tn, fp, fn, tp)
    return pd.DataFrame(rows).sort_values("AUC", ascending=False), cms


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    cmd = sys.argv[1]
    if cmd == "features":
        P = features(sys.argv[2]); P.to_parquet(sys.argv[3]); print(P.shape, P.index.get_level_values("date").min(), P.index.get_level_values("date").max())
        sys.exit()
    P = pd.read_parquet(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
    d = P.index.get_level_values("date")
    if cmd == "test":
        T = P[d < pd.Timestamp("2026-01-01")]
        models = sys.argv[4].split(",") if len(sys.argv) > 4 else ALL
        for target in ("y1", "y5"):
            preds = run_models(T, models, range(2022, 2026), target)
            pd.DataFrame(preds).to_parquet(OUT / f"test_preds_{target}.parquet")
            C, cms = classif(T, preds, target); C.to_csv(OUT / f"test_classif_{target}.csv", index=False)
            print(f"\n=== TEST 2022-2025 target {target} ===\n", C.drop(columns="AUC_by_year").round(4).to_string(index=False))
            print(C[["model", "AUC_by_year"]].to_string(index=False))
            if target == "y1":
                best = C.iloc[0].model
                tn, fp, fn, tp = cms[best]
                print(f"\nconfusion {best} (rows actual DOWN/UP, cols pred DOWN/UP): [[{tn} {fp}] [{fn} {tp}]]")
                S = pd.concat([strat(T, preds[m]).assign(model=m) for m in preds]); S.to_csv(OUT / "test_strategy_y1.csv", index=False)
                print("\nstrategy (2022-2025), equal-weight 3 stocks:\n", S[S.stock == "EQUAL-WEIGHT"].round(3).to_string(index=False))
    elif cmd in ("holdout", "latest"):
        model = sys.argv[4]
        if cmd == "holdout":
            for target in ("y1", "y5"):
                preds = run_models(P, [model] + ([m for m in ENS if m != model] if model == "ensemble" else []), [2026], target) \
                    if model != "ensemble" else run_models(P, ENS, [2026], target)
                p = preds[model]
                p.to_frame("p").to_parquet(OUT / f"holdout_{target}.parquet")
                C, cms = classif(P, {model: p}, target)
                y = (P.loc[p.index, target] > 0).astype(int).to_numpy()
                pv = boot_auc_p(y, p.to_numpy(), p.index.get_level_values("date"))
                print(f"\n=== HOLDOUT 2026 ({model}, {target}) n={len(p)} last date {p.index.get_level_values('date').max().date()} ===")
                print(C.drop(columns="AUC_by_year").round(4).to_string(index=False)); print("bootstrap one-sided p(AUC<=0.5):", round(pv, 3))
                tn, fp, fn, tp = cms[model]; print(f"confusion [[{tn} {fp}] [{fn} {tp}]]")
                if target == "y1":
                    S = strat(P, p); S.to_csv(OUT / "holdout_strategy.csv", index=False); print(S.round(3).to_string(index=False))
                    ew = S[S.stock == "EQUAL-WEIGHT"].set_index("strategy").Sharpe
                    auc = C.iloc[0].AUC
                    print("PRIMARY:", "PASS" if (auc > 0.5 and pv < 0.05 and ew["long_flat"] >= ew["buy_hold"]) else "FAIL")
        else:
            feats = [c for c in P.columns if c not in ("y1", "y5")]
            last = d.max(); rows = []
            for target in ("y1", "y5"):
                names = ENS if model == "ensemble" else [model]
                tr = P[target].notna().to_numpy(); te = (d == last)
                ps = np.mean([fit_predict(n, P, feats, tr, te, target) for n in names], axis=0)
                for s, pv in zip(P.index[te].get_level_values("stock"), ps):
                    rows.append({"stock": s, "as_of_close": last.date(), "horizon": "next day" if target == "y1" else "next 5 days", "P_up": round(pv, 3)})
            L = pd.DataFrame(rows).pivot(index="stock", columns="horizon", values="P_up"); L.to_csv(OUT / "latest_predictions.csv")
            print(f"Latest predictions from close of {last.date()} ({model}):\n", L.to_string())
