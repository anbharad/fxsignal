"""RR05 — can a model LEARN (logistic / gradient boosting / back-prop neural net) whether a trade that is 30 pips against us
will come back? Features = everything known at that moment. Walk-forward by year (train < Y, test Y).
Economic use: cut trades at -30 when the model says 'won't come back'; compare with keep-all and cut-all."""
import glob, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
SPREAD = {"eurusd": 0.7, "audusd": 0.6, "audjpy": 0.6, "usdjpy": 1.4, "eurchf": 1.5, "eurgbp": 2.0, "gbpjpy": 2.3,
          "gbpchf": 2.4, "chfjpy": 2.8, "eurjpy": 3.2, "gbpusd": 5.0, "euraud": 6.6, "usdchf": 6.8, "audchf": 3.0, "gbpaud": 3.0}
T = pd.read_parquet(E + "rr01_D_with_mae.parquet")
S = T[T.mae_pips >= 30].copy(); S["came_back"] = (S.R > 0).astype(int)


def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low"]}); m["vol"] = b.volume
    return m[m.vol > 0].dropna()


t30 = {}
for p, g in S.groupby("pair"):
    m = load(p); TT = m.index; o, h, l = m.open.to_numpy(), m.high.to_numpy(), m.low.to_numpy(); pip = 0.01 if "jpy" in p else 0.0001
    for i, r in g.iterrows():
        a = TT.searchsorted(r.t); b = TT.searchsorted(r.t_exit - pd.Timedelta(minutes=15), side="right")
        adv = (o[a] - l[a:b]) / pip if r.side > 0 else (h[a:b] - o[a]) / pip
        t30[i] = TT[a + int(np.argmax(adv >= 30))] + pd.Timedelta(minutes=15)
S["t30"] = pd.Series(t30)
# features known at t30: last completed H1 bar (close <= t30)
F = pd.read_parquet(E + "pairs_full.parquet"); F = F[[c for c in F.columns if not c.startswith(("y_", "cs_F_"))]]
N = pd.read_parquet(E + "feat8.parquet"); PR = pd.read_parquet(E + "feat_prof03.parquet"); MP = pd.read_parquet(E + "td01_pred_BASE.parquet", columns=["p"])
key = pd.MultiIndex.from_arrays([S.t30.dt.floor("h"), S.pair], names=["time", "pair"])
X = F.join(N).join(PR).join(MP).reindex(key); X.index = S.index
side = S.side.to_numpy()
for c in list(X.columns):                      # direction-align everything signed
    if X[c].dtype.kind == "f" and (X[c].min() < 0) and c not in ("hour_berlin",):
        X[c] = X[c] * side
X["model_p_ours"] = np.where(side > 0, X.p, 1 - X.p)
X["hours_in_trade"] = (S.t30 - S.t).dt.total_seconds() / 3600
X["stop_pips"] = S.risk_pips; X["room_to_stop"] = (S.risk_pips - 30) / S.risk_pips
X["side"] = side; X["pair_id"] = pd.Categorical(S.pair).codes
DROP = os.environ.get("DROP", "").split(",") if os.environ.get("DROP") else []
X = X.drop(columns=[c for c in DROP if c in X.columns])
X = X.astype("float32"); y = S.came_back.to_numpy(); yr = S.t.dt.year.to_numpy()
print(f"trades 30 pips against: {len(S)}, came back: {y.sum()} ({y.mean():.1%}); features: {X.shape[1]}")
# P&L for the policies: keep -> original net pips; cut at -30 -> -30 - spread - 0.5 slip (+ already paid entry half? spread counted once round trip)
pipv = S.pair.map(SPREAD).to_numpy()
keep_pips = S.net_pips.to_numpy(); cut_pips = -30 - pipv - 0.5
models = {
    "logistic regression": lambda: LogisticRegression(C=0.1, max_iter=500),
    "gradient boosting (LightGBM)": lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=2),
    "neural net (back-propagation)": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, learning_rate_init=1e-3, max_iter=200, early_stopping=True, random_state=0),
}
res = []
for name, mk in models.items():
    p_all = np.full(len(S), np.nan); thr_all = np.full(len(S), np.nan)
    for Y in range(2016, 2026):
        tr, te = yr < Y, yr == Y
        if te.sum() == 0 or y[tr].sum() < 20: continue
        Xtr, Xte = X[tr], X[te]
        if "boosting" not in name:
            med, sd = Xtr.median(), Xtr.std().replace(0, 1)
            Xtr = ((Xtr - med) / sd).fillna(0).clip(-6, 6); Xte = ((Xte - med) / sd).fillna(0).clip(-6, 6)
        m = mk().fit(Xtr, y[tr]); p_all[te] = m.predict_proba(Xte)[:, 1]
        # threshold chosen on TRAINING years only: cut below thr if it maximises training P&L
        ptr = m.predict_proba(Xtr)[:, 1]
        best = (keep_pips[tr].sum(), 0.0)
        for q in np.quantile(ptr, np.linspace(0.05, 0.95, 19)):
            pnl = np.where(ptr < q, cut_pips[tr], keep_pips[tr]).sum()
            if pnl > best[0]: best = (pnl, q)
        thr_all[te] = best[1]
    ok = ~np.isnan(p_all)
    auc = roc_auc_score(y[ok], p_all[ok])
    pol = np.where(p_all[ok] < thr_all[ok], cut_pips[ok], keep_pips[ok])
    res.append({"learner": name, "AUC (0.5 = coin flip)": round(auc, 3), "trades tested": int(ok.sum()),
                "keep all: pips/trade": round(keep_pips[ok].mean(), 1), "cut all at -30: pips/trade": round(cut_pips[ok].mean(), 1),
                "model decides: pips/trade": round(pol.mean(), 1), "share cut": round((p_all[ok] < thr_all[ok]).mean(), 2)})
    if "boosting" in name:
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=2).fit(X, y)
        imp = pd.Series(m.booster_.feature_importance("gain"), index=X.columns); imp = (imp / imp.sum()).sort_values(ascending=False)
        top = imp.head(8).round(3).to_dict()
pd.set_option("display.width", 220); print(pd.DataFrame(res).to_string(index=False))
print("\nwhat the boosting model leans on most:", top)
