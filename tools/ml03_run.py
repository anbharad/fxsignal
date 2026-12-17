"""ML03 (exploratory): other model families on the ML01 OHLC-only dataset.
Modes:
  tab     train Decision tree, Random forest, Neural network (MLP) walk-forward -> reports/ml03/preds_tab.csv.gz
  export  write the RNN input bundle (rows + per-bar sequences) -> research/ml03_bundle/
  trade   trade every prediction set (tab + rnn if present) with the ML01 rules, filters and EUR 10k account sim
usage: python tools/ml03_run.py <h1_dir> <mode>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech, mlfeat  # noqa: E402
import t_run  # noqa: E402

H1, MODE = sys.argv[1], sys.argv[2]
OUT = Path("reports/ml03")
OUT.mkdir(parents=True, exist_ok=True)
bars, arr, feats, X, FE, seq = mlfeat.build(H1, t_run)

if MODE == "tab":
    MODELS = {
        "DecisionTree": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=500, random_state=42),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=200,
                                                       max_features=0.5, n_jobs=2, random_state=42),
        "NeuralNet": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                                          early_stopping=True, max_iter=200,
                                                                          random_state=42)),
    }
    rng = np.random.default_rng(3)
    z = 0.3 * X.ret4.clip(-3, 3) / 3 - 0.3 * (X.rsi14 - 50) / 50 * (X.adx < 20) + 0.2 * X.usd_mom4.clip(-50, 50) / 50
    X["yplant"] = (z + rng.normal(0, 1, len(X)) > 0).astype(int)
    out = X[["pair", "t", "time", "y"]].copy()
    for name, make in MODELS.items():
        for ycol in ("yplant", "y"):
            pr = pd.Series(np.nan, index=X.index)
            for yr in range(2013, 2024):
                s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
                trn = X[X.time < s0 - pd.Timedelta(days=6)]
                te = X[X.yr == yr]
                pr.loc[te.index] = make().fit(trn[FE], trn[ycol]).predict_proba(te[FE])[:, 1]
            mk = pr.notna()
            if ycol == "yplant":
                print(f"{name:12} plant test AUC {roc_auc_score(X.yplant[mk], pr[mk]):.3f} (oracle "
                      f"{roc_auc_score(X.yplant[mk], z[mk]):.3f})", flush=True)
            else:
                act = mk & ((pr >= 0.55) | (pr <= 0.45))
                print(f"{name:12} real   OOS AUC {roc_auc_score(X.y[mk], pr[mk]):.3f} | active {act.sum() / mk.sum():.1%}"
                      f" | hit when active {((pr[act] >= .5).astype(int) == X.y[act]).mean():.3f}", flush=True)
                out[f"p_{name}"] = pr
    out.to_csv(OUT / "preds_tab.csv.gz", index=False)

elif MODE == "export":
    B = Path("research/ml03_bundle")
    B.mkdir(parents=True, exist_ok=True)
    X[["pair", "t", "time", "y", "yr"]].to_csv(B / "rows.csv.gz", index=False)
    np.savez_compressed(B / "seq.npz", **{p: seq[p] for p in tech.PAIRS})
    print("bundle written", {p: seq[p].shape for p in tech.PAIRS})

elif MODE == "trade":
    P = pd.read_csv(OUT / "preds_tab.csv.gz")
    rnn = Path("reports/ml03/preds_rnn.csv.gz")
    if rnn.exists():
        R = pd.read_csv(rnn)
        P = P.merge(R.drop(columns=[c for c in ("time", "y") if c in R]), on=["pair", "t"], how="left")
    models = [c[2:] for c in P.columns if c.startswith("p_")]
    for m in models:
        mk = P[f"p_{m}"].notna()
        print(f"{m:12} OOS AUC {roc_auc_score(P.y[mk], P[f'p_{m}'][mk]):.3f}")

    def spec_for(m):
        def ml_spec(name, b):
            n = len(b.h4)
            g = P[P.pair == b.pair]
            pv = np.full(n, np.nan)
            pv[g.t.to_numpy()] = g[f"p_{m}"].to_numpy()
            with np.errstate(invalid="ignore"):
                el, es = pv >= 0.55, pv <= 0.45
            F0 = np.zeros(n, bool)
            return tech.Spec(el, es, np.full(n, np.inf), np.full(n, -np.inf), 1.5, F0, F0, 0, 0.0, 1.0)
        return ml_spec

    START, MAXO = 10000.0, 10

    def sim(df, risk, fixed, bp, mn):
        ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                        pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
        ev = ev.sort_values(["t", "k"])
        eq, open_r = START, {}
        for t, k, i in ev.itertuples(index=False):
            if k == 1:
                if len(open_r) < MAXO:
                    open_r[i] = risk * eq
            elif i in open_r:
                r = open_r.pop(i)
                eq += r * (df.at[i, "R_gross"] - fixed[i]) - (2 * max(bp * r / df.at[i, "stop_frac"], mn) if (bp or mn) else 0)
                if eq <= 0:
                    return 0.0
        return eq

    lines = ["model | trades/yr | win | gross R | CapCom net R | EUR10k@1.5%: no costs / Capital.com / raw ECN best"]
    for m in models:
        tech.make_spec = spec_for(m)
        TR = pd.concat([t_run.trades_for(p, bars[p], arr[p], m) for p in tech.PAIRS], ignore_index=True)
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
        mk_ = 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R
        sp, fin = TR.cost_spread_R.to_numpy(), TR.cost_fin_R.to_numpy()
        e0 = sim(TR, 0.015, np.zeros(len(TR)), 0, 0)
        e1 = sim(TR, 0.015, sp + mk_.to_numpy() + fin, 0, 0)
        e2 = sim(TR, 0.015, 0.5 * sp + fin / 3, 0.35e-4, 0)
        net = (TR.R_gross - TR.cost_spread_R - mk_ - TR.cost_fin_R).mean()
        lines.append(f"{m:12} | {len(TR) / 11:5.0f} | {(TR.R_gross > 0).mean():.0%} | {TR.R_gross.mean():+.4f} | {net:+.4f} | "
                     f"EUR {e0:,.0f} / {e1:,.0f} / {e2:,.0f}")
        print(lines[-1], flush=True)
    (OUT / "ml03_trade.txt").write_text("\n".join(lines))
