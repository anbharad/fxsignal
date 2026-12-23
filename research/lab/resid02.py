"""RESID02 — model adjustments suggested by the RESID01 residual plots (out-of-sample 2014-2026, yearly walk-forward).
V0 ridge a=10 (RESID01) | V1 ridge, alpha by time-series CV (shrinkage) | V2 Huber robust + winsorised target
V3 vol-scaled target (move / trailing 60-day vol), ridge-CV | V4 = V2 + V3 | V5 = V4 + CHF trained without the SNB-floor era
Diagnostics: OOS R², corr, direction hit, residual-vs-fitted slope (0 = no shrink needed)."""
import numpy as np, pandas as pd, warnings, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV, HuberRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
P = pd.read_parquet("/home/claude/eda/panel_full.parquet")
drv = [c for c in P.columns if c.startswith("D_") and c.endswith("_24")]
mom = [c for c in P.columns if c.startswith(("P_mom", "X_rank", "V_emadist", "V_rangepos", "V_rv"))]
Y = P["y_24"].unstack("ccy"); past = Y.shift(24)
SNB = (pd.Timestamp("2011-08-01", tz="UTC"), pd.Timestamp("2015-02-28", tz="UTC"))
ALPHAS = np.logspace(-1, 4, 16)


def fit_predict(v, Xtr, ytr, Xte, vol_tr, vol_te):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    A, B = ((Xtr - mu) / sd).to_numpy(), ((Xte - mu) / sd).to_numpy()
    scaled = v in ("V3", "V4", "V5")
    yt = ytr / vol_tr if scaled else ytr.copy()
    if v in ("V2", "V4", "V5"):
        lo, hi = np.percentile(yt, [1, 99]); yt = np.clip(yt, lo, hi)
    if v == "V0":
        m = Ridge(alpha=10.0)
    elif v in ("V2", "V4", "V5"):
        m = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=500)
    else:
        m = RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(5))
    m.fit(A, yt); f = m.predict(B)
    return f * vol_te if scaled else f


rows, store = [], {}
VARS = ["V0", "V1", "V2", "V3", "V4", "V5"]
for c in Y.columns:
    d = P.xs(c, level="ccy")[drv + mom].copy(); d["past24"] = past[c]; d["next24"] = Y[c]
    d = d[d.index.hour == 21].dropna(subset=["past24", "next24"])
    d["vol"] = d["past24"].shift(1).rolling(60, min_periods=20).std().bfill()  # trailing daily vol, known at t
    t = d.index
    for job, feats, target in [("explain", drv, "past24"), ("predict", drv + mom, "next24")]:
        X = d[feats].fillna(0)
        for v in VARS:
            if v == "V5" and c != "CHF":
                continue
            fit = pd.Series(np.nan, index=d.index)
            for yr in range(2014, 2027):
                tr = (t < pd.Timestamp(f"{yr}-01-01", tz="UTC") - pd.Timedelta(days=2)) & (t >= pd.Timestamp("2010-06-01", tz="UTC"))
                if v == "V5":
                    tr &= ~((t >= SNB[0]) & (t <= SNB[1]))
                te = t.year == yr
                fit[te] = fit_predict(v, X[tr], d.loc[tr, target].to_numpy(), X[te], d.loc[tr, "vol"].to_numpy(), d.loc[te, "vol"].to_numpy())
            ok = fit.notna(); yv, fv = d.loc[ok, target].to_numpy(), fit[ok].to_numpy(); r = yv - fv
            slope = np.polyfit(fv, r, 1)[0]
            rows.append({"ccy": c, "job": job, "variant": v, "R2": r2_score(yv, fv), "corr": np.corrcoef(yv, fv)[0, 1],
                         "dir_hit": (np.sign(fv) == np.sign(yv)).mean(), "resid_slope": slope})
            store[(c, job, v)] = (fv, r, r2_score(yv, fv))
R = pd.DataFrame(rows); R.to_csv("/home/claude/eda/resid02.csv", index=False)
pd.set_option("display.width", 200)
for job in ("explain", "predict"):
    print(f"\n=== {job.upper()}: out-of-sample R² by variant")
    print(R[R.job == job].pivot(index="ccy", columns="variant", values="R2").round(3).to_string())
    print("  residual-vs-fitted slope (0 is ideal):")
    print(R[R.job == job].pivot(index="ccy", columns="variant", values="resid_slope").round(2).to_string())
    print("  direction hit:")
    print(R[R.job == job].pivot(index="ccy", columns="variant", values="dir_hit").round(3).to_string())
# figure: best adjusted variant per job (V4; CHF V5) residual vs fitted
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
ccys = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
fig, ax = plt.subplots(2, 6, figsize=(18, 7.2), sharey="row")
for i, job in enumerate(["explain", "predict"]):
    for j, c in enumerate(ccys):
        v = "V2" if job == "explain" else "V1"
        fv, rv, r2 = store[(c, job, v)]; r0 = store[(c, job, "V0")][2]
        a = ax[i, j]; a.scatter(fv, rv, s=9, color=BLUE, alpha=0.25, linewidths=0); a.axhline(0, color=INK2, lw=1)
        a.set_ylim(-150, 150); a.set_xlim(np.percentile(fv, 0.5) * 1.3, np.percentile(fv, 99.5) * 1.3)
        a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        for s in ("left", "bottom"): a.spines[s].set_color("#bbbbbb")
        a.tick_params(colors=INK2, labelsize=9)
        a.set_title(f"{c}   R² {r0:.2f} → {r2:.2f}", color=INK, fontsize=12, fontweight="bold" if job == "explain" else "normal", loc="left")
        if j == 0: a.set_ylabel("residual (bp)\nactual − fitted", color=INK2, fontsize=10)
        if i == 1: a.set_xlabel("fitted move (bp)", color=INK2, fontsize=10)
fig.text(0.01, 0.965, "EXPLAIN (adjusted)  —  robust Huber regression, extreme days capped at the 1st/99th percentile", color=INK, fontsize=13, fontweight="bold")
fig.text(0.01, 0.485, "PREDICT (adjusted)  —  ridge with shrinkage chosen by time-series cross-validation; tomorrow's 24h move", color=INK, fontsize=13, fontweight="bold")
fig.text(0.01, 0.005, "R² before → after adjustment. Daily samples 21:00 UTC, 2014–Dec 2026, out-of-sample, retrained yearly on past data only. Y-axis clipped at ±150 bp.", color=INK2, fontsize=9)
plt.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.subplots_adjust(hspace=0.42)
fig.savefig("/home/claude/eda/residual_plots_adjusted.png", dpi=130, facecolor="white"); print("saved")
