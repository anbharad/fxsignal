"""RESID01 — per-currency residual plots and R² for 'explain' (same-day drivers -> same-day move) vs 'predict'
(today's info -> tomorrow's move). Daily samples at 21:00 UTC, walk-forward yearly ridge, test 2014-2026-12."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import lightgbm as lgb
P = pd.read_parquet("/home/claude/eda/panel_full.parquet")
drv = [c for c in P.columns if c.startswith("D_") and c.endswith("_24")]
mom = [c for c in P.columns if c.startswith(("P_mom", "X_rank", "V_emadist", "V_rangepos", "V_rv"))]
Y = P["y_24"].unstack("ccy")
past = Y.shift(24)  # S(t) - S(t-24 bars): the move that just happened
rows = []; res = {}
for c in Y.columns:
    d = P.xs(c, level="ccy")[drv + mom].copy()
    d["past24"] = past[c]; d["next24"] = Y[c]
    d = d[d.index.hour == 21].dropna(subset=["past24", "next24"])
    t = d.index
    for job, feats, target in [("explain", drv, "past24"), ("predict", drv + mom, "next24")]:
        fit = pd.Series(np.nan, index=d.index); fit_g = pd.Series(np.nan, index=d.index)
        for yr in range(2014, 2027):
            tr = (t < pd.Timestamp(f"{yr}-01-01", tz="UTC") - pd.Timedelta(days=2)) & (t >= pd.Timestamp("2010-06-01", tz="UTC")); te = t.year == yr
            X = d[feats].fillna(0)
            mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
            m = Ridge(alpha=10.0).fit((X[tr] - mu) / sd, d.loc[tr, target]); fit[te] = m.predict((X[te] - mu) / sd)
            if job == "predict":
                g = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100, verbose=-1, n_jobs=2).fit(X[tr], d.loc[tr, target])
                fit_g[te] = g.predict(X[te])
        ok = fit.notna(); yv, fv = d.loc[ok, target], fit[ok]
        r2 = r2_score(yv, fv); hit = (np.sign(fv) == np.sign(yv)).mean()
        row = {"ccy": c, "job": job, "days": int(ok.sum()), "R2_oos": round(r2, 3), "corr": round(np.corrcoef(yv, fv)[0, 1], 3), "direction_hit": round(hit, 3)}
        if job == "predict":
            row["R2_oos_lightgbm"] = round(r2_score(yv, fit_g[ok]), 3)
        rows.append(row); res[(c, job)] = (fv.to_numpy(), (yv - fv).to_numpy(), r2)
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv("/home/claude/eda/resid01_r2.csv", index=False)
# ---- figure: 2 rows (explain / predict) x 6 currencies, residual vs fitted
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
ccys = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
fig, ax = plt.subplots(2, 6, figsize=(18, 7.2), sharey="row")
for i, job in enumerate(["explain", "predict"]):
    for j, c in enumerate(ccys):
        a = ax[i, j]; fv, rv, r2 = res[(c, job)]
        a.scatter(fv, rv, s=9, color=BLUE, alpha=0.25, linewidths=0)
        a.axhline(0, color=INK2, lw=1)
        a.set_ylim(-150, 150)
        a.set_xlim(np.percentile(fv, 0.5) * 1.3, np.percentile(fv, 99.5) * 1.3)
        a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        for s in ("left", "bottom"): a.spines[s].set_color("#bbbbbb")
        a.tick_params(colors=INK2, labelsize=9)
        a.set_title(f"{c}   R² = {r2:.2f}", color=INK, fontsize=12, fontweight="bold" if job == "explain" else "normal", loc="left")
        if j == 0:
            a.set_ylabel("residual (bp)\nactual − fitted", color=INK2, fontsize=10)
        if i == 1:
            a.set_xlabel("fitted move (bp)", color=INK2, fontsize=10)
fig.text(0.01, 0.965, "EXPLAIN  —  today's 24h currency move from today's bonds, stock indices, VIX, gold, oil, copper", color=INK, fontsize=13, fontweight="bold")
fig.text(0.01, 0.485, "PREDICT  —  tomorrow's 24h move from today's same data + momentum / range / volatility", color=INK, fontsize=13, fontweight="bold")
fig.text(0.01, 0.005, "Daily samples 21:00 UTC, 2014–Dec 2026, out-of-sample (ridge regression retrained yearly on past data only). 1 bp ≈ 1.1 EURUSD pips. Y-axis clipped at ±150 bp.",
         color=INK2, fontsize=9)
plt.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.subplots_adjust(hspace=0.42)
fig.savefig("/home/claude/eda/residual_plots_6ccy.png", dpi=130, facecolor="white")
print("saved")
