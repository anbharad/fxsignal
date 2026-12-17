import sys, numpy as np, pandas as pd
sys.argv = ["x", "/tmp/v102p"]
src = open("research/lab/v102_run.py").read()
src = src[:src.index("preds = {k: pd.Series")]          # build the dataset + functions only
sys.path.insert(0, "/home/claude/fxsignal"); __file__ = "/home/claude/fxsignal/research/lab/v102_run.py"
exec(compile(src, "v102", "exec"))
rng = np.random.default_rng(5)
# plant: a weak true signal in 2 parameters (expected daily IC ~0.05, like a realistic small edge)
X["yplant"] = 0.05 * X["y2_chg5"] + 0.04 * X["s20"] + rng.normal(0, 1, len(X))
for yr in (2017, 2020):
    tr = X[X.date < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=3)]
    m, a = fit_lasso(tr, FEATS, "yplant")
    print(yr, "planted y2_chg5 +0.05, s20 +0.04 ->", {f: round(w, 3) for f, w in zip(FEATS, m.coef_) if w != 0})
