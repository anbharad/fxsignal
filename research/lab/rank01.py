"""RANK01: how reliable is a 'currency strength ranking' for the next 1h / 4h / 24h? (direction gauge, no trading)
Metrics per forecast time: pairwise order accuracy over the 15 currency pairs (chance 50%), Spearman rank corr,
predicted #1 is actual #1 (chance 16.7%), predicted #1 finishes in top 2 (chance 33%). Walk-forward 2015-2026.
usage: python rank01.py <fx_h1_dir> OUT"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402
H1, OUT = sys.argv[1], sys.argv[2]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
lines = []
def log(s=""):
    print(s, flush=True); lines.append(s)
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2013-01-01")]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
T = len(SI)
loc = SI.index.tz_convert("Europe/Berlin")
HOUR, WDAY, YEAR = np.asarray(loc.hour), np.asarray(loc.dayofweek), np.asarray(SI.index.year)
clean = {f"m{k}": SI - SI.shift(k) for k in (1, 2, 4, 8, 24, 120)}
PAIRS = list(combinations(range(6), 2))

def metrics(P, A, sel):
    ok = sel & ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    p, a = P[ok], A[ok]
    pw = np.mean([np.mean(np.sign(p[:, i] - p[:, j]) == np.sign(a[:, i] - a[:, j])) for i, j in PAIRS])
    rp, ra = np.apply_along_axis(rankdata, 1, p), np.apply_along_axis(rankdata, 1, a)
    sp = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(rp[::7], ra[::7])])
    i = np.arange(len(p)); top = p.argmax(1)
    ar = ra[i, top]
    pw_y = pd.Series([np.mean(np.sign(p[k, [x for x, _ in PAIRS]] - p[k, [y for _, y in PAIRS]]) ==
                              np.sign(a[k, [x for x, _ in PAIRS]] - a[k, [y for _, y in PAIRS]])) for k in range(0, len(p), 5)],
                     index=YEAR[ok][::5]).groupby(level=0).mean()
    return pw, sp, np.mean(ar == 6), np.mean(ar >= 5), (pw_y > 0.5).sum(), len(pw_y)

for H in (1, 4, 24):
    Y = SI.shift(-H) - SI
    rows = []
    for k, c in enumerate(CCY):
        d = pd.DataFrame({n: v[c].to_numpy() for n, v in clean.items()})
        d["hour"], d["wday"], d["year"], d["t"], d["ci"], d["y"] = HOUR, WDAY, YEAR, np.arange(T), k, Y[c].to_numpy()
        rows.append(d)
    DA = pd.concat(rows, ignore_index=True)
    D = DA.dropna(subset=["y"])
    FE = list(clean) + ["hour", "wday"]
    P = np.full((T, 6), np.nan)
    for yr in range(2015, 2027):
        tr = D[(D.year < yr) & (D.t < SI.index.searchsorted(pd.Timestamp(f"{yr}-01-01", tz="UTC")) - H)]
        te = D[D.year == yr]
        m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[FE], tr.y.clip(-50 * np.sqrt(H), 50 * np.sqrt(H)))
        P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[FE])
    A = Y.to_numpy()
    sel = (YEAR >= 2015)
    persist = (SI - SI.shift(H)).to_numpy()
    log(f"\nNext {H}h ranking (2015-2026, {sel.sum()} forecast times)")
    for lab, PP in [("model (moves + time of day)", P), ("'what's strong now continues'", persist),
                    ("'what's strong now reverses'", -persist)]:
        pw, sp, t1, t2, yp, yn = metrics(PP, A, sel)
        log(f"  {lab:32} pairs in right order {pw:.1%} (chance 50%) | rank corr {sp:+.3f} | #1 right {t1:.1%} "
            f"(chance 16.7%) | #1 in top-2 {t2:.1%} (33%) | years >50%: {yp}/{yn}")
    if H == 4:
        lastf = DA[DA.t == T - 1].sort_values("ci")
        P4 = m.predict(lastf[FE])
# latest readout
last = SI.index[-1]
log(f"\nLatest data bar: {last.tz_convert('Europe/Berlin'):%Y-%m-%d %H:%M} Berlin")
for H, lab in [(4, "last 4h"), (24, "last 24h")]:
    mv = (SI.iloc[-1] - SI.iloc[-1 - H]).sort_values(ascending=False)
    log(f"  NOW, strength over {lab}: " + " > ".join(f"{c} ({v:+.0f})" for c, v in mv.items()))
p = pd.Series(P4, index=CCY).sort_values(ascending=False)
log("  MODEL guess next 4h: " + " > ".join(f"{c} ({v:+.1f})" for c, v in p.items()))
Path(OUT).write_text("\n".join(lines))
