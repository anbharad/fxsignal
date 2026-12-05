"""v10-R prediction evaluation (research/v10R_preregistration.md).
usage: python research/lab/v10r_eval.py <factors.parquet> <m5_dir> <d1_fx_dir> <out_json>"""
import glob
import json
import sys

import numpy as np
import pandas as pd

FAC, M5, D1, OUT = sys.argv[1:5]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
PAIR = {"EUR": ("EURUSD", False), "GBP": ("GBPUSD", False), "AUD": ("AUDUSD", False), "JPY": ("USDJPY", True), "CHF": ("USDCHF", True)}
DEV = ("2013-11-01", "2020-12-31")
SUBS = {"s1_2013_15": ("2013-11-01", "2015-12-31"), "s2_2016_18": ("2016-01-01", "2018-12-31"), "s3_2019_20": ("2019-01-01", "2020-12-31")}
CMP = ("2021-01-01", "2023-12-31")
rng = np.random.default_rng(10)

fac = pd.read_parquet(FAC)
days = pd.DatetimeIndex(sorted(fac.date.unique()))

# ---------------- currency value in USD (log), at 07:00 and 11:00 UTC from M5 mid
def m5_at(pair):
    fs = sorted(glob.glob(f"{M5}/{pair}_M5_*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["bid_close", "ask_close"]) for f in fs])
    mid = ((d["bid_close"] + d["ask_close"]) / 2)
    mid.index = mid.index.tz_convert("UTC").tz_localize(None)
    mid = mid[~mid.index.duplicated()].sort_index()
    out = {}
    for hh in ("07:00", "11:00"):
        # last close at or before hh (bar open time hh-5min closes at hh)
        t = pd.DatetimeIndex([pd.Timestamp(f"{x.date()} {hh}") for x in days]) - pd.Timedelta(minutes=5)
        out[hh] = mid.reindex(mid.index.union(t)).ffill().reindex(t).to_numpy()
    return out


lv07, lv11 = {"USD": np.zeros(len(days))}, {"USD": np.zeros(len(days))}
for c, (p, inv) in PAIR.items():
    x = m5_at(p)
    s = -1 if inv else 1
    lv07[c], lv11[c] = s * np.log(x["07:00"]), s * np.log(x["11:00"])
L07 = pd.DataFrame(lv07, index=days)[CCY]
L11 = pd.DataFrame(lv11, index=days)[CCY]
fwd = {"4h": L11 - L07, "1d": L07.shift(-1) - L07, "5d": L07.shift(-5) - L07, "20d": L07.shift(-20) - L07}

# ---------------- price strength from d1 closes (close of d-1)
d1 = {}
for c, (p, inv) in PAIR.items():
    b = pd.read_csv(f"{D1}/{p.lower()}-d1-bid.csv")
    a = pd.read_csv(f"{D1}/{p.lower()}-d1-ask.csv")
    mid = (b.set_index("timestamp")["close"] + a.set_index("timestamp")["close"]) / 2
    mid.index = pd.to_datetime(mid.index, unit="ms")
    mid = mid[mid.index.dayofweek < 5]
    d1[c] = (-1 if inv else 1) * np.log(mid)
D = pd.DataFrame(d1)
D["USD"] = 0.0
D = D[CCY].dropna()
# value at close of d-1 = last d1 candle dated < d
pos = np.searchsorted(D.index.to_numpy(), days.to_numpy()) - 1
Dd = pd.DataFrame(D.to_numpy()[pos], index=days, columns=CCY)
price_block = 0
for k, w in ((1, 0.15), (5, 0.35), (20, 0.50)):
    Dk = pd.DataFrame(D.to_numpy()[pos - k], index=days, columns=CCY)
    rs = Dd - Dk
    rs = rs.sub(rs.mean(axis=1), axis=0)
    sig = np.sqrt((rs ** 2).mean(axis=1).rolling(252, min_periods=120).mean())  # pooled cross-sectional RMS, trailing
    s = rs.div(sig, axis=0).clip(-2, 2)
    price_block = price_block + w * s
PRICE = price_block

# ---------------- model scores
F = {f: fac.pivot(index="date", columns="ccy", values=f)[CCY].astype(float) for f in ("CB", "2Y", "INF", "RSK", "POS")}
F["PRICE"] = PRICE
MODELS = {
    "M01_original": {"CB": .25, "2Y": .25, "INF": .15, "RSK": .10, "POS": .10},
    "M02_hybrid":   {"CB": .10, "2Y": .15, "INF": .10, "PRICE": .35, "RSK": .05, "POS": .10},
    "M03_price":    {"PRICE": 1.0},
    "M04_equal":    {k: 1 / 7 for k in ("CB", "2Y", "INF", "PRICE", "RSK", "POS")},
}
S = {}
for m, w in MODELS.items():
    tot = sum(w.values())  # GRO removed -> renormalise
    S[m] = sum(F[k] * (v / tot) for k, v in w.items())
common = np.ones((len(days), 6), dtype=bool)
for m in S:
    common &= S[m].notna().to_numpy()
blocked = fac.pivot(index="date", columns="ccy", values="blocked")[CCY].astype(bool).to_numpy()
common &= ~blocked
for m in S:
    S[m] = S[m].where(common)


def spearman_rows(a, b):
    """Row-wise Spearman between two (T x C) frames; NaN where < 3 valid pairs."""
    A, B = a.to_numpy(), b.to_numpy()
    out = np.full(len(A), np.nan)
    for i in range(len(A)):
        ok = ~np.isnan(A[i]) & ~np.isnan(B[i])
        if ok.sum() >= 3:
            ra = pd.Series(A[i, ok]).rank().to_numpy()
            rb = pd.Series(B[i, ok]).rank().to_numpy()
            if ra.std() > 0 and rb.std() > 0:
                out[i] = np.corrcoef(ra, rb)[0, 1]
    return pd.Series(out, index=a.index)


def boot_p(x, block, n=4000, two=False):
    """One-sided p for mean > 0 (centred block bootstrap)."""
    x = x.dropna().to_numpy()
    T = len(x)
    m0 = x.mean()
    xc = x - m0
    nb = int(np.ceil(T / block))
    cnt = 0
    for _ in range(n):
        idx = (rng.integers(0, T - block + 1, nb)[:, None] + np.arange(block)).ravel()[:T]
        if xc[idx].mean() >= m0:
            cnt += 1
    return (cnt + 1) / (n + 1)


BLOCK = {"4h": 10, "1d": 10, "5d": 20, "20d": 40}
res = {"prereg": "research/v10R_preregistration.md", "coverage": {}, "ic": {}, "spread": {}, "by_ccy": {}, "by_regime": {}}
res["coverage"] = {"days": int(len(days)), "obs_common": int(common.sum()), "share_common": float(common.mean()),
                   "blocked_share": float(blocked.mean())}
IC = {}
for m in S:
    IC[m] = {}
    res["ic"][m] = {}
    for h, R in fwd.items():
        ic = spearman_rows(S[m], R.where(common))
        IC[m][h] = ic
        dev = ic[DEV[0]:DEV[1]]
        res["ic"][m][h] = {
            "dev_mean": float(dev.mean()), "dev_t_naive": float(dev.mean() / dev.std() * np.sqrt(dev.count())),
            "dev_p": boot_p(dev, BLOCK[h]) if h == "5d" else None,
            "subs": {k: float(ic[a:b].mean()) for k, (a, b) in SUBS.items()},
            "cmp_mean": float(ic[CMP[0]:CMP[1]].mean()), "hit_share_pos": float((dev > 0).mean()),
        }
    print(f"{m:13} IC 4h {res['ic'][m]['4h']['dev_mean']:+.3f} 1d {res['ic'][m]['1d']['dev_mean']:+.3f} "
          f"5d {res['ic'][m]['5d']['dev_mean']:+.3f} (p {res['ic'][m]['5d']['dev_p']:.3f}) 20d {res['ic'][m]['20d']['dev_mean']:+.3f} | "
          f"subs {[round(v, 3) for v in res['ic'][m]['5d']['subs'].values()]} | cmp {res['ic'][m]['5d']['cmp_mean']:+.3f}", flush=True)

# incremental tests (paired difference of daily IC, 5d)
for name, (a, b) in {"H5_M02_minus_M01": ("M02_hybrid", "M01_original"), "H6_M02_minus_M03": ("M02_hybrid", "M03_price")}.items():
    dif = (IC[a]["5d"] - IC[b]["5d"])[DEV[0]:DEV[1]]
    res["ic"][name] = {"dev_mean": float(dif.mean()), "dev_p": boot_p(dif, 20)}
    print(name, round(dif.mean(), 4), "p", round(res["ic"][name]["dev_p"], 3))

# Holm over 6
praw = {f"H_{m}": res["ic"][m]["5d"]["dev_p"] for m in S}
praw["H5"] = res["ic"]["H5_M02_minus_M01"]["dev_p"]
praw["H6"] = res["ic"]["H6_M02_minus_M03"]["dev_p"]
order = sorted(praw, key=praw.get)
padj, run = {}, 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, praw[k] * (len(order) - i)))
    padj[k] = run
res["holm"] = {"raw": praw, "adjusted": padj}

# ---------------- strongest-minus-weakest, non-overlapping 5-day rebalance (USD legs)
half_sp = {"EUR": 0.5 * 0.00017, "GBP": 0.5 * 0.00024, "AUD": 0.5 * 0.0004, "JPY": 0.5 * 0.00022, "CHF": 0.5 * 0.00034}
try:
    hr = json.load(open("reports/r01/r01_result.json"))["half_spread_retail"]
    half_sp = {k: float(v) for k, v in hr.items()}
except Exception:  # noqa: BLE001
    pass
reb = days[::5]
for m in S:
    rows = []
    prev = {c: 0.0 for c in CCY if c != "USD"}
    for i, d in enumerate(reb[:-1]):
        sc = S[m].loc[d].dropna()
        r5 = fwd["5d"].loc[d]
        if len(sc) < 2 or r5.isna().any():
            continue
        top, bot = sc.idxmax(), sc.idxmin()
        w = {c: 0.0 for c in prev}
        if top != "USD":
            w[top] += 1.0
        if bot != "USD":
            w[bot] -= 1.0
        gross = float(r5[top] - r5[bot])
        traded = sum(abs(w[c] - prev[c]) for c in w)
        cost_ret = sum(abs(w[c] - prev[c]) * half_sp[c] for c in w)
        expo = sum(abs(v) for v in w.values())
        rows.append({"date": d, "pair": f"{top}-{bot}", "gross": gross, "inst": gross - traded * 0.00025,
                     "retail": gross - cost_ret - expo * 0.015 * 5 / 252})
        prev = w
    df = pd.DataFrame(rows).set_index("date")
    out = {}
    for lay in ("gross", "inst", "retail"):
        for per, (a, b) in (("dev", DEV), ("cmp", CMP)):
            x = df[lay][a:b]
            ann = x.mean() * 252 / 5
            vol = x.std() * np.sqrt(252 / 5)
            out[f"{lay}_{per}"] = {"ann": float(ann), "sharpe": float(ann / vol) if vol > 0 else None, "n": int(len(x))}
    out["hit_dev"] = float((df["gross"][DEV[0]:DEV[1]] > 0).mean())
    out["top_pairs_dev"] = df[DEV[0]:DEV[1]]["pair"].value_counts().head(5).to_dict()
    res["spread"][m] = out
    print(f"{m:13} S-W 5d: gross SR {out['gross_dev']['sharpe']:+.2f} ann {out['gross_dev']['ann']*100:+.1f}% | retail SR {out['retail_dev']['sharpe']:+.2f} "
          f"ann {out['retail_dev']['ann']*100:+.1f}% | hit {out['hit_dev']:.2f} | cmp gross SR {out['gross_cmp']['sharpe']:+.2f}", flush=True)

# ---------------- diagnostics: per currency time-series corr (score vs 5d fwd), by regime
reg = fac.pivot(index="date", columns="ccy", values="regime")["USD"]
for m in S:
    res["by_ccy"][m] = {c: float(S[m][c][DEV[0]:DEV[1]].corr(fwd["5d"][c][DEV[0]:DEV[1]])) for c in CCY if c != "USD"}
    res["by_regime"][m] = {str(k): float(IC[m]["5d"][DEV[0]:DEV[1]][reg[DEV[0]:DEV[1]] == k].mean())
                           for k in reg.dropna().unique()}

# ---------------- verdicts
ver = {}
for m in S:
    subs_pos = sum(v > 0 for v in res["ic"][m]["5d"]["subs"].values())
    crit = {"1_holm_p_lt_0.05": bool(padj[f"H_{m}"] < 0.05), "2_pos_2_of_3_subs": bool(subs_pos >= 2),
            "3_retail_spread_pos": bool(res["spread"][m]["retail_dev"]["ann"] > 0)}
    ver[m] = {"criteria": crit, "predictive_value": bool(all(crit.values()))}
ver["new_weightage_adds_value"] = bool(ver["M02_hybrid"]["predictive_value"] and padj["H5"] < 0.05)
res["verdict"] = ver
json.dump(res, open(OUT, "w"), indent=1, default=float)
pd.concat({m: S[m].stack() for m in S}, axis=1).to_parquet(OUT.replace(".json", "_scores.parquet"))
print(json.dumps({"holm": res["holm"]["adjusted"], "verdict": ver}, indent=1))
