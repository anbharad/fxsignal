"""Final programme: R01b (D&H JFE two-index), R02 (Menkhoff momentum, 25 configs), R06 (AMP currency value).
Implements research/R_final_preregistration.md.

usage: python research/lab/rfinal_run.py <macro_sel_dir> <ppi_dir> <fx_dir> <out_json> [ndraw]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, "research/lab")
import econmom as E  # noqa: E402

MACRO, PPI, FXD, OUT = sys.argv[1:5]
NDRAW = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
rng = np.random.default_rng(20261205)
FOR = E.FOREIGN
C = len(FOR)
DEV = ("2010-01", "2020-12")
PER = {"info_2007_09": ("2007-01", "2009-12"), "dev": DEV, "dev1_2010_13": ("2010-01", "2013-12"),
       "dev2_2014_17": ("2014-01", "2017-12"), "dev3_2018_20": ("2018-01", "2020-12"), "cmp_2021_23": ("2021-01", "2023-12")}

# ------------------------------------------------------------------ data
cat = json.load(open(f"{MACRO}/catalog.json"))


def load(ccy, var):
    p = cat[f"{ccy}:{var}"]["primary"]
    s = pd.read_csv(f"{MACRO}/{p['id']}.csv", parse_dates=["date"]).set_index("date")["value"]
    return s, p["freq"] == "Q"


fx = {}
for p in ["eurusd", "gbpusd", "audusd", "usdjpy", "usdchf"]:
    d = {}
    for side in ["bid", "ask"]:
        x = pd.read_csv(f"{FXD}/{p}-d1-{side}.csv")
        x.index = pd.to_datetime(x["timestamp"], unit="ms")
        d[side] = x["close"]
    df = pd.DataFrame(d).dropna()
    df = df[(df.index.dayofweek < 5) & (df["ask"] >= df["bid"]) & (df.index < "2024-01-01")]
    fx[p] = df

spot, full_spread = E.monthly_fx(fx)
spot = spot[FOR]
months = spot.index
T = len(months)
short = pd.DataFrame({c: E.lagged_monthly(E.to_month_end(*load(c, "short3m")), 0, months) for c in FOR})
us_short = E.lagged_monthly(E.to_month_end(*load("USD", "short3m")), 0, months)
R = E.excess_returns(spot, short, us_short)[FOR]
Rn = R.to_numpy()
pip = {"EUR": 1e-4 / 1.2, "GBP": 1e-4 / 1.4, "AUD": 1e-4 / 0.75, "JPY": 0.01 / 110, "CHF": 1e-4 / 0.95}
half_retail = (full_spread + pd.Series(pip) * 0.2)[FOR]
HALF_INST, FEE = 0.00025, 0.015

# daily spot log returns (USD per foreign), business days
dmid = pd.DataFrame({c: ((fx[p]["bid"] + fx[p]["ask"]) / 2) ** (-1 if inv else 1) for c, (p, inv) in E.PAIR.items()})[FOR]
dret = np.log(dmid).diff().iloc[1:].fillna(0.0)
days = dret.index
# for each day, index of the month-end whose weights apply (previous month-end)
day_m = np.searchsorted(months.to_numpy(), days.to_period("M").to_timestamp("M").to_numpy()) - 1
Dn = dret.to_numpy()


def layers(W):
    W = pd.DataFrame(W, index=months, columns=FOR) if not isinstance(W, pd.DataFrame) else W
    return {"gross": E.pnl(W, R), "inst": E.pnl(W, R, HALF_INST), "retail": E.pnl(W, R, half_retail, FEE)}


def report(s):
    return {k: E.stats(s[a:b]) for k, (a, b) in PER.items()}


def dev_sharpe(s):
    return E.stats(s[DEV[0]:DEV[1]]).get("sharpe", np.nan)


def rank_w3(Z):
    """Z: (..., T, C) signals -> rank weights $1/$1; rows with <2 valid -> NaN."""
    r = rankdata(Z, axis=-1, nan_policy="omit")
    valid = ~np.isnan(Z)
    nval = valid.sum(axis=-1, keepdims=True)
    mean = np.nansum(np.where(valid, r, 0), axis=-1, keepdims=True) / np.maximum(nval, 1)
    dm = np.where(valid, r - mean, 0.0)
    pos = np.clip(dm, 0, None).sum(axis=-1, keepdims=True)
    w = np.where(pos > 0, dm / np.where(pos > 0, pos, 1), 0.0)
    return np.where(nval >= 2, w, np.nan)


def turnover(W, a=DEV[0], b=DEV[1]):
    W = pd.DataFrame(W, index=months, columns=FOR) if not isinstance(W, pd.DataFrame) else W
    return float(W.fillna(0).diff().abs().sum(axis=1)[a:b].mean() * 12), float(W.abs().sum(axis=1)[a:b].mean())


def circ_shift(arr_tc, offsets, valid_from):
    """Circularly shift each currency column of a (..., T, C) array over rows valid_from..T-1."""
    out = arr_tc.copy()
    for j, o in enumerate(offsets):
        seg = arr_tc[..., valid_from:, j]
        out[..., valid_from:, j] = np.roll(seg, o, axis=-1)
    return out


res = {"prereg": "research/R_final_preregistration.md", "ndraw": NDRAW, "strategies": {}, "baselines": {}, "loo": {}}

# ------------------------------------------------------------------ R01b
mgrid = pd.date_range("1990-01-31", "2023-12-31", freq="ME")


def comp_growth(s, quarterly, invert=False):
    m = E.to_month_end(s, quarterly)
    lv = m.reindex(mgrid)
    first, last = m.index.min(), m.index.max()
    lv = lv.ffill()
    lv[(lv.index < first) | (lv.index > last)] = np.nan
    g = np.log(lv).diff()
    return -g if invert else g


def ppi_growth(c):
    if c == "JPY":
        g1 = comp_growth(pd.read_csv(f"{PPI}/JPY_IMF.csv", parse_dates=["date"]).set_index("date")["value"], False)
        g2 = comp_growth(pd.read_csv(f"{PPI}/JPY.csv", parse_dates=["date"]).set_index("date")["value"], False)
        return g1.combine_first(g2)
    q = c == "AUD"
    return comp_growth(pd.read_csv(f"{PPI}/{c}.csv", parse_dates=["date"]).set_index("date")["value"], q)


idx_growth = {"act": {}, "inf": {}}
for c in FOR:
    act = pd.concat([comp_growth(*load(c, "ip")), comp_growth(*load(c, "retail")),
                     comp_growth(*load(c, "unemp"), invert=True)], axis=1)
    inf = pd.concat([comp_growth(*load(c, "cpi")), ppi_growth(c)], axis=1)
    idx_growth["act"][c] = act.mean(axis=1, skipna=True)
    idx_growth["inf"][c] = inf.mean(axis=1, skipna=True)

subkeys, Zlist = [], []
for ind in ("act", "inf"):
    G = pd.DataFrame(idx_growth[ind])[FOR]
    I = G.fillna(0.0).cumsum().where(G.notna().cumsum() > 0)
    I_lag = I.shift(3)
    for h in range(1, 61):
        z = (I_lag - I_lag.shift(h)).reindex(months)
        subkeys.append((ind, h))
        Zlist.append(z.to_numpy())
Z01 = np.stack(Zlist)  # K x T x C
K = len(subkeys)


def aggregate_r01b(W3, idx):
    """W3: K x T x C weights. Inverse EWMA(0.94) vol of daily spot returns; 36-month equal-weight burn-in."""
    W = np.nan_to_num(W3[idx])
    valid_k = ~np.isnan(W3[idx]).all(axis=2)  # K' x T
    ok = day_m >= 0
    Wd = np.zeros((len(idx), len(days), C))
    Wd[:, ok, :] = W[:, day_m[ok], :]
    X = np.einsum("kdc,dc->kd", Wd, Dn)  # K' x days
    var = np.zeros(len(idx))
    vol_m = np.full((len(idx), T), np.nan)
    month_end_day = pd.Series(np.arange(len(days)), index=days).groupby(days.to_period("M")).last()
    me_pos = {p.to_timestamp("M"): i for p, i in month_end_day.items()}
    me_idx = np.array([me_pos.get(m, -1) for m in months])
    started = np.zeros(len(idx), dtype=bool)
    lam = 0.94
    end_marks = {i: t for t, i in enumerate(me_idx) if i >= 0}
    for d in range(len(days)):
        x = X[:, d]
        live = x != 0
        started |= live
        var = np.where(started, lam * var + (1 - lam) * x * x, 0.0)
        if d in end_marks:
            vol_m[:, end_marks[d]] = np.sqrt(var * 252)
    # months of history per sub-strategy
    hist = np.cumsum(valid_k, axis=1)
    A = np.zeros((len(idx), T))
    for t in range(T):
        live = valid_k[:, t]
        if not live.any():
            continue
        mature = live & (hist[:, t] > 36) & (vol_m[:, t] > 0)
        if mature.any():
            a = np.where(mature, 1 / np.where(mature, vol_m[:, t], 1), 0.0)
        else:
            a = live.astype(float)
        A[:, t] = a / a.sum()
    agg = np.einsum("kt,ktc->tc", A, W)
    agg[A.sum(axis=0) == 0] = np.nan
    return agg


W3_01 = rank_w3(Z01)
groups01 = {"R01b_combo": list(range(K)), "R01b_activity": [i for i, k in enumerate(subkeys) if k[0] == "act"],
            "R01b_inflation": [i for i, k in enumerate(subkeys) if k[0] == "inf"]}
W01 = {}
for g, idx in groups01.items():
    Wg = aggregate_r01b(W3_01, idx)
    W01[g] = Wg
    L = layers(Wg)
    to, ge = turnover(Wg)
    res["strategies"][g] = {"turnover_pa": to, "gross_exposure": ge, **{lay: report(s) for lay, s in L.items()}}
    print(f"{g:16} dev SR gross {dev_sharpe(L['gross']):5.2f} inst {dev_sharpe(L['inst']):5.2f} retail {dev_sharpe(L['retail']):5.2f} | to {to:.1f} gross {ge:.2f}", flush=True)

first_valid = int(np.argmax(~np.isnan(Z01).all(axis=(0, 2))))
rb = []
for _ in range(NDRAW):
    off = rng.integers(12, T - first_valid - 12, C)
    Zs = circ_shift(Z01, off, first_valid)
    rb.append(dev_sharpe(layers(aggregate_r01b(rank_w3(Zs), groups01["R01b_combo"]))["retail"]))
res["baselines"]["R01b_combo"] = {"p50": float(np.nanpercentile(rb, 50)), "p95": float(np.nanpercentile(rb, 95))}
loo = {}
for j, c in enumerate(FOR):
    Zl = Z01.copy()
    Zl[:, :, j] = np.nan
    loo[c] = dev_sharpe(layers(aggregate_r01b(rank_w3(Zl), groups01["R01b_combo"]))["retail"])
res["loo"]["R01b_combo"] = loo
print("R01b baseline", res["baselines"]["R01b_combo"], "loo", {k: round(v, 2) for k, v in loo.items()}, flush=True)

# ------------------------------------------------------------------ R06 value
Pc = pd.DataFrame({c: E.lagged_monthly(E.to_month_end(*load(c, "cpi")), 3, months) for c in FOR})
Pus = E.lagged_monthly(E.to_month_end(*load("USD", "cpi")), 3, months)
lS = np.log(spot)
smean = np.log(spot.rolling(13, min_periods=13).mean().shift(54))
infl_diff = (np.log(Pc) - np.log(Pc).shift(60)).sub(np.log(Pus) - np.log(Pus).shift(60), axis=0)
value = -(lS - smean) - infl_diff
Zv = value.to_numpy()
W06 = rank_w3(Zv)
L06 = layers(W06)
to, ge = turnover(W06)
res["strategies"]["R06_value"] = {"turnover_pa": to, "gross_exposure": ge, **{lay: report(s) for lay, s in L06.items()}}
print(f"R06_value        dev SR gross {dev_sharpe(L06['gross']):5.2f} inst {dev_sharpe(L06['inst']):5.2f} retail {dev_sharpe(L06['retail']):5.2f} | to {to:.1f}", flush=True)
fv = int(np.argmax(~np.isnan(Zv).all(axis=1)))
rb = []
for _ in range(NDRAW):
    off = rng.integers(12, T - fv - 12, C)
    rb.append(dev_sharpe(layers(rank_w3(circ_shift(Zv, off, fv)))["retail"]))
res["baselines"]["R06_value"] = {"p50": float(np.nanpercentile(rb, 50)), "p95": float(np.nanpercentile(rb, 95))}
loo = {}
for j, c in enumerate(FOR):
    Zl = Zv.copy()
    Zl[:, j] = np.nan
    loo[c] = dev_sharpe(layers(rank_w3(Zl))["retail"])
res["loo"]["R06_value"] = loo
res["R06_long_share"] = {c: float((pd.DataFrame(W06, index=months, columns=FOR)[c][DEV[0]:DEV[1]] > 0).mean()) for c in FOR}
print("R06 baseline", res["baselines"]["R06_value"], "loo", {k: round(v, 2) for k, v in loo.items()}, flush=True)

# ------------------------------------------------------------------ R02 momentum
logR = np.log1p(np.nan_to_num(Rn))
logR[np.isnan(Rn)] = np.nan


def mom_weights(logret, f, h, drop=None):
    """Top-minus-bottom on cumulative f-month excess return, overlapping h-month holding."""
    cs = pd.DataFrame(logret).rolling(f, min_periods=f).sum().to_numpy().copy()
    if drop is not None:
        cs[:, drop] = np.nan
    M = np.zeros_like(cs)
    nval = (~np.isnan(cs)).sum(axis=1)
    okr = nval >= 2
    hi = np.nanargmax(np.where(np.isnan(cs), -np.inf, cs), axis=1)
    lo = np.nanargmin(np.where(np.isnan(cs), np.inf, cs), axis=1)
    M[np.arange(T), hi] += 1
    M[np.arange(T), lo] -= 1
    M[~okr] = np.nan
    Wm = pd.DataFrame(M).rolling(h, min_periods=h).mean().to_numpy()
    return Wm


FH = [1, 3, 6, 9, 12]
r02_ret = {}
for f in FH:
    for h in FH:
        name = f"R02_f{f}_h{h}"
        Wm = mom_weights(logR, f, h)
        L = layers(Wm)
        r02_ret[name] = L
        to, ge = turnover(Wm)
        res["strategies"][name] = {"turnover_pa": to, "gross_exposure": ge, **{lay: report(s) for lay, s in L.items()}}
        nd = max(200, NDRAW // 5)
        rb = []
        for _ in range(nd):
            off = rng.integers(12, T - 13, C)
            rb.append(dev_sharpe(layers(mom_weights(circ_shift(logR, off, 1), f, h))["retail"]))
        res["baselines"][name] = {"p50": float(np.nanpercentile(rb, 50)), "p95": float(np.nanpercentile(rb, 95)), "draws": nd}
        res["loo"][name] = {c: dev_sharpe(layers(mom_weights(logR, f, h, drop=j))["retail"]) for j, c in enumerate(FOR)}
        print(f"{name:16} dev SR gross {dev_sharpe(L['gross']):5.2f} inst {dev_sharpe(L['inst']):5.2f} retail {dev_sharpe(L['retail']):5.2f} | to {to:.1f} | p95 {res['baselines'][name]['p95']:.2f}", flush=True)

# ------------------------------------------------------------------ stress (primaries)
res["stress"] = {}
for name, W in (("R01b_combo", W01["R01b_combo"]), ("R06_value", W06)):
    Wd = pd.DataFrame(W, index=months, columns=FOR)
    res["stress"][name] = {
        "fee_1.0": dev_sharpe(E.pnl(Wd, R, half_retail, 0.010)), "fee_2.0": dev_sharpe(E.pnl(Wd, R, half_retail, 0.020)),
        "spread_x2": dev_sharpe(E.pnl(Wd, R, half_retail * 2, FEE)), "spot_only_gross": dev_sharpe(E.pnl(Wd, spot.pct_change())),
    }

# ------------------------------------------------------------------ Holm over 27 + verdicts
fam = {"R01b_combo": layers(W01["R01b_combo"])["retail"], "R06_value": L06["retail"]}
fam.update({k: v["retail"] for k, v in r02_ret.items()})
praw = {k: E.block_boot_p(v[DEV[0]:DEV[1]], n=3000) for k, v in fam.items()}
order = sorted(praw, key=praw.get)
m = len(order)
padj, run = {}, 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, praw[k] * (m - i)))
    padj[k] = run
res["holm"] = {"family_size": m, "raw": praw, "adjusted": padj}

verdicts = {}
for k in fam:
    d = res["strategies"][k]["retail"]
    subs = [d[p].get("ann", -1) > 0 for p in ("dev1_2010_13", "dev2_2014_17", "dev3_2018_20")]
    crit = {
        "1_sharpe_ge_0.40": bool(d["dev"]["sharpe"] >= 0.40),
        "2_pos_2_of_3": bool(sum(subs) >= 2),
        "3_above_random_p95": bool(d["dev"]["sharpe"] > res["baselines"][k]["p95"]),
        "4_loo_never_negative": bool(all((v if v == v else -1) >= 0 for v in res["loo"][k].values())),
        "5_maxdd_le_3x_vol": bool(d["dev"]["dd_over_vol"] <= 3),
        "6_holm_p_lt_0.05": bool(padj[k] < 0.05),
    }
    verdicts[k] = {"criteria": crit, "n_pass": int(sum(crit.values())), "pass": bool(all(crit.values()))}
res["verdict"] = verdicts
res["any_pass"] = any(v["pass"] for v in verdicts.values())
json.dump(res, open(OUT, "w"), indent=1, default=float)
pd.DataFrame({k: v for k, v in fam.items()}).to_csv(OUT.replace(".json", "_monthly_retail.csv"))
print("ANY PASS:", res["any_pass"])
for k, v in verdicts.items():
    print(f"{k:16} pass={v['pass']} n={v['n_pass']}/6 SR={res['strategies'][k]['retail']['dev']['sharpe']:.2f} holm={padj[k]:.3f}")
