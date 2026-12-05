"""Run R01 (D&H economic momentum) and R04-F (De Zwart fundamental) per R01_preregistration.md.

usage: python research/lab/r01_run.py <macro_dir> <fx_dir> <out_json>
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research/lab")
import econmom as E  # noqa: E402

MACRO, FXD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NDRAW = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
cat = json.load(open(f"{MACRO}/catalog.json"))
ECON = ["USD"] + E.FOREIGN
NEED = ["short3m", "rate10y", "cpi", "ip", "retail", "unemp", "exports", "imports", "gdp"]


def load(ccy, var):
    p = cat[f"{ccy}:{var}"]["primary"]
    if not p:
        raise SystemExit(f"missing {ccy}:{var}")
    df = pd.read_csv(f"{MACRO}/{p['id']}.csv", parse_dates=["date"]).set_index("date")["value"]
    return df, p["freq"] == "Q"


raw = {(c, v): load(c, v) for c in ECON for v in NEED}
used = {f"{c}:{v}": cat[f"{c}:{v}"]["primary"]["id"] for c in ECON for v in NEED}

fx = {}
for p in ["eurusd", "gbpusd", "audusd", "usdjpy", "usdchf"]:
    d = {}
    for side in ["bid", "ask"]:
        x = pd.read_csv(f"{FXD}/{p}-d1-{side}.csv")
        x.index = pd.to_datetime(x["timestamp"], unit="ms")
        d[side] = x["close"]
    df = pd.DataFrame(d).dropna()
    df = df[(df.index.dayofweek < 5) & (df["ask"] >= df["bid"])]
    fx[p] = df[df.index < "2024-01-01"]

spot, full_spread = E.monthly_fx(fx)
months = spot.index
panel = E.build_panel(raw, months)
us_short = E.lagged_monthly(E.to_month_end(*raw[("USD", "short3m")]), 0, months)
R = E.excess_returns(spot, panel["short"], us_short)

# retail half-spread per unit traded: half of (2x median spread) + 0.2 pip slippage (in return units)
pip = {"EUR": 1e-4 / 1.2, "GBP": 1e-4 / 1.4, "AUD": 1e-4 / 0.75, "JPY": 0.01 / 110, "CHF": 1e-4 / 0.95}
half_retail = full_spread + pd.Series(pip) * 0.2
HALF_INST = 0.00025
FEE = 0.015

sig = E.signals(panel)
keys = list(sig.keys())
weights = {k: E.rank_weights(sig[k]) for k in keys}
W3 = np.stack([weights[k].reindex(months).to_numpy() for k in keys])  # K x T x C
Rn = R.reindex(months).to_numpy()


def roll_std(x, win=36, minp=24):
    """Rolling std over axis 0 (T x ...), NaN-aware via pandas for correctness."""
    shp = x.shape
    df = pd.DataFrame(x.reshape(shp[0], -1))
    return df.rolling(win, min_periods=minp).std().to_numpy().reshape(shp)


def aggregate_np(W3s, idx):
    """W3s: K x T x C weights. idx: list of sub-strategy indices. Returns T x C final weights (5% vol)."""
    W = W3s[idx]
    sub = np.nansum(W[:, :-1, :] * Rn[None, 1:, :], axis=2)  # K x T-1, return at t+1
    valid = (~np.isnan(W[:, :-1, :])).sum(axis=2) >= 2
    sub = np.where(valid & ~np.isnan(Rn[None, 1:, :]).any(axis=2), sub, np.nan)
    sub = np.concatenate([np.full((len(idx), 1), np.nan), sub], axis=1)  # aligned at t (realised at t)
    vol = roll_std(sub.T).T  # K x T, known at t
    inv = np.where(vol > 0, 1 / vol, np.nan)
    a = inv / np.nansum(inv, axis=0, keepdims=True)
    agg = np.nansum(np.nan_to_num(W) * np.nan_to_num(a)[:, :, None], axis=0)  # T x C
    agg[np.isnan(a).all(axis=0)] = np.nan
    rawr = np.full(len(months), np.nan)
    rawr[1:] = np.nansum(agg[:-1] * Rn[1:], axis=1)
    rawr[1:][np.isnan(agg[:-1]).all(axis=1)] = np.nan
    rv = pd.Series(rawr).rolling(36, min_periods=24).std().to_numpy() * np.sqrt(12)
    return agg * (0.05 / rv)[:, None]


def layers(W):
    Wd = pd.DataFrame(W, index=months, columns=E.FOREIGN)
    return {"gross": E.pnl(Wd, R), "inst": E.pnl(Wd, R, HALF_INST), "retail": E.pnl(Wd, R, half_retail, FEE)}, Wd


PER = {"info_2007_09": ("2007-01", "2009-12"), "dev": ("2010-01", "2020-12"), "dev1_2010_13": ("2010-01", "2013-12"),
       "dev2_2014_17": ("2014-01", "2017-12"), "dev3_2018_20": ("2018-01", "2020-12"), "cmp_2021_23": ("2021-01", "2023-12")}


def report(series):
    return {name: E.stats(series[a:b]) for name, (a, b) in PER.items()}


def turnover(Wd, a="2010-01", b="2020-12"):
    return float(Wd.fillna(0).diff().abs().sum(axis=1)[a:b].mean() * 12), float(Wd.abs().sum(axis=1)[a:b].mean())


res = {"series_used": used, "half_spread_retail": half_retail.to_dict(), "strategies": {}}
groups = {
    "combo": list(range(len(keys))),
    "short_1_12": [i for i, k in enumerate(keys) if k[2] <= 12],
    "medium_13_36": [i for i, k in enumerate(keys) if 13 <= k[2] <= 36],
    "long_37_60": [i for i, k in enumerate(keys) if k[2] >= 37],
    "changes_only": [i for i, k in enumerate(keys) if k[1] == "chg"],
    "trends_only": [i for i, k in enumerate(keys) if k[1] == "tt"],
    "combo_ex_rates": [i for i, k in enumerate(keys) if k[0] not in E.RATE_VARS],
}
for v in E.VARS:
    groups[f"var_{v}"] = [i for i, k in enumerate(keys) if k[0] == v]

W_combo = None
for g, idx in groups.items():
    W = aggregate_np(W3, idx)
    L, Wd = layers(W)
    if g == "combo":
        W_combo, L_combo = Wd, L
    to, gross_exp = turnover(Wd)
    res["strategies"][g] = {"turnover_pa": to, "gross_exposure": gross_exp, **{lay: report(s) for lay, s in L.items()}}
    d = res["strategies"][g]
    print(f"{g:16} SR dev gross {d['gross']['dev'].get('sharpe', np.nan):5.2f} inst {d['inst']['dev'].get('sharpe', np.nan):5.2f} "
          f"retail {d['retail']['dev'].get('sharpe', np.nan):5.2f} | to {to:4.1f}/yr gross {gross_exp:4.2f}", flush=True)

# carry benchmark (forward premium rank, 5% vol scaled via same machinery with a single sub-strategy)
fp = (panel["short"].sub(us_short, axis=0))
Wc = E.rank_weights(fp).reindex(months).to_numpy()[None]
Lc, Wcd = layers(aggregate_np(Wc, [0]))
res["strategies"]["carry_benchmark"] = {lay: report(s) for lay, s in Lc.items()}

# ---- R01 robustness: random-rank baseline (dev, retail and inst)
rng = np.random.default_rng(2026)
T = len(months)
rand = {"retail": [], "inst": []}
for draw in range(NDRAW):
    perm = np.array([rng.permutation(5) for _ in range(T)])  # T x C
    W3p = np.take_along_axis(W3, perm[None, :, :], axis=2)
    L, _ = layers(aggregate_np(W3p, groups["combo"]))
    for lay in rand:
        rand[lay].append(E.stats(L[lay]["2010-01":"2020-12"]).get("sharpe", np.nan))
res["R01_random_rank"] = {lay: {"p50": float(np.nanpercentile(v, 50)), "p95": float(np.nanpercentile(v, 95)),
                                "share_ge_actual": float(np.mean(np.array(v) >= res["strategies"]["combo"][lay]["dev"]["sharpe"]))}
                          for lay, v in rand.items()}

# ---- leave-one-currency-out (R01 combo): drop currency c -> its weights NaN, rerank the other 4
loo = {}
for c in E.FOREIGN:
    keep = [x for x in E.FOREIGN if x != c]
    W3l = np.stack([E.rank_weights(sig[k][keep]).reindex(columns=E.FOREIGN).reindex(months).to_numpy() for k in keys])
    L, _ = layers(aggregate_np(W3l, groups["combo"]))
    loo[c] = {lay: E.stats(L[lay]["2010-01":"2020-12"]).get("sharpe") for lay in ("gross", "inst", "retail")}
res["R01_leave_one_out"] = loo

# ---- R04-F De Zwart (reported first)
raw_us = {v: raw[("USD", v)] for v in NEED}
dz, dz_rid, dz_gdp = E.dezwart_signals(raw, raw_us, months, parts=True)
# daily spot vol (USD per foreign), 52 weeks, at month-end
dvol = {}
for c, (p_, inv) in E.PAIR.items():
    mid = (fx[p_]["bid"] + fx[p_]["ask"]) / 2
    r = np.log(1 / mid if inv else mid).diff()
    v = r.rolling(252, min_periods=200).std() * np.sqrt(252)
    v = v.groupby(v.index.to_period("M")).last()
    v.index = v.index.to_timestamp("M")
    dvol[c] = v
dvol = pd.DataFrame(dvol).reindex(months)[E.FOREIGN]


def dz_layers(W, fee=FEE, hs=None):
    hs = half_retail if hs is None else hs
    return {"gross": E.pnl(W, R), "inst": E.pnl(W, R, HALF_INST), "retail": E.pnl(W, R, hs, fee)}


Wdz = dz / 5
iv = (1 / dvol).where(dz.notna() & (dz != 0))
Wdz_vol = (dz * iv).div(iv.sum(axis=1), axis=0)
Ldz = dz_layers(Wdz)
res["strategies"]["R04F_equal"] = {"turnover_pa": turnover(Wdz)[0], "gross_exposure": turnover(Wdz)[1],
                                   **{lay: report(s_) for lay, s_ in Ldz.items()}}
res["strategies"]["R04F_volw"] = {"turnover_pa": turnover(Wdz_vol)[0], **{lay: report(s_) for lay, s_ in dz_layers(Wdz_vol).items()}}
res["strategies"]["R04F_rid_only"] = {lay: report(s_) for lay, s_ in dz_layers(dz_rid / 5).items()}
res["strategies"]["R04F_gdp_only"] = {lay: report(s_) for lay, s_ in dz_layers(dz_gdp / 5).items()}
res["R04F_long_share"] = {c: float((dz[c]["2010-01":"2020-12"] > 0).mean()) for c in E.FOREIGN}
res["R04F_short_share"] = {c: float((dz[c]["2010-01":"2020-12"] < 0).mean()) for c in E.FOREIGN}
for g in ("R04F_equal", "R04F_volw", "R04F_rid_only", "R04F_gdp_only"):
    d = res["strategies"][g]
    print(f"{g:16} SR dev gross {d['gross']['dev'].get('sharpe', np.nan):5.2f} inst {d['inst']['dev'].get('sharpe', np.nan):5.2f} "
          f"retail {d['retail']['dev'].get('sharpe', np.nan):5.2f}", flush=True)
# random baseline: independent circular shift per currency (>= 12 months)
rand_dz = []
valid_rows = dz.notna().all(axis=1)
dzv = dz[valid_rows]
for draw in range(NDRAW):
    sh = pd.DataFrame({c: np.roll(dzv[c].to_numpy(), rng.integers(12, len(dzv) - 12)) for c in E.FOREIGN}, index=dzv.index)
    Wr = sh.reindex(months) / 5
    rand_dz.append(E.stats(E.pnl(Wr, R, half_retail, FEE)["2010-01":"2020-12"]).get("sharpe", np.nan))
res["R04F_random_shift"] = {"p50": float(np.nanpercentile(rand_dz, 50)), "p95": float(np.nanpercentile(rand_dz, 95))}
loo2 = {}
for c in E.FOREIGN:
    Wl = Wdz.copy()
    Wl[c] = 0.0
    loo2[c] = E.stats(E.pnl(Wl * 5 / 4, R, half_retail, FEE)["2010-01":"2020-12"]).get("sharpe")
res["R04F_leave_one_out_retail"] = loo2

# ---- stress + spot-only sensitivity (both primaries, dev)
R_spot = spot.pct_change()
stress = {}
for name, W in (("R04F_equal", Wdz), ("R01_combo", W_combo)):
    stress[name] = {
        "fee_1.0": E.stats(E.pnl(W, R, half_retail, 0.010)["2010-01":"2020-12"]).get("sharpe"),
        "fee_2.0": E.stats(E.pnl(W, R, half_retail, 0.020)["2010-01":"2020-12"]).get("sharpe"),
        "spread_x2": E.stats(E.pnl(W, R, half_retail * 2, FEE)["2010-01":"2020-12"]).get("sharpe"),
        "spot_only_gross": E.stats(E.pnl(W, R_spot)["2010-01":"2020-12"]).get("sharpe"),
        "abs_maxdd_retail": E.stats(E.pnl(W, R, half_retail, FEE)["2010-01":"2020-12"]).get("maxdd"),
    }
res["stress"] = stress

# ---- Holm over {R01 combo, R04-F} retail dev
pr01 = E.block_boot_p(L_combo["retail"]["2010-01":"2020-12"])
pr02 = E.block_boot_p(Ldz["retail"]["2010-01":"2020-12"])  # R04-F
ps = sorted([("R01", pr01), ("R04F", pr02)], key=lambda x: x[1])
holm = {ps[0][0]: min(1, ps[0][1] * 2), ps[1][0]: min(1, max(ps[0][1] * 2, ps[1][1]))}
res["holm"] = {"raw": {"R01": pr01, "R04F": pr02}, "adjusted": holm}


def verdict(name, st, rnd_p95, loo_vals, p_adj):
    d = st["retail"]
    subs = [d[k].get("ann", -1) > 0 for k in ("dev1_2010_13", "dev2_2014_17", "dev3_2018_20")]
    crit = {
        "1_sharpe_ge_0.40": d["dev"]["sharpe"] >= 0.40,
        "2_pos_2_of_3_subperiods": sum(subs) >= 2,
        "3_above_random_p95": d["dev"]["sharpe"] > rnd_p95,
        "4_loo_never_negative": all((x or -1) >= 0 for x in loo_vals),
        "5_maxdd_le_3x_vol": d["dev"]["dd_over_vol"] <= 3,
        "6_holm_p_lt_0.05": p_adj < 0.05,
    }
    crit = {k: bool(v) for k, v in crit.items()}
    return {"criteria": crit, "pass": bool(all(crit.values()))}


res["verdict"] = {
    "R01_combo": verdict("R01", res["strategies"]["combo"], res["R01_random_rank"]["retail"]["p95"],
                         [v["retail"] for v in loo.values()], holm["R01"]),
    "R04F_equal": verdict("R04F", res["strategies"]["R04F_equal"], res["R04F_random_shift"]["p95"],
                          list(loo2.values()), holm["R04F"]),
}
pd.DataFrame({"R01_retail": L_combo["retail"], "R01_inst": L_combo["inst"], "R01_gross": L_combo["gross"],
              "R04F_retail": Ldz["retail"], "R04F_inst": Ldz["inst"], "R04F_gross": Ldz["gross"],
              "carry_inst": Lc["inst"]}).to_csv(OUT.replace(".json", "_monthly.csv"))
W_combo.to_csv(OUT.replace(".json", "_weights_R01.csv"))
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k in ("R01_random_rank", "R04F_random_shift", "holm", "verdict",
                                                          "R01_leave_one_out", "R04F_leave_one_out_retail", "stress",
                                                          "R04F_long_share")},
                 indent=1, default=float))
