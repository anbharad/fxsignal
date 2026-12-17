"""B01: carry + value + momentum blend, futures-cost decision layer. Implements research/B01_blend_preregistration.md.

usage: python research/lab/b01_blend.py <macro_sel_dir> <fx_dir> <out_json> [ndraw]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, "research/lab")
import econmom as E  # noqa: E402

MACRO, FXD, OUT = sys.argv[1:4]
NDRAW = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
rng = np.random.default_rng(20261217)
FOR = E.FOREIGN
C = len(FOR)
DEV = ("2010-01", "2020-12")
PER = {"info_2007_09": ("2007-01", "2009-12"), "dev": DEV, "dev1_2010_13": ("2010-01", "2013-12"),
       "dev2_2014_17": ("2014-01", "2017-12"), "dev3_2018_20": ("2018-01", "2020-12"), "cmp_2021_23": ("2021-01", "2023-12")}
FUT_HALF, FUT_ROLL = 1.5e-4, 2 * 1.5e-4 * 4          # per unit traded; p.a. on gross exposure
HALF_INST, FEE = 0.00025, 0.015

# ------------------------------------------------------------------ data (identical loading to rfinal_run.py)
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
pip = {"EUR": 1e-4 / 1.2, "GBP": 1e-4 / 1.4, "AUD": 1e-4 / 0.75, "JPY": 0.01 / 110, "CHF": 1e-4 / 0.95}
half_retail = (full_spread + pd.Series(pip) * 0.2)[FOR]


def rank_w3(Z):
    r = rankdata(Z, axis=-1, nan_policy="omit")
    valid = ~np.isnan(Z)
    nval = valid.sum(axis=-1, keepdims=True)
    mean = np.nansum(np.where(valid, r, 0), axis=-1, keepdims=True) / np.maximum(nval, 1)
    dm = np.where(valid, r - mean, 0.0)
    pos = np.clip(dm, 0, None).sum(axis=-1, keepdims=True)
    w = np.where(pos > 0, dm / np.where(pos > 0, pos, 1), 0.0)
    return np.where(nval >= 2, w, np.nan)


def circ_shift(a, offsets, valid_from):
    out = a.copy()
    for j, o in enumerate(offsets):
        out[valid_from:, j] = np.roll(a[valid_from:, j], o)
    return out


def layers(W):
    W = pd.DataFrame(W, index=months, columns=FOR)
    return {"gross": E.pnl(W, R), "futures": E.pnl(W, R, FUT_HALF, FUT_ROLL), "inst": E.pnl(W, R, HALF_INST),
            "retail": E.pnl(W, R, half_retail, FEE)}


def dev_sr(s):
    return E.stats(s[DEV[0]:DEV[1]]).get("sharpe", np.nan)


def report(s):
    return {k: E.stats(s[a:b]) for k, (a, b) in PER.items()}


def turnover(W):
    W = pd.DataFrame(W, index=months, columns=FOR)
    return float(W.fillna(0).diff().abs().sum(axis=1)[DEV[0]:DEV[1]].mean() * 12), \
        float(W.abs().sum(axis=1)[DEV[0]:DEV[1]].mean())


# ------------------------------------------------------------------ signals
Zc = short.sub(us_short, axis=0).to_numpy()                                   # carry
Pc = pd.DataFrame({c: E.lagged_monthly(E.to_month_end(*load(c, "cpi")), 3, months) for c in FOR})
Pus = E.lagged_monthly(E.to_month_end(*load("USD", "cpi")), 3, months)
smean = np.log(spot.rolling(13, min_periods=13).mean().shift(54))
infl = (np.log(Pc) - np.log(Pc).shift(60)).sub(np.log(Pus) - np.log(Pus).shift(60), axis=0)
Zv = (-(np.log(spot) - smean) - infl).to_numpy()                             # value (R06)
logR = np.log1p(R)
Zm = logR.rolling(11, min_periods=11).sum().shift(1).to_numpy()              # 12-1 momentum
SIG = {"carry": Zc, "value": Zv, "momentum": Zm}
FIRST = {k: int(np.argmax(~np.isnan(z).all(axis=1))) for k, z in SIG.items()}


def blend_w(sig):
    Ws = np.stack([rank_w3(sig[k]) for k in ("carry", "value", "momentum")])
    allnan = np.isnan(Ws).all(axis=0).all(axis=1)
    with np.errstate(all="ignore"):
        W = np.nanmean(Ws, axis=0)
    W[allnan] = np.nan
    return W


res = {"prereg": "research/B01_blend_preregistration.md", "ndraw": NDRAW, "strategies": {}, "first_valid": {}}
for k, z in SIG.items():
    res["first_valid"][k] = str(months[FIRST[k]].date())
Wb = blend_w(SIG)
comps = {k: rank_w3(z) for k, z in SIG.items()}
for name, W in {**{f"C_{k}": v for k, v in comps.items()}, "B01_blend": Wb}.items():
    L = layers(W)
    to, ge = turnover(W)
    res["strategies"][name] = {"turnover_pa": to, "gross_exposure": ge, **{lay: report(s) for lay, s in L.items()}}
    print(f"{name:12} dev SR gross {dev_sr(L['gross']):5.2f} fut {dev_sr(L['futures']):5.2f} inst {dev_sr(L['inst']):5.2f} "
          f"retail {dev_sr(L['retail']):5.2f} | to {to:.2f} gross_exp {ge:.2f}", flush=True)

# correlations of component gross returns (dev)
cr = pd.DataFrame({k: layers(v)["gross"][DEV[0]:DEV[1]] for k, v in comps.items()}).corr()
res["component_corr_dev"] = cr.round(3).to_dict()
print("component corr\n", cr.round(2), flush=True)

# ------------------------------------------------------------------ baseline, LOO, bootstrap
Lb = layers(Wb)
rb = []
lo_valid = min(FIRST.values())
for _ in range(NDRAW):
    off = rng.integers(12, T - max(FIRST.values()) - 12, C)
    sh = {k: circ_shift(z, off, FIRST[k]) for k, z in SIG.items()}
    rb.append(dev_sr(layers(blend_w(sh))["futures"]))
res["baseline"] = {"p50": float(np.nanpercentile(rb, 50)), "p95": float(np.nanpercentile(rb, 95)),
                   "share_ge": float(np.mean(np.array(rb) >= dev_sr(Lb["futures"])))}
loo = {}
for j, c in enumerate(FOR):
    sh = {}
    for k, z in SIG.items():
        zz = z.copy()
        zz[:, j] = np.nan
        sh[k] = zz
    loo[c] = dev_sr(layers(blend_w(sh))["futures"])
res["loo"] = loo
p_raw = E.block_boot_p(Lb["futures"][DEV[0]:DEV[1]], n=3000)
res["p_raw"] = p_raw
try:
    prev = json.load(open("reports/rfinal/rfinal_result.json"))["holm"]["raw"]
    fam = {**prev, "B01_blend": p_raw}
    order = sorted(fam, key=fam.get)
    run, padj = 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, fam[k] * (len(order) - i)))
        padj[k] = run
    res["holm28_B01"] = padj["B01_blend"]
except Exception as e:  # noqa: BLE001
    res["holm28_B01"] = f"unavailable: {e}"
print("baseline", res["baseline"], "loo", {k: round(v, 2) for k, v in loo.items()}, "p", p_raw, "holm28", res["holm28_B01"])

d = res["strategies"]["B01_blend"]["futures"]
subs = [d[p].get("ann", -1) > 0 for p in ("dev1_2010_13", "dev2_2014_17", "dev3_2018_20")]
crit = {
    "1_sharpe_ge_0.40": bool(d["dev"]["sharpe"] >= 0.40),
    "2_pos_2_of_3": bool(sum(subs) >= 2),
    "3_above_random_p95": bool(d["dev"]["sharpe"] > res["baseline"]["p95"]),
    "4_loo_never_negative": bool(all((v if v == v else -1) >= 0 for v in loo.values())),
    "5_maxdd_le_3x_vol": bool(d["dev"]["dd_over_vol"] <= 3),
    "6_boot_p_lt_0.05": bool(p_raw < 0.05),
}
res["criteria"] = crit
res["n_pass"] = int(sum(crit.values()))
res["verdict"] = "PASS" if all(crit.values()) else "FAIL"
print("criteria", crit, "->", res["verdict"])

# ------------------------------------------------------------------ capital diagnostic
g = Lb["gross"]
vol = g.rolling(36, min_periods=24).std().shift(0) * np.sqrt(12)
scale = (0.10 / vol).reindex(months)
Wbd = pd.DataFrame(Wb, index=months, columns=FOR)
Ws = Wbd.mul(scale, axis=0)                                  # target weights (account units)
contract_ccy = {"EUR": 12500, "GBP": 6250, "JPY": 1_250_000, "CHF": 12500, "AUD": 10000}
contract_usd = pd.DataFrame({c: contract_ccy[c] * spot[c] for c in FOR})
eurusd = spot["EUR"]
cap = {}
for acct in (15000, 25000, 50000, 100000):
    a_usd = acct * eurusd
    n = (Ws.mul(a_usd, axis=0) / contract_usd).round()
    Wr = n * contract_usd
    Wr = Wr.div(a_usd, axis=0)
    Lr = E.pnl(Wr, R, FUT_HALF, FUT_ROLL)
    Lt = E.pnl(Ws, R, FUT_HALF, FUT_ROLL)
    held = (Wr.abs().sum(axis=1) / Ws.abs().sum(axis=1)).replace([np.inf], np.nan)[DEV[0]:DEV[1]]
    st, stt = E.stats(Lr[DEV[0]:DEV[1]]), E.stats(Lt[DEV[0]:DEV[1]])
    cap[acct] = {"sharpe_rounded": st.get("sharpe"), "ann_rounded": st.get("ann"), "vol_rounded": st.get("vol"),
                 "maxdd_rounded": st.get("maxdd"), "sharpe_target": stt.get("sharpe"), "ann_target": stt.get("ann"),
                 "exposure_held_share": float(held.mean()), "months_flat": int((Wr.abs().sum(axis=1)[DEV[0]:DEV[1]] == 0).sum())}
    print(f"acct €{acct:>6}: SR rounded {st.get('sharpe', np.nan):.2f} (target {stt.get('sharpe', np.nan):.2f}) "
          f"ann {st.get('ann', np.nan):.3f} held {held.mean():.2f} flat months {cap[acct]['months_flat']}", flush=True)
res["capital"] = cap
json.dump(res, open(OUT, "w"), indent=1, default=float)
pd.DataFrame({k: v for k, v in Lb.items()}).to_csv(OUT.replace(".json", "_monthly.csv"))
