"""Run P01 per research/P01_multiasset_preregistration.md.
usage: python research/etf/p01_run.py <etf_dir> <macro_sel_dir> <fx_dir> <out_json>"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research/etf")
import p01_engine as E  # noqa: E402

ETF, MAC, FXD, OUT = sys.argv[1:5]
px = {t: pd.read_csv(f"{ETF}/{t}.csv", parse_dates=["date"]).set_index("date")["adj_close"]
      for t in ["SPY", "EFA", "EEM", "IEF", "GLD", "DBC", "VNQ"]}
b = pd.read_csv(f"{FXD}/eurusd-d1-bid.csv"); a = pd.read_csv(f"{FXD}/eurusd-d1-ask.csv")
fx = (b.set_index("timestamp")["close"] + a.set_index("timestamp")["close"]) / 2
fx.index = pd.to_datetime(fx.index, unit="ms"); fx = fx[fx.index.dayofweek < 5].sort_index()


def rate(fid):
    s = pd.read_csv(f"{MAC}/{fid}.csv", parse_dates=["date"]).set_index("date")["value"]
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


R, P, rus, rea, Rd = E.build_returns(px, fx, rate("USA_IR3TIB01_ST_M"), rate("EA19_IR3TIB01_ST_M"))
ctx = {"P": P, "rus": rus, "Rd": Rd}
cash = R["CASH"]
START, END = pd.Timestamp("2007-02-28"), pd.Timestamp("2023-12-31")
DEV = ("2007-03-31", "2018-12-31")
SUBS = {"s1_2007_10": ("2007-03-31", "2010-12-31"), "s2_2011_14": ("2011-01-31", "2014-12-31"), "s3_2015_18": ("2015-01-31", "2018-12-31")}
CMP = ("2019-01-31", "2023-12-31")
assert R.loc[START:END].drop(columns=["EQ"]).iloc[1:].notna().all().all(), "missing returns in window"

res = {"prereg": "research/P01_multiasset_preregistration.md", "strategies": {}}
runs = {}
for name, wf in E.STRATS.items():
    res["strategies"][name] = {}
    for layer in ("gross", "costs", "tax"):
        df = E.simulate(wf, R, ctx, START, END, layer)
        runs[(name, layer)] = df
        per = {"dev": E.stats(df["ret"][DEV[0]:DEV[1]], cash),
               **{k: E.stats(df["ret"][x:y], cash) for k, (x, y) in SUBS.items()},
               "cmp": E.stats(df["ret"][CMP[0]:CMP[1]], cash),
               "full": E.stats(df["ret"][DEV[0]:CMP[1]], cash)}
        per["turnover_pa"] = float(df["turnover"][DEV[0]:DEV[1]].mean() * 12)
        per["cost_eur_dev"] = float(df["cost"][DEV[0]:DEV[1]].sum())
        per["tax_eur_dev"] = float(df["tax"][DEV[0]:DEV[1]].sum())
        res["strategies"][name][layer] = per
    d = res["strategies"][name]
    print(f"{name:18} dev CAGR g/c/t {d['gross']['dev']['cagr']*100:5.2f}/{d['costs']['dev']['cagr']*100:5.2f}/{d['tax']['dev']['cagr']*100:5.2f}%  "
          f"Sharpe(t) {d['tax']['dev']['sharpe']:.2f}  maxDD {d['tax']['dev']['maxdd']*100:6.1f}%  vol {d['tax']['dev']['vol']*100:4.1f}%  "
          f"TO {d['tax']['turnover_pa']:.2f}/yr  cmp CAGR {d['tax']['cmp']['cagr']*100:5.2f}% SR {d['tax']['cmp']['sharpe']:.2f} DD {d['tax']['cmp']['maxdd']*100:.1f}%", flush=True)

# ---- decision rule vs B2 (after costs and tax, development)
b2 = runs[("B2_60_40", "tax")]["ret"][DEV[0]:DEV[1]]
B2 = res["strategies"]["B2_60_40"]["tax"]
cands = ["S1_GTAA5", "S2_dual_momentum", "S3_inverse_vol"]
praw = {c: E.boot_sharpe_diff_p(runs[(c, "tax")]["ret"][DEV[0]:DEV[1]], b2, cash) for c in cands}
order = sorted(praw, key=praw.get)
padj, run = {}, 0.0
for i, c in enumerate(order):
    run = max(run, min(1.0, praw[c] * (len(order) - i)))
    padj[c] = run
ver = {}
for c in cands:
    s = res["strategies"][c]["tax"]
    subs_ok = sum(s[k]["sharpe"] >= B2[k]["sharpe"] for k in SUBS)
    A = padj[c] < 0.05 and s["dev"]["sharpe"] > B2["dev"]["sharpe"]
    Bc = {"dd_le_0.6x": s["dev"]["maxdd"] >= 0.6 * B2["dev"]["maxdd"],  # drawdowns are negative numbers
          "cagr_shortfall_le_1pp": B2["dev"]["cagr"] - s["dev"]["cagr"] <= 0.01,
          "sharpe_ge_B2_2of3_subs": subs_ok >= 2}
    ver[c] = {"A_sharpe_test": bool(A), "p_raw": praw[c], "p_holm": padj[c], "B_criteria": {k: bool(v) for k, v in Bc.items()},
              "B_pass": bool(all(Bc.values())), "adds_value": bool(A or all(Bc.values())),
              "sharpe_diff": s["dev"]["sharpe"] - B2["dev"]["sharpe"], "dd_ratio": s["dev"]["maxdd"] / B2["dev"]["maxdd"],
              "cagr_diff": s["dev"]["cagr"] - B2["dev"]["cagr"], "subs_sharpe_ge": int(subs_ok)}
res["verdict"] = ver
res["any_adds_value"] = any(v["adds_value"] for v in ver.values())

# ---- wealth scenario: €10k + €500/month, after costs and tax, 2007-02 → 2023-12
res["wealth"] = {}
for name, wf in E.STRATS.items():
    df = E.simulate(wf, R, ctx, START, END, "tax", initial=10000.0, monthly=500.0)
    contrib = float(df["flow"].sum())
    hit = df.index[df["value"] >= 100000]
    res["wealth"][name] = {"end_value": float(df["value"].iloc[-1]), "contributed": contrib,
                           "value_end_2018": float(df.loc[:"2018-12-31", "value"].iloc[-1]),
                           "first_100k": str(hit[0].date()) if len(hit) else None,
                           "years_to_100k": round((hit[0] - START).days / 365.25, 1) if len(hit) else None,
                           "worst_drawdown_eur": float((df["value"] - df["value"].cummax()).min())}
    print(f"{name:18} wealth end 2023 €{df['value'].iloc[-1]:,.0f} (paid in €{contrib:,.0f}) · 100k reached {res['wealth'][name]['first_100k']}", flush=True)

json.dump(res, open(OUT, "w"), indent=1, default=float)
pd.DataFrame({n: runs[(n, "tax")]["ret"] for n in E.STRATS}).to_csv(OUT.replace(".json", "_monthly_tax.csv"))
print(json.dumps(res["verdict"], indent=1, default=float))
print("ANY ADDS VALUE:", res["any_adds_value"])
