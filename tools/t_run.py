"""Run T-track strategies T1-T6 on H1-derived H4 bars and write reports/T/.

Usage: python tools/t_run.py DATA_DIR [OUT_DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fxsignal import tech  # noqa: E402

STRATS = ["T1", "T2", "T3", "T4", "T5", "T6"]
NAMES = {"T1": "RSI(2) pullback", "T2": "Bollinger squeeze", "T3": "MTF EMA + MACD",
         "T4": "Ichimoku", "T5": "Pin bar at pivot", "T6": "ADX range fade"}
START, DEV_END, END = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC"), \
    pd.Timestamp("2024-01-01", tz="UTC")
SUBS = [("2010-13", "2010-01-01", "2014-01-01"), ("2014-16", "2014-01-01", "2017-01-01"),
        ("2017-19", "2017-01-01", "2020-01-01")]
FIN = 0.015 / 365
SLIP_MKT, SLIP_STOP = 0.2, 0.5
FUT_BP = 1.5e-4
N_RANDOM, N_BOOT = int(__import__("os").environ.get("NRAND",300)), 2000
rng = np.random.default_rng(20261217)


def rollover_cum():
    days = pd.date_range("2009-06-01", "2024-02-01", freq="D")
    days = days[days.dayofweek < 5]
    ts = (days + pd.Timedelta(hours=23)).tz_localize(tech.TZ, ambiguous="NaT", nonexistent="shift_forward")
    w = np.where(days.dayofweek == 2, 3, 1)
    ts_utc = ts.tz_convert("UTC").values.astype("datetime64[ns]").astype(np.int64)
    return ts_utc, np.cumsum(w)


ROLL_T, ROLL_C = rollover_cum()


def nights(t_in: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    def cum(t):
        i = np.searchsorted(ROLL_T, t, side="right")
        return np.where(i > 0, ROLL_C[np.maximum(i - 1, 0)], 0)
    return cum(t_out) - cum(t_in)


def arrays(b: tech.Bars):
    h4, h1 = b.h4, b.h1
    a = tech.atr(h4["high"], h4["low"], h4["close"], 14).values
    return dict(o4=h4["open"].values, h4h=h4["high"].values, l4l=h4["low"].values, c4=h4["close"].values,
                atr4=a, h1s=b.h4_h1_start, h1e=b.h4_h1_end,
                mo=h1["m_open"].values, mh=h1["m_high"].values, ml=h1["m_low"].values)


def trades_for(pair: str, b: tech.Bars, A: dict, name: str) -> pd.DataFrame:
    sp = tech.make_spec(name, b)
    tt = pd.DatetimeIndex(b.h4["t_open"].values)
    if tt.tz is None:
        tt = tt.tz_localize("UTC")
    t0 = int(np.searchsorted(tt, START))
    t1 = int(np.searchsorted(tt, END))
    f = lambda x: np.nan_to_num(np.asarray(x, float), nan=np.nan).astype(float)
    out = tech.run_strategy(t0, t1, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"], A["h1s"], A["h1e"],
                            A["mo"], A["mh"], A["ml"],
                            np.nan_to_num(sp.entry_long.astype(bool)), np.nan_to_num(sp.entry_short.astype(bool)),
                            np.where(np.isnan(f(sp.abs_long)), np.inf, f(sp.abs_long)),
                            np.where(np.isnan(f(sp.abs_short)), -np.inf, f(sp.abs_short)),
                            sp.k_stop, sp.exit_long.astype(bool), sp.exit_short.astype(bool),
                            sp.trail_mode, sp.k_trail, sp.target_r)
    if len(out) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(out, columns=["t", "d", "xb", "xj", "entry", "stop0", "fill", "etype"])
    for k in ("t", "d", "xb", "xj", "etype"):
        df[k] = df[k].astype(int)
    h1 = b.h1
    ej = b.h4_h1_start[df["t"].values + 1]
    df["pair"], df["strategy"] = pair, name
    df["t_entry"] = h1.index.values[ej]
    df["t_exit"] = h1.index.values[df["xj"].values]
    df["R"] = (df["entry"] - df["stop0"]) * df["d"]
    df["r_atr"] = df["R"] / A["atr4"][df["t"].values]
    df["hold_bars"] = df["xb"] - df["t"] - 1
    df["R_gross"] = (df["fill"] - df["entry"]) * df["d"] / df["R"]
    # --- CFD costs
    p = tech.pip(pair)
    so = (h1["a_open"] - h1["b_open"]).values
    sc = (h1["a_close"] - h1["b_close"]).values
    hs_in = so[ej] / 2
    xj = df["xj"].values
    et = df["etype"].values
    hs_out = np.where(et >= 2, so[xj], np.maximum(so[xj], sc[xj])) / 2
    slip_out = np.where(et == 0, SLIP_STOP, np.where(et == 1, 0.0, SLIP_MKT)) * p
    tin = df["t_entry"].values.astype("datetime64[ns]").astype(np.int64)
    tout = df["t_exit"].values.astype("datetime64[ns]").astype(np.int64)
    df["nights"] = nights(tin, tout)
    fin = df["entry"].values * FIN * df["nights"].values
    cfd = hs_in + hs_out + SLIP_MKT * p + slip_out + fin
    df["cost_cfd_R"] = cfd / df["R"]
    df["cost_fin_R"] = fin / df["R"]
    df["cost_spread_R"] = (hs_in + hs_out + SLIP_MKT * p + slip_out) / df["R"]
    df["R_cfd"] = df["R_gross"] - df["cost_cfd_R"]
    fut = FUT_BP * tech.USD_LEGS[pair] * (df["entry"].values + df["fill"].values)
    df["R_fut"] = df["R_gross"] - fut / df["R"]
    return df


def boot(df: pd.DataFrame, col: str):
    if len(df) == 0:
        return np.nan, np.nan, 1.0
    m = pd.DatetimeIndex(df["t_entry"]).to_period("M")
    g = df.groupby(m)[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0).mean())


def random_baseline(name, dev, bars, arr):
    if len(dev) == 0:
        return np.full(N_RANDOM, np.nan)
    k = float(dev["r_atr"].median())
    res = np.zeros(N_RANDOM)
    per = {}
    for pair, g in dev.groupby("pair"):
        b, A = bars[pair], arr[pair]
        sp = tech.make_spec(name, b)
        tt = pd.DatetimeIndex(b.h4["t_open"].values)
        if tt.tz is None:
            tt = tt.tz_localize("UTC")
        lo, hi = int(np.searchsorted(tt, START)), int(np.searchsorted(tt, DEV_END)) - 1
        per[pair] = (g["d"].values.copy(), lo, hi, sp, A)
    for r in range(N_RANDOM):
        tot, cnt = 0.0, 0
        for pair, (dirs, lo, hi, sp, A) in per.items():
            ts = rng.integers(lo, hi, size=len(dirs)).astype(np.int64)
            ds = rng.permutation(dirs).astype(np.int64)
            rr = tech.run_random(ts, ds, k, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"], A["h1s"], A["h1e"],
                                 A["mo"], A["mh"], A["ml"], sp.exit_long.astype(bool), sp.exit_short.astype(bool),
                                 sp.trail_mode, sp.k_trail, sp.target_r)
            rr = rr[~np.isnan(rr)]
            tot += rr.sum()
            cnt += len(rr)
        res[r] = tot / max(cnt, 1)
    return res


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def main(data_dir: str, out_dir: str = "reports/T"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bars, arr = {}, {}
    for pair in tech.PAIRS:
        h1 = tech.load_h1(data_dir, pair)
        b = tech.build_bars(h1, pair)
        bars[pair], arr[pair] = b, arrays(b)
        print(pair, len(h1), "H1", len(b.h4), "H4", h1.index[0], h1.index[-1], flush=True)
    all_tr = []
    for name in STRATS:
        for pair in tech.PAIRS:
            all_tr.append(trades_for(pair, bars[pair], arr[pair], name))
    tr = pd.concat([x for x in all_tr if len(x)], ignore_index=True)
    te = pd.DatetimeIndex(tr["t_entry"]).tz_localize("UTC") if pd.DatetimeIndex(tr["t_entry"]).tz is None \
        else pd.DatetimeIndex(tr["t_entry"])
    tr["t_entry"] = te
    tr["period"] = np.where(te < DEV_END, "dev", "val")
    tr["year"] = te.year
    tr.to_csv(out / "trades.csv.gz", index=False)

    summary, pvals = {}, {}
    for name in STRATS:
        g = tr[tr["strategy"] == name]
        dev, val = g[g["period"] == "dev"], g[g["period"] == "val"]
        lo, hi, p = boot(dev, "R_cfd")
        pvals[name] = p
        rnd = random_baseline(name, dev, bars, arr)
        subs = {}
        for lab, a, bnd in SUBS:
            s = dev[(dev["t_entry"] >= pd.Timestamp(a, tz="UTC")) & (dev["t_entry"] < pd.Timestamp(bnd, tz="UTC"))]
            subs[lab] = dict(n=int(len(s)), cfd=float(s["R_cfd"].mean()) if len(s) else None,
                             gross=float(s["R_gross"].mean()) if len(s) else None)
        bypair = dev.groupby("pair")["R_cfd"].agg(["count", "sum", "mean"]).round(4)
        tot = dev["R_cfd"].sum()
        share = float(bypair["sum"].max() / tot) if tot > 0 else None
        summary[name] = dict(
            name=NAMES[name], n_dev=int(len(dev)), n_val=int(len(val)),
            trades_per_year=round(len(dev) / 10, 1),
            win_rate=float((dev["R_cfd"] > 0).mean()) if len(dev) else None,
            gross=float(dev["R_gross"].mean()), fut=float(dev["R_fut"].mean()), cfd=float(dev["R_cfd"].mean()),
            cost_spread=float(dev["cost_spread_R"].mean()), cost_fin=float(dev["cost_fin_R"].mean()),
            avg_hold_bars=float(dev["hold_bars"].mean()), avg_r_atr=float(dev["r_atr"].mean()),
            cfd_ci=[lo, hi], p_one_sided=p,
            random_mean=float(np.nanmean(rnd)), random_p95=float(np.nanpercentile(rnd, 95)),
            random_share_ge=float((rnd >= dev["R_gross"].mean()).mean()),
            subs=subs, bypair=bypair.reset_index().to_dict("records"), max_pair_share=share,
            val_gross=float(val["R_gross"].mean()) if len(val) else None,
            val_cfd=float(val["R_cfd"].mean()) if len(val) else None,
            val_fut=float(val["R_fut"].mean()) if len(val) else None,
            exits=dev["etype"].value_counts().sort_index().to_dict(),
            by_year_cfd=g.groupby("year")["R_cfd"].mean().round(3).to_dict(),
        )
        print(name, json.dumps({k: summary[name][k] for k in ("n_dev", "gross", "fut", "cfd", "cfd_ci",
                                                                "random_p95", "val_cfd")}), flush=True)
    ph = holm(pvals)
    for name in STRATS:
        s = summary[name]
        s["p_holm"] = ph[name]
        crit = {
            "1_cfd_ci_above_0": s["cfd_ci"][0] > 0,
            "2_n_ge_300": s["n_dev"] >= 300,
            "3_beats_random_p95": s["gross"] > s["random_p95"],
            "4_subperiods_2of3": sum((v["cfd"] or -1) > 0 for v in s["subs"].values()) >= 2,
            "5_no_pair_gt_50pct": s["max_pair_share"] is not None and s["max_pair_share"] <= 0.5,
            "6_holm_p_lt_005": s["p_holm"] < 0.05,
            "7_val_cfd_gt_0": (s["val_cfd"] or -1) > 0,
        }
        s["criteria"] = crit
        s["passed"] = int(sum(crit.values()))
        s["verdict"] = "CANDIDATE" if all(crit.values()) else "FAIL"
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
