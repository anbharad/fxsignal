"""Phase 0A metrics: funnel counts and trade statistics in R, per layer.

L0 = raw engine (both directions, every pair, every day)
L1 = L0 + price-only daily gates (HTF, freshness ex-F3, market confirmation, no holiday window, no JPY skip)

Usage: python tools/phase0a_report.py <out_dir>   -> writes metrics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def trade_stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["r"].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max())
    streak = cur = 0
    for x in r:
        cur = cur + 1 if x <= 0 else 0
        streak = max(streak, cur)
    pf = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")
    # bootstrap 90% CI for expectancy
    rng = np.random.default_rng(7)
    boots = [rng.choice(r, len(r)).mean() for _ in range(2000)]
    return {"n": int(len(r)), "win_rate": round(float((r > 0).mean()), 3), "avg_win_r": round(float(wins.mean()), 2) if len(wins) else None,
            "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else None,
            "expectancy_r": round(float(r.mean()), 3), "exp_ci90": [round(float(np.percentile(boots, 5)), 3), round(float(np.percentile(boots, 95)), 3)],
            "total_r": round(float(r.sum()), 1), "profit_factor": round(pf, 2), "max_dd_r": round(dd, 1),
            "max_consec_losses": int(streak), "exits": t["exit_how"].value_counts().to_dict()}


def funnel(s: pd.DataFrame) -> dict:
    term = s.groupby(["state", "code"], dropna=False).size().sort_values(ascending=False)
    armed = s[~((s["state"] == "EXPIRED") & (s["code"] == "EXP_WINDOW") & s["pool"].isna())]
    rej = s[s["state"] == "REJECTED"]["code"].value_counts().to_dict()
    return {"setups": int(len(s)), "by_state_code": {f"{a}|{b}": int(v) for (a, b), v in term.items()},
            "reached_sweep": int(s["pool"].notna().sum()), "opposite_sweep_invalidations": int(s["opp_sweep"].sum()),
            "opp_sweep_share_of_swept": round(float(s["opp_sweep"].sum() / max(1, s["pool"].notna().sum())), 3),
            "rejected_codes": rej, "executable": int((s["state"] == "EXECUTABLE").sum()),
            "missed": int((s["state"] == "MISSED").sum()), "errors": int((s["state"] == "ERROR").sum())}


def layer(s: pd.DataFrame, g: pd.DataFrame, gated: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = s.copy()
    if gated:
        ok = g[(g["htf"]) & (g["fresh_pass"]) & (g["market"]) & (~g["holiday"]) & (~g["skip_jpy"])][["pair", "date", "direction"]]
        s = s.merge(ok, on=["pair", "date", "direction"], how="inner")
    t = s[(s["state"] == "EXECUTABLE") & s["r"].notna()].sort_values("order_time")
    return s, t


def breakdown(t: pd.DataFrame, key) -> dict:
    return {str(k): trade_stats(v) for k, v in t.groupby(key)}


def main(out_dir: str) -> dict:
    out = Path(out_dir)
    s = pd.read_parquet(out / "setups.parquet")
    g = pd.read_parquet(out / "gates.parquet")
    s["date"] = pd.to_datetime(s["date"]).dt.date
    g["date"] = pd.to_datetime(g["date"]).dt.date
    res = {}
    for name, gated in (("L0_raw_engine", False), ("L1_price_gates", True)):
        ss, t = layer(s, g, gated)
        t = t.assign(year=pd.to_datetime(t["order_time"]).dt.year,
                     session=np.where(pd.to_datetime(t["window_start"]).dt.tz_convert("Europe/Berlin").dt.hour < 12, "EU", "US"),
                     side=np.where(t["direction"] > 0, "long", "short"))
        res[name] = {"funnel": funnel(ss), "all": trade_stats(t), "by_pair": breakdown(t, "pair"),
                     "by_year": breakdown(t, "year"), "by_session": breakdown(t, "session"),
                     "by_side": breakdown(t, "side"), "by_grade": breakdown(t, "entry_grade")}
    gate_pass = g[g["pair"] != "ALL"]
    res["gate_pass_rates"] = {k: round(float(gate_pass[k].mean()), 3) for k in ("htf", "fresh_pass", "market", "holiday", "skip_jpy")}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    for k in ("L0_raw_engine", "L1_price_gates"):
        print(k, json.dumps(r[k]["all"]), json.dumps({x: r[k]["funnel"][x] for x in ("setups", "reached_sweep", "executable", "opposite_sweep_invalidations")}))
