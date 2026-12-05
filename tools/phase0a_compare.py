"""Side-by-side Phase 0A variant comparison (technical-only, dev 2021–2023).

L0 = raw engine (both directions, every Execute pair, every day)
L1 = L0 + price-only daily gates (HTF, freshness ex-F3, market confirmation, no holiday window, no JPY skip)

Usage: python tools/phase0a_compare.py <results_dir>   -> compare.json + prints a summary
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["r"].to_numpy(float)
    wins, losses = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max())
    streak = cur = 0
    for x in r:
        cur = cur + 1 if x <= 0 else 0
        streak = max(streak, cur)
    # weekly block bootstrap (spec §24B) for the expectancy CI
    wk = pd.to_datetime(t["order_time"]).dt.tz_convert("UTC").dt.to_period("W").astype(str).to_numpy()
    blocks = [r[wk == w] for w in pd.unique(wk)]
    rng = np.random.default_rng(7)
    boots = [np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]).mean() for _ in range(2000)]
    yrs = max(1e-9, (pd.to_datetime(t["order_time"]).max() - pd.to_datetime(t["order_time"]).min()).days / 365.25)
    out = {"n": int(len(r)), "per_year": round(len(r) / 3.0, 1), "win_rate": round(float((r > 0).mean()), 3),
           "avg_win_r": round(float(wins.mean()), 2) if len(wins) else None,
           "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else None,
           "expectancy_r": round(float(r.mean()), 3),
           "exp_ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
           "total_r": round(float(r.sum()), 1),
           "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
           "max_dd_r": round(dd, 1), "max_consec_losses": int(streak),
           "exits": t["exit_how"].value_counts().to_dict()}
    # cost sensitivity: extra cost = (k-1) x (spread + 2 x slippage), in R
    if "spread" in t and "risk_price" in t:
        base = (t["spread"].abs().fillna(0) + 2 * t["slip_px"].fillna(0)) / t["risk_price"]
        for k in (1.5, 2.0):
            out[f"exp_r_cost_{k}x"] = round(float((t["r"] - (k - 1) * base).mean()), 3)
    return out


def funnel(s: pd.DataFrame) -> dict:
    sw = s[s["pool"].notna()]
    return {"pair_day_dirs": int(s.groupby(["pair", "date", "direction"]).ngroups), "setups": int(len(s)),
            "reached": s["reached"].value_counts().to_dict(),
            "swept_died_window": int(((sw["state"] == "EXPIRED") & (sw["code"] == "EXP_WINDOW")).sum()),
            "opp_sweep": int(s["opp_sweep"].sum()),
            "by_state_code": {f"{a}|{b}": int(v) for (a, b), v in s.groupby(["state", "code"], dropna=False).size().items()},
            "rejected": s[s["state"] == "REJECTED"]["code"].value_counts().to_dict(),
            "executable": int((s["state"] == "EXECUTABLE").sum()), "errors": int((s["state"] == "ERROR").sum())}


def durations(s: pd.DataFrame) -> dict:
    def mins(a, b):
        x = (pd.to_datetime(s[b]) - pd.to_datetime(s[a])).dt.total_seconds().div(60).dropna()
        return {"n": int(len(x)), "p25": round(float(x.quantile(.25)), 0) if len(x) else None,
                "median": round(float(x.median()), 0) if len(x) else None, "p75": round(float(x.quantile(.75)), 0) if len(x) else None}
    out = {"sweep_to_bos_min": mins("sweep_time", "bos_time"), "bos_to_touch_min": mins("bos_time", "touch_time"),
           "touch_to_conf_min": mins("touch_time", "conf_time")}
    sw = s[s["pool"].notna() & (s["code"] == "EXP_WINDOW")]
    left = (pd.to_datetime(sw["end_time"]) - pd.to_datetime(sw["sweep_time"])).dt.total_seconds().div(60).dropna()
    out["window_left_after_sweep_min_for_expired"] = {"median": round(float(left.median()), 0) if len(left) else None}
    chk = s[s["rr"].notna()]
    out["rr_at_checks"] = {"n": int(len(chk)), "median": round(float(chk["rr"].median()), 2) if len(chk) else None,
                           "share_ge_2": round(float((chk["rr"] >= 2).mean()), 3) if len(chk) else None}
    out["stop_pips_at_checks"] = {"median": round(float(chk["stop_pips"].median()), 1) if len(chk) and "stop_pips" in chk else None}
    return out


def main(res: str) -> dict:
    d = Path(res)
    s = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("setups_*.parquet"))], ignore_index=True)
    g = pd.read_parquet(d / "gates.parquet")
    for df in (s, g):
        df["date"] = pd.to_datetime(df["date"]).dt.date
    for c in ("r", "risk_price", "spread", "exit_how", "order_time", "mfe_day_r", "mae_day_r"):
        if c not in s:
            s[c] = np.nan
    from fxsignal.params import P, pip_size  # noqa: E402
    s["slip_px"] = [P["P32_slippage_pips"].get(p, 0.5) * pip_size(p) for p in s["pair"]]
    ok = g[(g["htf"]) & (g["fresh_pass"]) & (g["market"]) & (~g["holiday"]) & (~g["skip_jpy"])][["pair", "date", "direction"]]
    out = {}
    for v, sv in s.groupby("variant"):
        res_v = {"funnel": funnel(sv), "diagnostics": durations(sv)}
        for name, layer in (("L0", sv), ("L1", sv.merge(ok, on=["pair", "date", "direction"], how="inner"))):
            t = layer[(layer["state"] == "EXECUTABLE") & layer["r"].notna()].sort_values("order_time")
            res_v[name] = {"all": stats(t), "by_pair": {p: stats(x) for p, x in t.groupby("pair")},
                           "by_year": {str(y): stats(x) for y, x in t.groupby(pd.to_datetime(t["order_time"]).dt.year)},
                           "by_side": {("long" if k > 0 else "short"): stats(x) for k, x in t.groupby("direction")}}
        hyp = sv[(sv["state"] == "REJECTED") & sv["mfe_day_r"].notna()]
        res_v["rejected_research"] = {"n": int(len(hyp)), "mfe_day_r_median": round(float(hyp["mfe_day_r"].median()), 2) if len(hyp) else None,
                                      "mae_day_r_median": round(float(hyp["mae_day_r"].median()), 2) if len(hyp) else None}
        out[v] = res_v
    (d / "compare.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    r = main(sys.argv[1])
    for v, x in r.items():
        print(v, "exec L0", x["L0"]["all"].get("n"), "L1", x["L1"]["all"].get("n"), "expL0", x["L0"]["all"].get("expectancy_r"),
              "expL1", x["L1"]["all"].get("expectancy_r"), "reached", x["funnel"]["reached"])
