"""v15.1: STRONG WATCH-or-better picks from the stored v15 plans; entries + random baselines (pre-registered)."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import candidates, macro_replay as mr, replay, swing  # noqa: E402
from fxsignal.params import P  # noqa: E402
from v15_eval import draw_baseline, summarise  # noqa: E402

TIERS = ("STRONG WATCH", "A", "A+")

if __name__ == "__main__":
    plans = pickle.load(open("/home/claude/v15/plans.pkl", "rb"))
    execute = set(P["universe_execute"])
    for r in plans:
        el = [(p, v) for p, v in r["plans"].items() if p in execute and v["tier"] in TIERS and v["dir"] != 0
              and not [c for c in v["codes"] if c != "TIER"]]
        el.sort(key=lambda x: -abs(x[1]["score"]))
        r["picks"] = [(p, v["dir"]) for p, v in el[:2]]
    picks = [(r["date"], p, int(di)) for r in plans for p, di in r["picks"]]
    res = {"picks": len(picks), "pick_days": sum(1 for r in plans if r["picks"]),
           "pick_pairs": pd.Series([p for _, p, _ in picks]).value_counts().to_dict(),
           "picks_per_year": pd.Series([d.year for d, _, _ in picks]).value_counts().sort_index().to_dict()}
    print(res, flush=True)
    hist = replay.load_all("/home/claude/m5all")
    m5 = {p: h.m5 for p, h in hist.items()}
    both = [(d, p, dd) for d, p, di in picks for dd in (di, -di)]
    c = candidates.run_picks(m5, both)
    c = c[c["skip"].isna()].copy()
    for cand, name in (("C2", "E3_trend_pullback"), ("C1", "E2_asian_breakout_diag"), ("C3", "E4_ny_sweep_diag")):
        cc = c[c["candidate"] == cand]
        by = {}
        for _, r in cc.iterrows():
            by.setdefault((r["date"], r["pair"], int(r["allowed"])), []).append(r["r"])
        mac = cc.merge(pd.DataFrame(picks, columns=["date", "pair", "allowed"]), on=["date", "pair", "allowed"])
        res[name] = summarise(mac, draw_baseline(by, picks))
        print(name, res[name]["all"].get("n"), res[name]["all"].get("expectancy_r"), flush=True)
    rates = pd.read_parquet("/home/claude/fxm0b/macro/policy_rates.parquet")
    px = {p: swing.PairSeries(m) for p, m in m5.items()}
    e5 = mr.run_swing(px, plans, rates, keep_tiers=TIERS)
    rng = np.random.default_rng(9)
    rand = []
    for _ in range(100):
        rd = {(d, p): int(rng.choice([1, -1])) for d, p, _ in picks}
        x = mr.run_swing(px, plans, rates, random_dirs=rd, keep_tiers=TIERS)
        if len(x):
            rand.append(float(x["r"].mean()))
    res["E5_swing"] = summarise(e5, rand)
    e1_rows, e1_by = [], {}
    for d, p, di in picks:
        for dd in (di, -di):
            rows = [r for r in replay.run_one(p, d, dd, hist) if r["state"] == "EXECUTABLE" and r.get("r") is not None]
            e1_by[(d, p, dd)] = [r["r"] for r in rows]
            if dd == di:
                e1_rows += rows
    res["E1_ict_diag"] = summarise(pd.DataFrame(e1_rows), draw_baseline(e1_by, picks)) if e1_rows else {"all": {"n": 0}}
    Path("reports/v15").mkdir(parents=True, exist_ok=True)
    Path("reports/v15/v15_1_result.json").write_text(json.dumps(res, indent=1, default=str))
    for k in ("E3_trend_pullback", "E5_swing", "E2_asian_breakout_diag", "E4_ny_sweep_diag", "E1_ict_diag"):
        x = res[k]
        a = x["all"]
        print(k, {kk: a.get(kk) for kk in ("n", "win_rate", "expectancy_r", "exp_ci95", "profit_factor", "max_dd_r", "exp_r_cost_1.5x")},
              "sub", x.get("2013_2020"), x.get("2021_2023"), "random", x.get("random"), "verdict", x.get("verdict", {}).get("checks"), "PASS", x.get("pass_full"))
