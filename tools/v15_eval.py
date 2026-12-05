"""Phase 0B step 2: entries E1–E5 on the rebuilt macro plan + matched random-direction baselines (pre-registered)."""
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
from phase0a_compare import stats  # noqa: E402
from v12_report import verdict  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01").date()


def summarise(t: pd.DataFrame, rand_means: list[float]) -> dict:
    t = t.sort_values("order_time")
    st = stats(t) if len(t) else {"n": 0}
    out = {"all": st, "verdict": verdict(t, st) if len(t) else {"pass": False}}
    for name, part in (("2013_2020", t[t["date"] < SPLIT]), ("2021_2023", t[t["date"] >= SPLIT])):
        out[name] = {"n": int(len(part)), "exp": round(float(part["r"].mean()), 3) if len(part) else None}
    if rand_means:
        rm = np.array(rand_means)
        out["random"] = {"mean": round(float(rm.mean()), 3), "p95": round(float(np.percentile(rm, 95)), 3)}
    if len(t):
        out["by_pair"] = t.groupby("pair")["r"].agg(["count", "mean", "sum"]).round(3).to_dict("index")
        out["by_year"] = t.groupby(pd.to_datetime(t["order_time"]).dt.year)["r"].agg(["count", "mean", "sum"]).round(3).to_dict("index")
    rr = out.get("random")
    out["pass_full"] = bool(out["verdict"].get("pass") and (out["2013_2020"]["exp"] or -1) > 0 and (out["2021_2023"]["exp"] or -1) > 0
                            and rr is not None and st.get("expectancy_r", -9) > rr["p95"])
    return out


def draw_baseline(res_by_dir: dict, picks: list, draws=100, seed=3) -> list[float]:
    """res_by_dir[(d, pair, dir)] -> list of trade R. Each draw picks a random dir per pick."""
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        rs = []
        for d, p, _di in picks:
            rs += res_by_dir.get((d, p, int(rng.choice([1, -1]))), [])
        means.append(float(np.mean(rs)) if rs else np.nan)
    return [m for m in means if np.isfinite(m)]


if __name__ == "__main__":
    plans = pickle.load(open("/home/claude/v15/plans.pkl", "rb"))
    picks = [(r["date"], p, int(di)) for r in plans for p, di in r["picks"] if di != 0]
    print("plan days", len(plans), "picks", len(picks), "errors", sum(1 for r in plans if "error" in r), flush=True)
    res = {"picks": len(picks), "pick_pairs": pd.Series([p for _, p, _ in picks]).value_counts().to_dict() if picks else {}}
    hist = replay.load_all("/home/claude/m5all")
    m5 = {p: h.m5 for p, h in hist.items()}
    # E1 ICT engine, both directions on pick days (macro dir = result; opposite feeds the baseline)
    e1_rows, e1_by = [], {}
    for d, p, di in picks:
        if p not in replay.ENGINE_PAIRS:
            continue
        for dd in (di, -di):
            rows = [r for r in replay.run_one(p, d, dd, hist) if r["state"] == "EXECUTABLE" and r.get("r") is not None]
            e1_by[(d, p, dd)] = [r["r"] for r in rows]
            if dd == di:
                e1_rows += rows
    e1 = pd.DataFrame(e1_rows)
    res["E1_ict"] = summarise(e1, draw_baseline(e1_by, picks)) if len(e1) else {"all": {"n": 0}, "note": "no executable trades"}
    print("E1 done", res["E1_ict"]["all"], flush=True)
    # E2-E4 candidates
    both = [(d, p, dd) for d, p, di in picks for dd in (di, -di)]
    c = candidates.run_picks(m5, both)
    c = c[c["skip"].isna()].copy()
    for cand, name in (("C1", "E2_asian_breakout"), ("C2", "E3_trend_pullback"), ("C3", "E4_ny_sweep")):
        cc = c[c["candidate"] == cand]
        by = {}
        for _, r in cc.iterrows():
            by.setdefault((r["date"], r["pair"], int(r["allowed"])), []).append(r["r"])
        mac = cc.merge(pd.DataFrame(picks, columns=["date", "pair", "allowed"]), on=["date", "pair", "allowed"])
        res[name] = summarise(mac, draw_baseline(by, picks))
        print(name, res[name]["all"].get("n"), res[name]["all"].get("expectancy_r"), flush=True)
    # E5 swing
    rates = pd.read_parquet("/home/claude/fxm0b/macro/policy_rates.parquet")
    px = {p: swing.PairSeries(m) for p, m in m5.items()}
    e5 = mr.run_swing(px, plans, rates)
    rng = np.random.default_rng(9)
    rand = []
    for _ in range(100):
        rd = {(d, p): int(rng.choice([1, -1])) for d, p, _ in picks}
        x = mr.run_swing(px, plans, rates, random_dirs=rd)
        if len(x):
            rand.append(float(x["r"].mean()))
    res["E5_swing"] = summarise(e5, rand)
    print("E5", res["E5_swing"]["all"].get("n"), res["E5_swing"]["all"].get("expectancy_r"), flush=True)
    Path("reports/v15").mkdir(parents=True, exist_ok=True)
    Path("reports/v15/v15_result.json").write_text(json.dumps(res, indent=1, default=str))
    for k in ("E1_ict", "E2_asian_breakout", "E3_trend_pullback", "E4_ny_sweep", "E5_swing"):
        x = res[k]
        a = x["all"]
        print(k, {kk: a.get(kk) for kk in ("n", "win_rate", "expectancy_r", "exp_ci95", "profit_factor", "max_dd_r", "exp_r_cost_1.5x")},
              "sub", x.get("2013_2020"), x.get("2021_2023"), "random", x.get("random"), "PASS", x.get("pass_full"))
