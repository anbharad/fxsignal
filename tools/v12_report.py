"""Evaluate v12 candidates against the pre-registered pass rule. Usage: python tools/v12_report.py <v12_dir> <gates.parquet>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0a_compare import stats  # noqa: E402


def verdict(t: pd.DataFrame, st: dict) -> dict:
    if st.get("n", 0) == 0:
        return {"pass": False}
    tot = t["r"].sum()
    by_pair = t.groupby("pair")["r"].sum()
    share = float(by_pair.max() / tot) if tot > 0 else None
    dd100 = st["max_dd_r"] / (st["n"] / 100)
    checks = {"exp>=0.10": st["expectancy_r"] >= 0.10, "pf>=1.20": (st["profit_factor"] or 0) >= 1.20,
              "exp@1.5x>0": st.get("exp_r_cost_1.5x", -1) > 0, "dd<=8R/100": dd100 <= 8,
              "pair<=50%": share is not None and share <= 0.5, "n>=100": st["n"] >= 100}
    return {"pass": all(checks.values()), "checks": checks, "dd_per_100": round(dd100, 1),
            "top_pair_share": None if share is None else round(share, 2)}


def main(v12: str, gates: str):
    t = pd.read_parquet(Path(v12) / "v12_trades.parquet")
    t = t[t["skip"].isna()].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.date
    g = pd.read_parquet(gates)
    g["date"] = pd.to_datetime(g["date"]).dt.date
    ok = g[(g["htf"]) & (g["fresh_pass"]) & (g["market"]) & (~g["holiday"]) & (~g["skip_jpy"])][["pair", "date", "direction"]]
    out = {}
    for c, tc in t.groupby("candidate"):
        res = {}
        for name, layer in (("raw", tc), ("gated", tc.merge(ok, on=["pair", "date", "direction"], how="inner"))):
            layer = layer.sort_values("order_time")
            st = stats(layer)
            res[name] = {"all": st, "verdict": verdict(layer, st),
                         "by_pair": {p: stats(x) for p, x in layer.groupby("pair")},
                         "by_year": {str(y): stats(x) for y, x in layer.groupby(pd.to_datetime(layer["order_time"]).dt.year)},
                         "by_side": {("long" if k > 0 else "short"): stats(x) for k, x in layer.groupby("direction")}}
        out[c] = res
    (Path(v12) / "v12_report.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2])
    for c, x in r.items():
        for L in ("raw", "gated"):
            a = x[L]["all"]
            print(c, L, {k: a.get(k) for k in ("n", "per_year", "win_rate", "expectancy_r", "exp_ci95", "profit_factor", "max_dd_r", "exp_r_cost_1.5x", "exp_r_cost_2.0x")})
            print("   verdict", x[L]["verdict"])
