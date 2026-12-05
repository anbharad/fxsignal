"""Run v14 carry (pre-registered) on 2013-11..2023-12 + random baseline. Writes reports/v14/."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import carry, replay  # noqa: E402

PAIRS = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF"]


def h1_from_m5(m5):
    g = m5.groupby(m5.index.floor("1h"))
    return pd.DataFrame({"bid_open": g["bid_open"].first(), "ask_open": g["ask_open"].first()})


def load_h1(p):
    pre = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"/home/claude/fxpre/h1/{p.replace('/', '')}_H1_*.parquet"))])
    pre.index = pd.DatetimeIndex(pre.index).tz_convert("UTC")
    dev = h1_from_m5(replay.load_m5("/home/claude/fxdata/m5", p))
    df = pd.concat([pre[["bid_open", "ask_open"]], dev[dev.index > pre.index.max()]]).sort_index()
    return df[~df.index.duplicated(keep="last")]


if __name__ == "__main__":
    h1 = {p: load_h1(p) for p in PAIRS}
    y = pd.read_parquet("/home/claude/fxpre/y2/yields_2y.parquet").combine_first(pd.read_parquet("/home/claude/fxmacro/y2/yields_2y.parquet")).sort_index()
    S, E = "2013-11-01", "2024-01-02"   # last rebalance = first trading day of Jan 2024 closes Dec 2023
    base = carry.run(h1, y, S, E)
    stress = carry.run(h1, y, S, E, fee_pa=0.025)
    gross = carry.run(h1, y, S, E, fee_pa=0.0, costs=False)
    base["year"] = pd.to_datetime(base["t0"]).dt.year
    pre, dev = base[base["t0"] < pd.Timestamp("2021-01-01", tz="UTC")], base[base["t0"] >= pd.Timestamp("2021-01-01", tz="UTC")]
    rng = np.random.default_rng(42)
    rand = []
    for _ in range(1000):
        def pick(ranked, m):
            c = list(rng.permutation(carry.CCYS))
            return c[:2], c[2:4]
        rand.append(carry.metrics(carry.run(h1, y, S, E, picker=pick)["net"])["sharpe"])
    rand = np.array([x for x in rand if x is not None])
    res = {"net_base": carry.metrics(base["net"]), "net_ci95_sharpe": carry.block_bootstrap_sharpe(base["net"]),
           "net_fee_2.5": carry.metrics(stress["net"]), "gross": carry.metrics(gross["gross"]),
           "pre_2013_2020": carry.metrics(pre["net"]), "dev_2021_2023": carry.metrics(dev["net"]),
           "by_year_net_pct": {int(k): round(v * 100, 2) for k, v in base.groupby("year")["net"].sum().items()},
           "components_ann_pct": {k: round(base[k].mean() * 12 * 100, 2) for k in ("spot", "carry", "fee", "cost")},
           "contribution_pct": {c[2:]: round(base[c].sum() * 100, 2) for c in base.columns if c.startswith("c_")},
           "random_sharpe_p50_p95": [round(float(np.percentile(rand, 50)), 2), round(float(np.percentile(rand, 95)), 2)],
           "baskets_most_common": {f"L:{a} S:{b}": int(v) for (a, b), v in base.groupby(["longs", "shorts"]).size().sort_values(ascending=False).head(6).items()}}
    m = res["net_base"]
    res["pass"] = {"sharpe>=0.5": (m["sharpe"] or 0) >= 0.5, "pre>0": res["pre_2013_2020"]["ann_return"] > 0,
                   "dev>0": res["dev_2021_2023"]["ann_return"] > 0, "beats_random_p95": (m["sharpe"] or 0) > res["random_sharpe_p50_p95"][1],
                   "dd<=2.5vol": (m["dd_over_vol"] or 99) <= 2.5}
    Path("reports/v14").mkdir(parents=True, exist_ok=True)
    base.to_csv("reports/v14/v14_monthly.csv", index=False)
    Path("reports/v14/v14_result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
