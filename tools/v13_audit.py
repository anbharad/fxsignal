"""v13 audit + diagnostic benchmarks (NOT strategy selection). Frozen v13 vs: CHF yields removed (point-in-time),
carry credited / no markup (financing sensitivity), EMA20-only, yield-only, and a matched random-direction baseline
(same entry times, stop sizes and exit times as v13, random side, 500 draws)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import replay, swing  # noqa: E402


def h1_pre(p):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"/home/claude/fxpre/h1/{p.replace('/', '')}_H1_*.parquet"))]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df


def summary(t):
    r = t["r"].to_numpy()
    w, l = r[r > 0], r[r <= 0]
    return {"n": len(r), "exp": round(r.mean(), 3), "total": round(r.sum(), 1), "win": round((r > 0).mean(), 4),
            "avg_win": round(w.mean(), 4), "avg_loss": round(l.mean(), 4),
            "pf": round(w.sum() / -l.sum(), 2) if l.sum() < 0 else None}


def random_baseline(ps, trades, draws=500, seed=11):
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        rs = []
        for _, tr in trades.iterrows():
            s = ps[tr["pair"]]
            d = int(rng.choice([1, -1]))
            k0 = int(np.searchsorted(s.t, tr["order_time"].tz_convert("UTC").tz_localize(None).to_datetime64()))
            k1 = int(np.searchsorted(s.t, tr["exit_time"].tz_convert("UTC").tz_localize(None).to_datetime64()))
            slip = tr["slip_px"]
            entry = s.ao[k0] + slip if d > 0 else s.bo[k0] - slip
            sl = entry - d * tr["risk_price"]
            out = None
            for k in range(k0, min(k1, len(s.t) - 1) + 1):
                if d > 0 and s.bl[k] <= sl:
                    out = min(sl, s.bo[k]) - slip if k > k0 else sl - slip; break
                if d < 0 and s.ah[k] >= sl:
                    out = max(sl, s.ao[k]) + slip if k > k0 else sl + slip; break
            if out is None:
                k = min(k1, len(s.t) - 1)
                out = (s.bo[k] - slip) if d > 0 else (s.ao[k] + slip)
            rs.append(((out - entry) * d) / tr["risk_price"] - tr["fin_r"])
        means.append(np.mean(rs))
    means = np.array(means)
    return {"mean_of_means": round(means.mean(), 3), "p95": round(np.percentile(means, 95), 3)}


if __name__ == "__main__":
    periods = {
        "dev_2021_2023": ({p: replay.load_m5("/home/claude/fxdata/m5", p) for p in swing.PAIRS},
                          pd.read_parquet("/home/claude/fxmacro/y2/yields_2y.parquet"), "2021-01-01", "2023-12-31"),
        "pre_2013_2020": ({p: h1_pre(p) for p in swing.PAIRS},
                          pd.read_parquet("/home/claude/fxpre/y2/yields_2y.parquet"), "2013-11-01", "2020-12-31"),
    }
    out = {}
    for name, (px, y, a, b) in periods.items():
        res = {}
        base = swing.run(px, y, a, b)
        res["v13_frozen"] = summary(base)
        res["v13_ex_usdjpy"] = summary(base[base.pair != "USD/JPY"])
        res["leave_one_pair_out_total_R"] = {p: round(base[base.pair != p]["r"].sum(), 1) for p in swing.PAIRS}
        top5 = base["r"].nlargest(5).sum()
        res["top5_trades_R"] = round(top5, 1)
        res["no_chf_yields"] = summary(swing.run(px, y, a, b, exclude_ccy=("CHF",)))
        res["carry_credited"] = summary(swing.run(px, y, a, b, credit_carry=True))
        res["no_markup"] = summary(swing.run(px, y, a, b, markup=0.0))
        res["bench_ema_only"] = summary(swing.run(px, y, a, b, mode="ema_only"))
        res["bench_yield_only"] = summary(swing.run(px, y, a, b, mode="yield_only"))
        ps = {p: swing.PairSeries(m) for p, m in px.items()}
        res["bench_random_direction"] = random_baseline(ps, base)
        out[name] = res
        print(name, json.dumps(res, default=str), flush=True)
    Path("reports/v13/audit.json").write_text(json.dumps(out, indent=1, default=str))
