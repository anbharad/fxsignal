"""H04 — run frozen v13 (swing) and v14 (carry) on M15-derived bid/ask data. research/H04_rate_strategies_holdout_preregistration.md
usage: python tools/h04_run.py <m15_dir> <yields.parquet> <out_dir> <start> <end> [v13|v14|both] [random_draws]
"""
from __future__ import annotations
import glob, os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import swing, carry  # noqa: E402

def m15_as_m5(m15_dir, pair, y0, y1):
    p = pair.replace("/", "").lower(); side = {}
    for s in ("bid", "ask"):
        fs = sorted(f for y in range(y0, y1 + 1) for f in glob.glob(f"{m15_dir}/{p}-m15-{s}-{y}.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("timestamp")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.timestamp, unit="ms", utc=True), name="open_time")
        side[s] = df.sort_index()
    b, a = side["bid"], side["ask"].reindex(side["bid"].index)
    out = pd.DataFrame(index=b.index)
    for c in ("open", "high", "low", "close"):
        out[c] = (b[c] + a[c]) / 2; out[f"bid_{c}"] = b[c]; out[f"ask_{c}"] = a[c]
    out["volume"] = b.volume
    out = out[(b.volume > 0)].dropna()
    return out[["open", "high", "low", "close", "bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close", "volume"]]

STALE_BD = 10
_ys0, _ya0 = swing.yield_state, carry.yields_asof


def _fresh(y, cutoff):
    keep = [c for c in y.columns if len(y[c].dropna()[y[c].dropna().index <= cutoff]) and
            y[c].dropna()[y[c].dropna().index <= cutoff].index[-1] >= cutoff - STALE_BD * pd.offsets.BDay()]
    return y[keep]


def yield_state_fresh(y, d):  # H04 addendum: currency unavailable if its latest yield is > 10 business days old
    cutoff = pd.Timestamp(d) - 2 * pd.offsets.BDay()
    return _ys0(_fresh(y, cutoff), d)


def yields_asof_fresh(y, t):
    cutoff = pd.Timestamp(t.tz_convert("Europe/Berlin").date()) - 2 * pd.offsets.BDay()
    yy = _fresh(y, cutoff)
    out = _ya0(yy.reindex(columns=y.columns), t) if len(yy.columns) == len(y.columns) else {c: v for c, v in _ya0(y, t).items() if c in yy.columns}
    return out


if os.environ.get("H04_CARRY_CHF") != "1":
    swing.yield_state = yield_state_fresh
    carry.yields_asof = yields_asof_fresh

if __name__ == "__main__":
    m15, yp, out, S, E = sys.argv[1:6]
    which = sys.argv[6] if len(sys.argv) > 6 else "both"; draws = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    y0, y1 = int(S[:4]) - 1, int(E[:4])
    y = pd.read_parquet(yp)
    res = {}
    if which in ("v13", "both"):
        data = {p: m15_as_m5(m15, p, y0, y1) for p in swing.PAIRS}
        t = swing.run(data, y, S, E)
        t.to_parquet(out / "v13_trades.parquet")
        t["year"] = pd.to_datetime(t["order_time"]).dt.year
        res["v13"] = {"trades": len(t), "expectancy_R": round(t.r.mean(), 3), "win": round((t.r > 0).mean(), 3),
                      "t": round(t.r.mean() / t.r.std() * np.sqrt(len(t)), 2) if len(t) > 2 else None,
                      "by_year_R": t.groupby("year").r.mean().round(3).to_dict(), "by_year_n": t.groupby("year").size().to_dict(),
                      "by_pair_totalR": t.groupby("pair").r.sum().round(2).to_dict(),
                      "without_USDJPY_R": round(t[t.pair != "USD/JPY"].r.mean(), 3)}
        for risk in (0.01, 0.03):
            cap, peak, mdd = 10000.0, 10000.0, 0.0
            for r in t.sort_values("exit_time").r:
                cap *= 1 + risk * r; peak = max(peak, cap); mdd = min(mdd, cap / peak - 1)
            res["v13"][f"eur10k_{int(risk*100)}pct"] = round(cap); res["v13"][f"maxdd_{int(risk*100)}pct"] = round(mdd, 3)
        if draws:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from v13_audit import random_baseline
            ps = {p: swing.PairSeries(m) for p, m in data.items()}
            res["v13"]["random"] = random_baseline(ps, t, draws=draws)
    if which in ("v14", "both"):
        h1 = {}
        for p in ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "USD/CHF"]:
            m = m15_as_m5(m15, p, y0, y1); g = m.groupby(m.index.floor("1h"))
            h1[p] = pd.DataFrame({"bid_open": g["bid_open"].first(), "ask_open": g["ask_open"].first()})
        base = carry.run(h1, y, S, E); base["year"] = pd.to_datetime(base["t0"]).dt.year
        res["v14"] = {"net": carry.metrics(base["net"]), "gross": carry.metrics(carry.run(h1, y, S, E, fee_pa=0.0, costs=False)["gross"]),
                      "by_year_net_pct": {int(k): round(v * 100, 2) for k, v in base.groupby("year")["net"].sum().items()},
                      "months": len(base)}
        if draws:
            rng = np.random.default_rng(42); rs = []
            for _ in range(1000):
                def pick(ranked, m):
                    c = list(rng.permutation(carry.CCYS)); return c[:2], c[2:4]
                rs.append(carry.metrics(carry.run(h1, y, S, E, picker=pick)["net"])["sharpe"])
            rs = np.array([x for x in rs if x is not None]); res["v14"]["random_sharpe_p50_p95"] = [round(float(np.percentile(rs, 50)), 2), round(float(np.percentile(rs, 95)), 2)]
    (out / "h04_result.json").write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res, indent=1, default=str))
