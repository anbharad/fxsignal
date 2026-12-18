"""v10-R forward prediction journal (record + evaluate). Runs on GitHub Actions, commits data/journal/*.

usage:
  python tools/v10r_journal.py record   <h1_dir> [--force]
  python tools/v10r_journal.py evaluate <h1_dir>

Frozen models (never edited after 2026-12-05; a change needs a new model id and a new pre-registration):
  M01 original v10/v11 macro · M02 v10-R hybrid 50/35/15 · M03 price-only benchmark.
User-adjustable dashboard weights are separate and never written here.
Prices: Dukascopy H1 bid/ask (mid). Macro: the live fetchers (fxsignal.macrodata.build) at the record timestamp.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import intelligence as I  # noqa: E402
from fxsignal import macrodata  # noqa: E402
from fxsignal.macro import CurrencyInputs, score_currency, vix_regime  # noqa: E402
from fxsignal.signal import PairData  # noqa: E402

FROZEN_ID = "v10r-frozen-2026-12-05"
FROZEN = {
    "M01_original": {"CB": .25, "2Y": .25, "INF": .15, "GRO": .15, "PRICE": 0.0, "RSK": .10, "POS": .10},
    "M02_hybrid":   {"CB": .10, "2Y": .15, "INF": .10, "GRO": .15, "PRICE": .35, "RSK": .05, "POS": .10},
    "M03_price":    {"CB": 0, "2Y": 0, "INF": 0, "GRO": 0, "PRICE": 1.0, "RSK": 0, "POS": 0},
}
J = Path("data/journal")
PRED, OUTC, SUMM = J / "v10r_predictions.csv", J / "v10r_outcomes.csv", J / "v10r_summary.json"
HORIZONS = {"4h": None, "1d": 1, "5d": 5, "20d": 20}
PAIRS = {"EUR/USD": "eurusd", "GBP/USD": "gbpusd", "AUD/USD": "audusd", "USD/JPY": "usdjpy", "USD/CHF": "usdchf"}
HALF_SPREAD = {"EUR": 8.3e-05, "GBP": 1.22e-04, "AUD": 1.99e-04, "JPY": 1.11e-04, "CHF": 1.72e-04, "USD": 0.0}


def load_h1(h1_dir: str) -> dict[str, pd.DataFrame]:
    out = {}
    for pair, code in PAIRS.items():
        parts = {}
        for side in ("bid", "ask"):
            fs = sorted(glob.glob(f"{h1_dir}/{code}-h1-{side}*.csv"))
            if not fs:
                raise SystemExit(f"missing H1 {code} {side}")
            x = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("timestamp")
            x.index = pd.to_datetime(x["timestamp"], unit="ms", utc=True)
            parts[side] = x["close"]
        df = pd.DataFrame(parts).dropna().sort_index()
        out[pair] = pd.DataFrame({"close": (df["bid"] + df["ask"]) / 2}, index=df.index)
    return out


def closed_before(h1: dict, t: pd.Timestamp) -> dict:
    return {p: d[d.index + pd.Timedelta(hours=1) <= t] for p, d in h1.items()}


def ccy_level(h1: dict, t: pd.Timestamp) -> pd.Series:
    """Log value of each currency in USD from the last H1 close at or before t."""
    lv = {"USD": 0.0}
    for c, (p, inv) in I.USD_PAIRS.items():
        d = h1[p]
        d = d[d.index + pd.Timedelta(hours=1) <= t]
        lv[c] = np.nan if d.empty else (-1 if inv else 1) * float(np.log(d["close"].iloc[-1]))
    return pd.Series(lv)[I.CCY]


def record(h1_dir: str, force: bool):
    now = pd.Timestamp.now(tz="UTC").floor("min")
    berlin = now.tz_convert("Europe/Berlin")
    # GitHub starts scheduled jobs hours late (seen: 01:36-16:20 UTC instead of ~05:50), so the old 06:40-07:40 window
    # skipped every run. Since 2026-12-18: record once per weekday at the first run from 06:40 Berlin onwards. Still
    # point-in-time: prices = last H1 close before the run, macro = as fetched at the run; ts/time_berlin = actual time.
    if not force and berlin.time() < pd.Timestamp("06:40").time():
        print(f"skip: Berlin time {berlin:%H:%M} before 06:40")
        return
    if not force and berlin.dayofweek >= 5:
        print("skip: weekend")
        return
    J.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(PRED) if PRED.exists() else pd.DataFrame()
    if not old.empty and (old["date_berlin"] == f"{berlin:%Y-%m-%d}").any() and not force:
        print("skip: already recorded today")
        return
    h1 = closed_before(load_h1(h1_dir), now)
    data = {p: PairData(None, None, d) for p, d in h1.items()}
    price = I.price_strength(data)
    macrodata.BLS_KEY = os.environ.get("BLS_KEY") or None
    mb = macrodata.build(now, Path("data"))
    regime = vix_regime(mb.vix_close, mb.vix_5d_change) if mb.vix_close is not None else None
    cs = {}
    for c in I.CCY:
        s = score_currency(c, mb.currencies.get(c, CurrencyInputs()), regime)
        cs[c] = {"factors": s.factors, "missing": s.missing}
    entry = ccy_level(h1, now)
    rows = []
    for m, w in FROZEN.items():
        t = I.score_table(cs, price, w)
        for c in I.CCY:
            rows.append({"ts_utc": now.isoformat(), "date_berlin": f"{berlin:%Y-%m-%d}", "time_berlin": f"{berlin:%H:%M}",
                         "frozen_id": FROZEN_ID, "model": m, "ccy": c, "combined": t.loc[c, "Combined"],
                         "status": t.loc[c, "status"], "fundamental": t.loc[c, "Fundamental"], "market": t.loc[c, "Market"],
                         "sentiment": t.loc[c, "Sentiment"], "missing": t.loc[c, "missing"],
                         "structural_gaps": ",".join(t.attrs.get("structural_gaps", [])), "vix_regime": regime,
                         "entry_level": entry[c], "factors": json.dumps({k: cs[c]["factors"].get(k) for k in ("CB", "2Y", "INF", "GRO", "RSK", "POS")})})
    new = pd.DataFrame(rows)
    pd.concat([old, new], ignore_index=True).to_csv(PRED, index=False)
    print(f"recorded {len(new)} rows at {berlin:%Y-%m-%d %H:%M} Berlin; blocked: "
          f"{new[new.status == 'BLOCKED'].groupby('model').ccy.apply(list).to_dict()}")


def horizon_time(ts: pd.Timestamp, k):
    if k is None:
        return ts + pd.Timedelta(hours=4)
    t, n = ts, 0
    while n < k:
        t += pd.Timedelta(days=1)
        if t.tz_convert("Europe/Berlin").dayofweek < 5:
            n += 1
    return t


def evaluate(h1_dir: str):
    if not PRED.exists():
        print("no predictions yet")
        return
    h1 = load_h1(h1_dir)
    last = min(d.index.max() for d in h1.values()) + pd.Timedelta(hours=1)
    pred = pd.read_csv(PRED, parse_dates=["ts_utc"])
    outs = []
    for ts, g in pred.groupby("ts_utc"):
        entry = g.drop_duplicates("ccy").set_index("ccy")["entry_level"]
        for h, k in HORIZONS.items():
            te = horizon_time(ts, k)
            if te > last:
                continue
            lv = ccy_level(h1, te)
            for c in I.CCY:
                outs.append({"ts_utc": ts, "horizon": h, "ccy": c, "fwd_ret": lv[c] - entry[c], "end_utc": te})
    oc = pd.DataFrame(outs)
    oc.to_csv(OUTC, index=False)
    summ = {"frozen_id": FROZEN_ID, "updated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "first_record": str(pred.ts_utc.min()), "records": int(pred.ts_utc.nunique()), "models": {}}
    if oc.empty:
        json.dump(summ, open(SUMM, "w"), indent=1)
        print("no matured outcomes yet")
        return
    for m in FROZEN:
        pm = pred[pred.model == m]
        summ["models"][m] = {}
        for h in HORIZONS:
            ics, sw, hit = [], [], []
            for ts, g in pm.groupby("ts_utc"):
                r = oc[(oc.ts_utc == ts) & (oc.horizon == h)].set_index("ccy")["fwd_ret"]
                if r.empty:
                    continue
                s = g[g.status == "ok"].set_index("ccy")["combined"].dropna()
                s = s[s.index.isin(r.dropna().index)]
                if len(s) < 3:
                    continue
                rr = r.loc[s.index]
                if s.rank().std() > 0 and rr.rank().std() > 0:
                    ics.append(float(np.corrcoef(s.rank(), rr.rank())[0, 1]))
                top, bot = s.idxmax(), s.idxmin()
                sw.append(float(rr[top] - rr[bot]))
                hit.append(rr[top] - rr[bot] > 0)
            n = len(ics)
            k = HORIZONS[h] or 1
            neff = max(n / k, 1)
            ic_mean = float(np.mean(ics)) if n else None
            se = float(np.std(ics, ddof=1) / np.sqrt(neff)) if n > 1 else None
            rt_cost = float(np.mean([2 * (HALF_SPREAD[a] + HALF_SPREAD[b]) for a in I.CCY for b in I.CCY if a != b]))
            summ["models"][m][h] = {"n_days": n, "n_effective": round(neff, 1), "rank_ic_mean": ic_mean,
                                    "rank_ic_ci95": [ic_mean - 1.96 * se, ic_mean + 1.96 * se] if se else None,
                                    "sw_hit_rate": float(np.mean(hit)) if hit else None,
                                    "sw_mean_return_bp": float(np.mean(sw) * 1e4) if sw else None,
                                    "est_round_trip_cost_bp": round(rt_cost * 1e4, 2)}
    json.dump(summ, open(SUMM, "w"), indent=1, default=float)
    print(json.dumps(summ["models"], indent=1, default=float)[:1500])


if __name__ == "__main__":
    mode, h1_dir = sys.argv[1], sys.argv[2]
    if mode == "record":
        record(h1_dir, "--force" in sys.argv)
    elif mode == "evaluate":
        evaluate(h1_dir)
