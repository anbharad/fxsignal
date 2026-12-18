"""Next-4h forecast journal (record + evaluate). Runs daily on GitHub Actions, commits data/journal/next4h*.

usage: python tools/next4h_journal.py <h1_dir>

- Model: data/models/next4h.json (frozen id in its meta; never edited — a change needs a new id and a fresh journal).
- Prices: Dukascopy H1 bid/ask (mid), files <pair>-h1-<side>*.csv as downloaded by dukascopy-node.
- Records one forecast per complete weekday hour from JOURNAL_START on, made only from data up to that hour's close.
- Scores a forecast once the strength index 4 bars later exists (same 4-bar outcome as the backtest).
- Summary (data/journal/next4h_summary.json): hit rates per confidence band, live, next to the backtest.
"""
from __future__ import annotations

import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fxsignal import strength_now as SN  # noqa: E402

JOURNAL_START = pd.Timestamp("2026-12-18 06:00", tz="UTC")     # model frozen 2026-12-18; nothing earlier is recorded
H = 4
OUT = ROOT / "data" / "journal"
PRED = OUT / "next4h_predictions.csv"
SUMMARY = OUT / "next4h_summary.json"
PAIRS = list(combinations(range(6), 2))


def load_close(h1_dir: str) -> dict[str, pd.Series]:
    out = {}
    for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]:
        sides = {}
        for side in ("bid", "ask"):
            fs = sorted(glob.glob(f"{h1_dir}/{p.lower()}-h1-{side}*.csv"))
            if not fs:
                raise SystemExit(f"missing {p} {side} files in {h1_dir}")
            x = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("timestamp")
            if "volume" in x:
                x = x[x.volume > 0]
            sides[side] = pd.Series(x.close.to_numpy(), index=pd.to_datetime(x.timestamp, unit="ms", utc=True))
        j = pd.concat([sides["bid"].rename("b"), sides["ask"].rename("a")], axis=1, join="inner")
        out[p] = (j.b + j.a) / 2
    return out


def run(h1_dir: str, now: pd.Timestamp | None = None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    model = SN.TreeModel.load(ROOT / "data" / "models" / "next4h.json")
    meta = model.meta
    si = SN.strength_index(load_close(h1_dir))
    si = si[si.index <= now.floor("h") - pd.Timedelta(hours=1)]          # complete bars only
    X = SN.long_frame(SN.clean_features(si), si.index)
    X = X.dropna(subset=SN.NEXT4_FEATURES[:6])
    old = pd.read_csv(PRED, parse_dates=["ts_utc"]) if PRED.exists() else pd.DataFrame()
    done = set(pd.to_datetime(old.ts_utc, utc=True)) if len(old) else set()
    new_t = [t for t in X.t.unique() if si.index[t] >= JOURNAL_START and si.index[t] not in done]
    rows = []
    if new_t:
        Xn = X[X.t.isin(new_t)].sort_values(["t", "ci"])
        pr = model.predict(Xn).reshape(-1, 6)
        for t, p in zip(sorted(new_t), pr):
            fc = pd.Series(p, index=SN.CCY)
            rows.append({"ts_utc": si.index[t], "model_id": meta["model_id"],
                         **{f"fc_{c}": round(float(fc[c]), 4) for c in SN.CCY},
                         "conf": SN.CONF_LABELS[SN.confidence(fc.max() - fc.min(), meta["spread_edges"])]})
    pred = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if not len(pred):
        OUT.mkdir(parents=True, exist_ok=True)
        return {"records": 0}
    pred["ts_utc"] = pd.to_datetime(pred.ts_utc, utc=True)
    pred = pred.sort_values("ts_utc").drop_duplicates("ts_utc").reset_index(drop=True)
    # evaluate: outcome = strength change over the next 4 bars
    pos = pd.Series(np.arange(len(si)), index=si.index)
    for c in SN.CCY:
        if f"out_{c}" not in pred:
            pred[f"out_{c}"] = np.nan
    for i, r in pred.iterrows():
        if not np.isnan(r[f"out_{SN.CCY[0]}"]) or r.ts_utc not in pos.index:
            continue
        k = pos[r.ts_utc]
        if k + H < len(si):
            for c in SN.CCY:
                pred.at[i, f"out_{c}"] = round(float(si[c].iloc[k + H] - si[c].iloc[k]), 3)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED, index=False)
    # summary
    m = pred.dropna(subset=[f"out_{c}" for c in SN.CCY])
    F = m[[f"fc_{c}" for c in SN.CCY]].to_numpy()
    A = m[[f"out_{c}" for c in SN.CCY]].to_numpy()
    summ = {"model_id": meta["model_id"], "records": int(len(pred)), "matured": int(len(m)),
            "first_record": str(pred.ts_utc.min()), "updated_utc": str(now),
            "strongest_vs_weakest": {}, "pair_level": {}}
    if len(m):
        i = np.arange(len(m))
        win = A[i, F.argmax(1)] > A[i, F.argmin(1)]
        conf = m.conf.to_numpy()
        pe = meta["pair_gap_edges"]
        ph = {lab: [] for lab in SN.CONF_LABELS}
        for a_, b_ in PAIRS:
            gap = F[:, a_] - F[:, b_]
            hit = np.sign(gap) == np.sign(A[:, a_] - A[:, b_])
            for g, h in zip(gap, hit):
                ph[SN.CONF_LABELS[SN.confidence(g, pe)]].append(h)
        for lab in SN.CONF_LABELS:
            sel = conf == lab
            summ["strongest_vs_weakest"][lab] = {"n": int(sel.sum()), "right": float(win[sel].mean()) if sel.any() else None,
                                                 "backtest": meta["backtest_strongest_vs_weakest"][lab]["right"]}
            summ["pair_level"][lab] = {"n": len(ph[lab]), "right": float(np.mean(ph[lab])) if ph[lab] else None,
                                       "backtest": meta["backtest_pair_level"][lab]["right"]}
        summ["all"] = {"n": int(len(m)), "strongest_beat_weakest": float(win.mean())}
    SUMMARY.write_text(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=1)[:1500])
